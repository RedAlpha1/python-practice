"""Intent classifier eval: labelled cases, prompt variants, cache, scoring.

scripts/evals_intents.py runs it and prints the reports.
"""

import hashlib
import json
import logging
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ai_lab.config import get_settings
from ai_lab.intents import (
    PROMPTS,
    IntentExample,
    IntentResult,
    LabeledCase,
    render_prompt,
)
from ai_lab.llm import (
    StructuredOutputError,
    ask_structured,
    call_context,
)

CASES_PATH = Path("data/evals/intent.jsonl")
EXAMPLES_PATH = Path("data/evals/intent_examples.jsonl")
CACHE_PATH = Path("data/evals/cache/intent.jsonl")
USAGE_PATH = Path("data/llm_calls.jsonl")
MODEL = get_settings().default_model
MAX_TOKENS = get_settings().max_tokens

logger = logging.getLogger(__name__)

VERSIONS = [*PROMPTS, "v3"]  # v3 is built at runtime from EXAMPLES_PATH
CALLS_PER_DAY = 100_000  # 1 lakh messages/day, for the cost projection

# {"key": ..., "id": ..., "prompt_version": ..., "model": ..., "result": {...} | None,
#  "usage": {...}}
CacheEntry = dict[str, Any]


def load_cases(path: Path) -> list[LabeledCase]:
    """Every line must be valid: a typo in a label would quietly skew every score."""
    cases = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                cases.append(LabeledCase.model_validate_json(line))
            except ValidationError as e:
                raise ValueError(f"{path} line {lineno}: {e}") from e
    dupes = [i for i, n in Counter(c.id for c in cases).items() if n > 1]
    if dupes:
        raise ValueError(f"{path}: duplicate ids {dupes}")
    return cases


def _norm(text: str) -> str:
    """'Hi  Bhai' and 'hi bhai' are the same message for leak checking."""
    return " ".join(text.casefold().split())


def load_examples(path: Path, cases: list[LabeledCase]) -> list[IntentExample]:
    """Few-shot pool. An example that is also an eval case would inflate the score."""
    examples = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                examples.append(IntentExample.model_validate_json(line))
            except ValidationError as e:
                raise ValueError(f"{path} line {lineno}: {e}") from e
    leaked = {_norm(e.text) for e in examples} & {_norm(c.text) for c in cases}
    if leaked:
        raise ValueError(f"{path}: examples leak into dev/test: {sorted(leaked)}")
    return examples


# Thinking tokens count against max_output_tokens, so a thinking variant gets its
# budget on top of MAX_TOKENS; "auto" has no fixed budget, so it gets this much room.
AUTO_THINKING_HEADROOM = 8192


def parse_spec(spec: str) -> tuple[str, int | None]:
    """'v2' -> ('v2', None), 'v2@512' -> ('v2', 512), 'v2@auto' -> ('v2', -1).

    None leaves thinking at the model's default (off on Flash Lite); 0 turns it off
    explicitly; -1 lets the model decide how much to think.
    """
    version, at, budget = spec.partition("@")
    if version not in VERSIONS:
        raise ValueError(f"unknown prompt {version!r}, expected one of {VERSIONS}")
    if not at:
        return version, None
    if budget == "auto":
        return version, -1
    if not budget.isdigit():
        raise ValueError(f"thinking budget must be a number or 'auto', got {budget!r}")
    return version, int(budget)


@dataclass(frozen=True)
class Variant:
    """One thing to evaluate: a prompt template plus a thinking setting."""

    name: str  # as typed: "v2", "v2@512", "v2@auto"
    version: str
    template: str
    thinking: int | None

    @property
    def max_tokens(self) -> int:
        if not self.thinking:  # None or 0: no thinking tokens to make room for
            return MAX_TOKENS
        extra = AUTO_THINKING_HEADROOM if self.thinking == -1 else self.thinking
        return MAX_TOKENS + extra


def make_variant(spec: str, prompts: dict[str, str]) -> Variant:
    version, thinking = parse_spec(spec)
    return Variant(spec, version, prompts[version], thinking)


def prompt_sha(template: str) -> str:
    """Short hash of the exact prompt text: a 'v3' label can hide an edited examples
    file, the hash cannot."""
    return hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]


def render(case: LabeledCase, variant: Variant) -> str:
    """The exact prompt sent for this case. v2 never sees last_bot_message."""
    return render_prompt(variant.template, case.text, case.last_bot_message)


def cache_key(case: LabeledCase, variant: Variant) -> str:
    """Hash of everything that can change the model's answer.

    last_bot_message gets in through the rendered prompt: a context-aware template
    puts it in the text, so "Jaipur" after two different questions gets two keys.
    A template that ignores it renders the same prompt, so it rightly shares a key.

    Edit the prompt, the message, the schema, the model, max_tokens or the thinking
    budget and the key changes, so a stale answer can never be reused by mistake.
    """
    payload: dict[str, Any] = {
        "prompt": render(case, variant),
        "schema": IntentResult.model_json_schema(),
        "model": MODEL,
        "max_tokens": variant.max_tokens,
    }
    # Only when set: keys from before thinking existed stay valid, so the cached
    # v1/v2/v3 answers are not paid for again.
    if variant.thinking is not None:
        payload["thinking_budget"] = variant.thinking
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_cache(path: Path) -> dict[str, CacheEntry]:
    """key -> cached entry. A half-written last line (crash mid-write) is skipped."""
    if not path.exists():
        return {}
    cache = {}
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                cache[entry["key"]] = entry
            except (json.JSONDecodeError, KeyError, TypeError):
                logger.warning("Skipping %s line %d: not a cache entry", path, lineno)
    return cache


def append_entry(path: Path, entry: CacheEntry) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:  # closed (so flushed) per entry
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def classify(case: LabeledCase, variant: Variant) -> CacheEntry:
    """One API call -> one cache entry. LLMError (quota, network) propagates.

    Unusable JSON is still the model's answer to this case, so it is cached as a
    miss rather than retried on every run.
    """
    # id, version and model are only there so a human can read the cache file.
    entry: CacheEntry = {
        "key": cache_key(case, variant),
        "id": case.id,
        "prompt_version": variant.name,
        "model": MODEL,
    }
    try:
        # Tags this call's line in llm_calls.jsonl, so logs show which prompt ran.
        with call_context(
            feature="intent",
            prompt_version=variant.version,
            prompt_sha=prompt_sha(variant.template),
            thinking_budget=variant.thinking,
        ):
            result, usage = ask_structured(
                render(case, variant),
                IntentResult,
                model=MODEL,
                max_tokens=variant.max_tokens,
                thinking_budget=variant.thinking,
            )
    except StructuredOutputError as e:
        return {
            **entry,
            "result": None,
            "error": str(e),
            "usage": e.response.model_dump(exclude={"text"}) if e.response else None,
        }
    return {
        **entry,
        "result": result.model_dump(),
        "usage": usage.model_dump(exclude={"text"}),
    }


def same_city(a: str | None, b: str | None) -> bool:
    return (a or "").strip().casefold() == (b or "").strip().casefold()


def is_correct(case: LabeledCase, entry: CacheEntry) -> bool:
    """Intent and city both right. Bad output counts as wrong."""
    if entry["result"] is None:
        return False
    got = IntentResult.model_validate(entry["result"])
    return got.intent == case.intent and same_city(got.city, case.city)


def percentile(values: list[int], p: float) -> int:
    """Nearest-rank percentile: p95 of 20 values is the 19th smallest."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]
