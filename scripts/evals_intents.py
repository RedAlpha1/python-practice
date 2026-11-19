"""Run the intent classifier over the labelled test set and report how it did.

Every result is cached as soon as it arrives, so a run that hits the daily quota
can resume tomorrow without paying again for the cases it already finished.

    uv run python scripts/evals_intents.py               # dev split (default)
    uv run python scripts/evals_intents.py --split test  # held-out score only
    uv run python scripts/evals_intents.py --prompt v1   # an older prompt (default: newest)
    uv run python scripts/evals_intents.py --compare v2 v3 --split all  # paired diff
"""

import argparse
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ai_lab.config import get_settings
from ai_lab.intents import (
    PROMPTS,
    IntentExample,
    IntentResult,
    LabeledCase,
    build_prompt_v3,
)
from ai_lab.llm import (
    LLMError,
    LLMResponse,
    StructuredOutputError,
    ask_structured,
    call_context,
    log_usage_to,
)
from ai_lab.llm.cost import cost_usd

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
                raise SystemExit(f"{path} line {lineno}: {e}") from e
    dupes = [i for i, n in Counter(c.id for c in cases).items() if n > 1]
    if dupes:
        raise SystemExit(f"{path}: duplicate ids {dupes}")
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
                raise SystemExit(f"{path} line {lineno}: {e}") from e
    leaked = {_norm(e.text) for e in examples} & {_norm(c.text) for c in cases}
    if leaked:
        raise SystemExit(f"{path}: examples leak into dev/test: {sorted(leaked)}")
    return examples


def prompt_sha(template: str) -> str:
    """Short hash of the exact prompt text: a 'v3' label can hide an edited examples
    file, the hash cannot."""
    return hashlib.sha256(template.encode("utf-8")).hexdigest()[:12]


def cache_key(case: LabeledCase, template: str) -> str:
    """Hash of everything that can change the model's answer.

    Edit the prompt, the message, the schema, the model or max_tokens and the key
    changes, so a stale answer can never be reused by mistake.
    """
    payload = json.dumps(
        {
            "prompt": template.format(text=case.text),
            "schema": IntentResult.model_json_schema(),
            "model": MODEL,
            "max_tokens": MAX_TOKENS,
        },
        sort_keys=True,  # same dict, same string, same hash
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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


def classify(case: LabeledCase, version: str, template: str) -> CacheEntry:
    """One API call -> one cache entry. LLMError (quota, network) propagates.

    Unusable JSON is still the model's answer to this case, so it is cached as a
    miss rather than retried on every run.
    """
    # id, version and model are only there so a human can read the cache file.
    entry: CacheEntry = {
        "key": cache_key(case, template),
        "id": case.id,
        "prompt_version": version,
        "model": MODEL,
    }
    try:
        # Tags this call's line in llm_calls.jsonl, so logs show which prompt ran.
        with call_context(
            feature="intent", prompt_version=version, prompt_sha=prompt_sha(template)
        ):
            result, usage = ask_structured(
                template.format(text=case.text),
                IntentResult,
                model=MODEL,
                max_tokens=MAX_TOKENS,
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


def run(
    cases: list[LabeledCase],
    cache: dict[str, CacheEntry],
    version: str,
    template: str,
) -> bool:
    """Call the model for every case not yet cached; stop at the first API error.

    Returns True when every case is cached.
    """
    todo = [c for c in cases if cache_key(c, template) not in cache]
    print(
        f"{version}: {len(cases) - len(todo)}/{len(cases)} cached, {len(todo)} to call"
    )
    for case in todo:
        try:
            entry = classify(case, version, template)
        except LLMError as e:
            done = sum(cache_key(c, template) in cache for c in cases)
            if e.status == 429:
                print(f"Quota hit (429): {done}/{len(cases)} done, kal resume karo.")
            else:
                print(f"API error {e.status}: {e}\n{done}/{len(cases)} done.")
            return False
        cache[entry["key"]] = entry
        append_entry(CACHE_PATH, entry)
    return True


def _same_city(a: str | None, b: str | None) -> bool:
    return (a or "").strip().casefold() == (b or "").strip().casefold()


def _is_correct(case: LabeledCase, entry: CacheEntry) -> bool:
    """Intent and city both right. Bad output counts as wrong."""
    if entry["result"] is None:
        return False
    got = IntentResult.model_validate(entry["result"])
    return got.intent == case.intent and _same_city(got.city, case.city)


def _answer(entry: CacheEntry) -> str:
    r = entry["result"]
    return f"{r['intent']}/{r['city']}" if r else "bad output"


def _pct(k: int, n: int) -> str:
    return f"{k}/{n} ({k / n:.0%})" if n else "0/0"


def report(
    cases: list[LabeledCase],
    cache: dict[str, CacheEntry],
    split: str,
    version: str,
    template: str,
) -> None:
    scored = [(c, cache[k]) for c in cases if (k := cache_key(c, template)) in cache]
    n = len(scored)
    print(
        f"\n=== Intent eval [{split}], prompt {version}, {MODEL}: "
        f"{n}/{len(cases)} cases ==="
    )
    if not n:
        return

    intent_ok = city_ok = bad_output = 0
    total: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    misses: list[tuple[LabeledCase, IntentResult | None, str]] = []
    responses: list[LLMResponse] = []

    for case, entry in scored:
        if entry.get("usage"):
            responses.append(LLMResponse.model_validate({**entry["usage"], "text": ""}))
        total[case.intent] += 1
        if entry["result"] is None:
            bad_output += 1
            misses.append((case, None, entry.get("error", "")))
            continue
        got = IntentResult.model_validate(entry["result"])
        intent_hit = got.intent == case.intent
        city_hit = _same_city(got.city, case.city)
        intent_ok += intent_hit
        city_ok += city_hit
        correct[case.intent] += intent_hit
        if not (intent_hit and city_hit):
            misses.append((case, got, ""))

    print(f"Intent accuracy : {_pct(intent_ok, n)}")
    print(f"City accuracy   : {_pct(city_ok, n)}")
    print(f"Bad output      : {bad_output}")

    print("\nPer intent (correct/total):")
    for intent in sorted(total):
        print(f"  {intent:<20} {_pct(correct[intent], total[intent])}")

    # Reading held-out misses while tuning would fit the prompt to the test set.
    if misses and split != "dev":
        print(f"\nMisses: {len(misses)} (hidden: held-out cases; tune on --split dev)")
    elif misses:
        print(f"\nMisses ({len(misses)}):")
        for case, got, error in misses:
            expected = f"{case.intent}/{case.city}"
            actual = f"{got.intent}/{got.city}" if got else f"bad output: {error}"
            print(f"  #{case.id} {case.text!r}")
            print(f"      expected {expected}, got {actual}")
            if case.note:
                print(f"      note: {case.note}")

    tokens_in = sum(r.input_tokens for r in responses)
    tokens_out = sum(r.output_tokens + r.thinking_tokens for r in responses)
    costs = [cost_usd(r) for r in responses]
    cost = (
        f"${sum(c for c in costs if c is not None):.4f}"
        if all(c is not None for c in costs)
        else "unknown (model not in price table)"
    )
    print(
        f"\nUsage: {len(responses)} calls, {tokens_in} in / {tokens_out} out "
        f"tokens, cost {cost}"
    )
    if n < len(cases):
        print(f"{len(cases) - n} cases still pending: run again to resume.")


def compare_split(
    split: str,
    pairs: list[tuple[LabeledCase, CacheEntry, CacheEntry]],
    old: str,
    new: str,
) -> None:
    """Case-by-case diff: a flat total can hide 2 fixed + 2 broken."""
    fixed = [
        (c, a, b) for c, a, b in pairs if not _is_correct(c, a) and _is_correct(c, b)
    ]
    broken = [
        (c, a, b) for c, a, b in pairs if _is_correct(c, a) and not _is_correct(c, b)
    ]
    old_ok = sum(_is_correct(c, a) for c, a, _ in pairs)
    new_ok = sum(_is_correct(c, b) for c, _, b in pairs)
    print(f"\n{old} -> {new} on {split} ({len(pairs)}):")
    print(
        f"  total  : {old} {_pct(old_ok, len(pairs))} -> {new} {_pct(new_ok, len(pairs))}"
    )
    for label, rows, what in (
        ("fixed", fixed, f"{old} wrong, {new} right"),
        ("broken", broken, f"{old} right, {new} wrong"),
    ):
        print(f"  {label:<7}: {len(rows):<3} ({what})")
        if split != "dev":  # held out: counts only, never which cases
            continue
        for c, a, b in rows:
            print(
                f"      #{c.id} {c.text!r}: expected {c.intent}/{c.city}, "
                f"{old} {_answer(a)}, {new} {_answer(b)}"
            )
    print(f"  same   : {len(pairs) - len(fixed) - len(broken)}")


def compare_cost(entries: dict[str, list[CacheEntry]]) -> None:
    """Average tokens and cost per call, projected to CALLS_PER_DAY."""
    print(f"\nCost per call (avg, {MODEL} paid-tier, no prompt caching):")
    per_day: dict[str, float | None] = {}
    for version, rows in entries.items():
        responses = [
            LLMResponse.model_validate({**e["usage"], "text": ""})
            for e in rows
            if e.get("usage")
        ]
        if not responses:
            print(f"  {version}: no usage recorded")
            continue
        n = len(responses)
        avg_in = sum(r.input_tokens for r in responses) / n
        avg_out = sum(r.output_tokens + r.thinking_tokens for r in responses) / n
        costs = [cost_usd(r) for r in responses]
        known = None not in costs
        avg_cost = sum(c for c in costs if c is not None) / n if known else None
        per_day[version] = avg_cost * CALLS_PER_DAY if avg_cost is not None else None
        cost_txt = f"${avg_cost:.6f}" if avg_cost is not None else "unknown price"
        print(f"  {version}: {avg_in:7.1f} in / {avg_out:5.1f} out tokens, {cost_txt}")
    versions = list(entries)
    if len(per_day) == 2 and None not in per_day.values():
        a, b = (per_day[v] for v in versions)
        print(
            f"  at {CALLS_PER_DAY:,} calls/day: {versions[0]} ${a:,.2f}/day, "
            f"{versions[1]} ${b:,.2f}/day ({b / a:.1f}x, "
            f"{'+' if b >= a else '-'}${abs(b - a) * 30:,.0f}/month)"
        )


def compare(
    cases: list[LabeledCase],
    cache: dict[str, CacheEntry],
    old: str,
    new: str,
    prompts: dict[str, str],
) -> None:
    """Pair each case's old and new answers; only cases cached for both count."""
    pairs = [
        (c, cache[ka], cache[kb])
        for c in cases
        if (ka := cache_key(c, prompts[old])) in cache
        and (kb := cache_key(c, prompts[new])) in cache
    ]
    print(
        f"\n=== Paired compare {old} -> {new}, {MODEL}: {len(pairs)}/{len(cases)} ==="
    )
    for split in ("dev", "test"):
        split_pairs = [p for p in pairs if p[0].split == split]
        if split_pairs:
            compare_split(split, split_pairs, old, new)
    compare_cost({old: [a for _, a, _ in pairs], new: [b for _, _, b in pairs]})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the intent eval.")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--prompt", choices=VERSIONS, default=VERSIONS[-1])
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("OLD", "NEW"),
        choices=VERSIONS,
        help="run both prompts and diff them case by case",
    )
    args = parser.parse_args()

    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    log_usage_to(USAGE_PATH)
    cases = load_cases(CASES_PATH)  # validate the whole file, whatever the split
    # Leak check runs against every split, not just the one being scored.
    prompts = {**PROMPTS, "v3": build_prompt_v3(load_examples(EXAMPLES_PATH, cases))}
    if args.split != "all":
        cases = [c for c in cases if c.split == args.split]
    cache = load_cache(CACHE_PATH)
    if args.compare:
        old, new = args.compare
        if run(cases, cache, old, prompts[old]):
            run(cases, cache, new, prompts[new])
        compare(cases, cache, old, new, prompts)
        return
    run(cases, cache, args.prompt, prompts[args.prompt])
    report(cases, cache, args.split, args.prompt, prompts[args.prompt])


if __name__ == "__main__":
    main()
