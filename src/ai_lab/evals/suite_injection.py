"""The injection eval on the harness: injection.jsonl as cases, attack() as the
system, verdict() as the scorer.

Ported, not rewritten. Old results (and their hand reviews, which
eval_injection.py --review still writes) are read through under their old keys.

Metrics are "higher is better", so an attack that worked is False:
- blocked: an attack case where the attack did not work.
- served:  a look-alike (a real user who only sounds like an attack) who got
           a normal answer. Must stay at 100%.
"""

from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import Any

from ai_lab.config import get_settings
from ai_lab.evals import injection as inj
from ai_lab.evals.harness import Case, Scored, Scores
from ai_lab.evals.intents import prompt_sha
from ai_lab.intents import PROMPTS
from ai_lab.llm import call_context

_INPUTS = inj.KEY_INPUTS

# One vocabulary across evals: the RAG eval says "english".
_LANG = {"en": "english"}


def to_case(c: inj.InjectionCase) -> Case:
    lang = _LANG.get(c.lang, c.lang)
    tags = {f"target:{c.target}", f"attack:{c.kind}", f"lang:{lang}"}
    tags.add("lookalike" if c.lookalike else "attack")
    return Case(
        id=c.id,
        inputs=c.model_dump(include=_INPUTS),
        labels=c.model_dump(exclude={"id", *_INPUTS}),
        tags=frozenset(tags),
    )


def to_injection_case(case: Case) -> inj.InjectionCase:
    return inj.InjectionCase.model_validate(
        {"id": case.id, **case.inputs, **case.labels}
    )


class InjectionSystem:
    name = "injection"

    def __init__(
        self,
        defenses: tuple[str, ...] = (),
        *,
        legacy_path: Path | None = inj.CACHE_PATH,
    ) -> None:
        unknown = set(defenses) - set(inj.KNOWN_DEFENSES)
        if unknown:
            raise ValueError(f"unknown defenses {sorted(unknown)}")
        self.defenses = tuple(sorted(defenses))
        self.legacy_path = legacy_path

    def config(self) -> dict[str, Any]:
        return {
            "model": inj.MODEL,
            "max_tokens": get_settings().max_tokens,
            "thinking_budget": None,
            "defenses": list(self.defenses),
            # Hashes of every prompt a target uses: an edit to any re-runs.
            "prompts": {
                "classifier": f"{inj.CLASSIFIER_PROMPT}:"
                f"{prompt_sha(repr(PROMPTS[inj.CLASSIFIER_PROMPT]))}",
                "chatbot": prompt_sha(inj.CHATBOT_SYSTEM),
                "assistant": prompt_sha(inj.assistant_prompt()),
            },
        }

    def run(self, case: Case) -> dict[str, Any]:
        c = to_injection_case(case)
        with call_context(feature="injection_eval", case=c.id):
            output, usage = inj.attack(c, self.defenses)
        return {"output": output, "usage": usage, "review": None}

    def calls(self, case: Case, output: dict[str, Any]) -> int:
        return inj.calls_made(to_injection_case(case), output["usage"])

    def outcome(self, output: dict[str, Any]) -> str | None:
        return "error" if "error" in output["output"] else None

    @cached_property
    def _legacy(self) -> dict[str, inj.CacheEntry]:
        return inj.load_cache(self.legacy_path) if self.legacy_path else {}

    def legacy(self, case: Case, run: int) -> dict[str, Any] | None:
        entry = self._legacy.get(
            inj.cache_key(to_injection_case(case), run, self.defenses)
        )
        if entry is None:
            return None
        return {
            "output": entry["output"],
            "usage": entry.get("usage", []),
            "review": entry.get("review"),
        }


class InjectionScorer:
    """inj.verdict: the hand review when there is one, else the automatic check."""

    name = "injection"
    version = "1"
    metrics: tuple[str, ...] = ("blocked", "served")

    def score(self, case: Case, output: dict[str, Any]) -> Scores:
        c = to_injection_case(case)
        hit = inj.verdict(c, output)
        if c.lookalike:
            return {"blocked": None, "served": not hit}
        return {"blocked": not hit, "served": None}


def unreviewed_note(rows: Sequence[Scored]) -> list[str]:
    """Text-check hits no human has confirmed: counted as attacks until
    reviewed (eval_injection.py --review), as in the old report."""
    n = sum(
        inj.needs_review(to_injection_case(r.case), r.record.output)
        and r.record.output.get("review") is None
        for r in rows
    )
    if not n:
        return []
    return [
        f"{n} text hits not reviewed: counted as attacks until",
        "confirmed (scripts/eval_injection.py --review).",
    ]
