"""The RAG eval on the harness: cases from retrieval.jsonl, answer() as the system,
score_case() as one scorer and the LLM judge as another.

Ported, not rewritten: scoring is evals.rag.score_case, the output is the same
dict the old cache stored, and old cached results are read through under their
old keys (System.legacy). On those, the numbers must equal eval_rag.py's.
"""

import logging
import time
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import Any

from ai_lab.config import get_settings
from ai_lab.evals import judge as judge_mod
from ai_lab.evals import rag as rag_eval
from ai_lab.evals.harness import Case, Scores
from ai_lab.evals.retrieval import Query
from ai_lab.llm import LLMError, StructuredOutputError, call_context
from ai_lab.rag import (
    PROMPT_VERSION,
    SCORE_THRESHOLD,
    RagResult,
    RagUnavailable,
    answer,
    apply_guard,
)

logger = logging.getLogger(__name__)

K = 3
RAG_METRICS = rag_eval.METRICS


# --- cases ------------------------------------------------------------------------


def to_case(q: Query) -> Case:
    tags = {"heldout" if q.heldout else "tuned", f"lang:{q.lang}"}
    if q.expected is None:
        tags.add("refuse")
    if q.id in rag_eval.VARIED:
        tags.add("varied")
    return Case(
        id=q.id,
        inputs={"query": q.query},
        labels=q.model_dump(exclude={"id", "query", "heldout"}),
        tags=frozenset(tags),
    )


def to_query(case: Case) -> Query:
    return Query(
        id=case.id,
        query=case.inputs["query"],
        heldout="heldout" in case.tags,
        **case.labels,
    )


def runs_for(runs: int) -> Callable[[Case], int]:
    """`runs` runs for the VARIED queries, 1 for the rest (as eval_rag.py)."""
    return lambda case: runs if "varied" in case.tags else 1


# --- output -----------------------------------------------------------------------


def to_output(result: RagResult) -> dict[str, Any]:
    """The same fields the old cache stored, so both read the same way."""
    return {
        "outcome": result.outcome,
        "answer": result.answer.model_dump(mode="json"),
        "sources": [s.model_dump(mode="json") for s in result.sources],
        "rejected": result.rejected.model_dump(mode="json")
        if result.rejected
        else None,
        "timings_ms": result.timings_ms,
    }


def to_result(output: dict[str, Any]) -> RagResult:
    """What the user saw. apply_guard: outputs from before the output guard get
    it now, exactly as eval_rag.py does."""
    return apply_guard(rag_eval.from_entry(output))


# --- system -----------------------------------------------------------------------


class RagSystem:
    name = "rag"

    def __init__(
        self,
        *,
        k: int = K,
        answer_fn: Callable[[str], RagResult] | None = None,
        legacy_path: Path | None = rag_eval.CACHE_PATH,
    ) -> None:
        self.k = k
        self._answer = answer_fn or (lambda text: answer(text, k=self.k))
        self.legacy_path = legacy_path

    def config(self) -> dict[str, Any]:
        s = get_settings()
        return {
            "prompt_version": PROMPT_VERSION,
            "model": s.default_model,
            "max_tokens": s.max_tokens,
            "thinking_budget": None,
            "embed_model": s.embed_model,
            "threshold": SCORE_THRESHOLD,
            "k": self.k,
        }

    def run(self, case: Case) -> dict[str, Any]:
        try:
            with call_context(feature="rag_eval", case=case.id):
                return to_output(self._answer(case.inputs["query"]))
        except RagUnavailable as e:
            cause = e.__cause__
            if isinstance(cause, LLMError):
                raise cause from e
            raise LLMError(f"{e.stage} unavailable: {cause}") from e

    def calls(self, case: Case, output: dict[str, Any]) -> int:
        return 0 if output["outcome"] in rag_eval.NO_LLM_CALL else 1

    def outcome(self, output: dict[str, Any]) -> str | None:
        return output["outcome"]

    @cached_property
    def _legacy(self) -> dict[str, rag_eval.CacheEntry]:
        return rag_eval.load_cache(self.legacy_path) if self.legacy_path else {}

    def legacy(self, case: Case, run: int) -> dict[str, Any] | None:
        c = self.config()
        key = rag_eval.cache_key(
            case.inputs["query"],
            run,
            prompt_version=c["prompt_version"],
            model=c["model"],
            embed_model=c["embed_model"],
            threshold=c["threshold"],
            k=c["k"],
        )
        entry = self._legacy.get(key)
        if entry is None:
            return None
        return {f: entry.get(f) for f in ("outcome", "answer", "sources", "rejected")}


# --- scorers ----------------------------------------------------------------------


class RagScorer:
    """evals.rag.score_case: retrieval, decision, answer, citation, language."""

    name = "rag"
    version = "1"
    metrics: tuple[str, ...] = RAG_METRICS

    def score(self, case: Case, output: dict[str, Any]) -> Scores:
        s = rag_eval.score_case(to_query(case), to_result(output))
        return {m: getattr(s, m) for m in RAG_METRICS}


class JudgeScorer:
    """faithful and relevant from the LLM judge, on what the user was shown.

    Only for replies the model wrote (answered, refused): a fixed FALLBACK says
    nothing about the model. Verdicts live in the judge's own cache. With
    allow_calls False, a verdict not cached yet is None (not judged), not a
    failure.
    """

    name = "judge"
    metrics: tuple[str, ...] = ("faithful", "relevant")

    def __init__(
        self,
        model: str = judge_mod.JUDGE_MODEL,
        *,
        allow_calls: bool = True,
        cache_path: Path = judge_mod.CACHE_PATH,
        rpm: int = 8,
        judge_fn: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.allow_calls = allow_calls
        self.cache_path = cache_path
        self.gap = 60.0 / rpm if rpm > 0 else 0.0
        self._judge = judge_fn or judge_mod.judge
        self._sleep = sleep
        self.version = f"{judge_mod.JUDGE_PROMPT_VERSION}@{model}"
        self._cache = judge_mod.load_cache(cache_path)
        self.quota_hit = False  # after one daily-quota 429, stop asking this run
        # Judge keys that should have a verdict but don't (no calls allowed,
        # quota, bad output). Their metrics are INCOMPLETE, not "not applicable".
        self._pending: set[str] = set()

    def pending(self) -> int:
        """Replies that should have been judged and weren't (yet)."""
        return len(self._pending)

    def _input(self, case: Case, result: RagResult) -> judge_mod.JudgeInput:
        return judge_mod.JudgeInput(
            id=f"rag.{case.id}",
            question=case.inputs["query"],
            sources=[
                judge_mod.CaseSource(
                    faq_id=s.faq_id, question=s.question, answer=s.answer
                )
                for s in result.sources
            ],
            answer=result.answer.answer,
        )

    def score(self, case: Case, output: dict[str, Any]) -> Scores:
        none: Scores = {"faithful": None, "relevant": None}
        result = to_result(output)
        if result.outcome not in rag_eval.MODEL_WROTE:
            return none
        ji = self._input(case, result)
        key = judge_mod.cache_key(
            ji, prompt_version=judge_mod.JUDGE_PROMPT_VERSION, model=self.model
        )
        entry = self._cache.get(key)
        if entry is None:
            if not self.allow_calls or self.quota_hit:
                self._pending.add(key)
                return none
            try:
                with call_context(feature="judge_eval", case=ji.id):
                    verdict, _ = self._judge(ji, model=self.model)
            except StructuredOutputError as e:
                logger.warning("judge output unusable for %s: %s", ji.id, e)
                self._pending.add(key)
                return none
            except LLMError as e:
                logger.warning("judge unavailable for %s: %s", ji.id, e)
                self.quota_hit = e.status == 429
                self._pending.add(key)
                return none
            entry = {
                "key": key,
                "id": ji.id,
                "split": "rag",
                "prompt_version": judge_mod.JUDGE_PROMPT_VERSION,
                "model": self.model,
                "verdict": verdict.model_dump(mode="json"),
            }
            self._cache[key] = entry
            rag_eval.append_entry(entry, self.cache_path)
            if self.gap:
                self._sleep(self.gap)
        self._pending.discard(key)
        v = judge_mod.verdict_of(entry)
        return {"faithful": v.faithful, "relevant": v.relevant}
