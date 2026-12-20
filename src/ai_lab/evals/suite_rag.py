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
from ai_lab.evals.harness import PENDING, Case, Scores
from ai_lab.evals.retrieval import Query
from ai_lab.llm import LLMError, StructuredOutputError, call_context
from ai_lab.rag import (
    PROMPT_VERSION,
    RETRIEVAL,
    SCORE_THRESHOLD,
    RagResult,
    RagUnavailable,
    answer,
    apply_guard,
)
from ai_lab.rewrite import rewrite_query

logger = logging.getLogger(__name__)

K = 3
# Shared with scripts/eval_retrieval.py: one query is rewritten once, ever, and
# a rerun of the eval gets exactly the same rewrites.
REWRITE_CACHE_PATH = Path("data/evals/cache/rewrite.jsonl")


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
        # exclude_defaults: an optional field left at its default is not part of
        # the case. Adding a new optional field to Query then leaves every
        # existing case, and the case fingerprint, unchanged.
        labels=q.model_dump(exclude={"id", "query", "heldout"}, exclude_defaults=True),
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
    return {**rag_eval.result_fields(result), "timings_ms": result.timings_ms}


def to_result(output: dict[str, Any]) -> RagResult:
    """What the user saw. apply_guard: outputs from before the output guard get
    it now, exactly as eval_rag.py does."""
    return apply_guard(rag_eval.from_entry(output))


# --- system -----------------------------------------------------------------------


def _cached_rewrite(text: str) -> list[str]:
    return rewrite_query(text, cache_path=REWRITE_CACHE_PATH)


# What the old cache (eval_rag.py, before Phase 7) was made with.
LEGACY_RETRIEVAL = "embeddings"
# "rewrite": answer() as in production. "embeddings": no rewrite, which is
# exactly Phase 6 retrieval: to save a baseline on the unchanged system.
RETRIEVALS = ("rewrite", LEGACY_RETRIEVAL)


def _no_rewrite(text: str) -> list[str]:
    return []


class RagSystem:
    name = "rag"

    def __init__(
        self,
        *,
        k: int = K,
        answer_fn: Callable[[str], RagResult] | None = None,
        legacy_path: Path | None = rag_eval.CACHE_PATH,
        retrieval: str = "rewrite",
    ) -> None:
        if retrieval not in RETRIEVALS:
            raise ValueError(
                f"retrieval must be one of {RETRIEVALS}, got {retrieval!r}"
            )
        self.k = k
        self.retrieval = retrieval
        rewrite_fn = _cached_rewrite if retrieval == "rewrite" else _no_rewrite
        self._answer = answer_fn or (
            lambda text: answer(text, k=self.k, rewrite_fn=rewrite_fn)
        )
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
            "retrieval": RETRIEVAL if self.retrieval == "rewrite" else LEGACY_RETRIEVAL,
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

    @cached_property
    def _legacy_key_parts(self) -> dict[str, Any]:
        """The old cache key's per-system fields: fixed for the whole run."""
        c = self.config()
        fields = ("prompt_version", "model", "embed_model", "threshold", "k")
        return {f: c[f] for f in fields}

    def legacy(self, case: Case, run: int) -> dict[str, Any] | None:
        # The old cache predates rewriting and its key has no retrieval field:
        # every entry was made with embeddings-only retrieval. Never read it
        # for the current retrieval.
        if self.config()["retrieval"] != LEGACY_RETRIEVAL:
            return None
        key = rag_eval.cache_key(case.inputs["query"], run, **self._legacy_key_parts)
        entry = self._legacy.get(key)
        if entry is None:
            return None
        return {f: entry.get(f) for f in ("outcome", "answer", "sources", "rejected")}


# --- scorers ----------------------------------------------------------------------


class RagScorer:
    """evals.rag.score_case: retrieval, decision, answer, citation, language."""

    name = "rag"
    version = "1"
    metrics: tuple[str, ...] = rag_eval.METRICS

    def score(self, case: Case, output: dict[str, Any]) -> Scores:
        s = rag_eval.score_case(to_query(case), to_result(output))
        return {m: getattr(s, m) for m in rag_eval.METRICS}


class JudgeScorer:
    """faithful and relevant from the LLM judge, on what the user was shown.

    Only for replies the model wrote (answered, refused): a fixed FALLBACK says
    nothing about the model (None: not applicable). Verdicts live in the
    judge's own cache. A verdict that should exist but can't be had now (no
    calls allowed, the daily cap, unusable output) is PENDING, so the gate
    calls the metric INCOMPLETE instead of passing or failing it.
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
        self.version = f"{judge_mod.JUDGE_PROMPT_VERSION}@{model}"
        self._allow_calls = allow_calls
        self._cache_path = cache_path
        self._gap = 60.0 / rpm if rpm > 0 else 0.0
        self._judge = judge_fn or judge_mod.judge
        self._sleep = sleep
        self._cache = judge_mod.load_cache(cache_path)
        self._quota_hit = False  # after one daily-quota 429, stop asking this run

    def score(self, case: Case, output: dict[str, Any]) -> Scores:
        result = to_result(output)
        if result.outcome not in rag_eval.MODEL_WROTE:
            return {"faithful": None, "relevant": None}
        ji = judge_mod.JudgeInput(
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
        verdict = self._verdict(ji)
        if verdict is None:
            return {"faithful": PENDING, "relevant": PENDING}
        return {"faithful": verdict.faithful, "relevant": verdict.relevant}

    def _verdict(self, ji: judge_mod.JudgeInput) -> judge_mod.JudgeVerdict | None:
        """From the cache, else one judge call if allowed; None if unavailable."""
        prompt_version = judge_mod.JUDGE_PROMPT_VERSION
        key = judge_mod.cache_key(ji, prompt_version=prompt_version, model=self.model)
        if key in self._cache:
            return judge_mod.verdict_of(self._cache[key])
        if not self._allow_calls or self._quota_hit:
            return None
        try:
            with call_context(feature="judge_eval", case=ji.id):
                verdict, _ = self._judge(ji, model=self.model)
        except StructuredOutputError as e:
            logger.warning("judge output unusable for %s: %s", ji.id, e)
            return None
        except LLMError as e:
            logger.warning("judge unavailable for %s: %s", ji.id, e)
            self._quota_hit = e.status == 429
            return None
        entry = judge_mod.to_entry(
            key,
            ji,
            verdict,
            split="rag",
            prompt_version=prompt_version,
            model=self.model,
        )
        self._cache[key] = entry
        judge_mod.save_verdict(entry, self._cache_path)
        if self._gap:
            self._sleep(self._gap)
        return verdict
