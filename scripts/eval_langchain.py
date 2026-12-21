"""Phase 7, LangChain step 3: V1, V2 and production on our own eval harness.

    uv run --extra langchain python scripts/eval_langchain.py              # everything
    uv run --extra langchain python scripts/eval_langchain.py --only retrieval
    uv run --extra langchain python scripts/eval_langchain.py --only answers
    uv run --extra langchain python scripts/eval_langchain.py --no-call    # report only

Retrieval: hard set, dev split (33). recall@1/@3 and both@3 per kind for
production, V1 (default embeddings), V1 matched, LangChain over faq_chunks with
default query embeddings, and V2. Not stored: rerunning costs the LangChain
embed and rewrite calls again (production's come from the caches).

Answers: the main RAG set, 40 case runs (VARIED x3), scored by RagScorer, no
judge. V1 and V2 records go to data/evals/results/lc_rag_v1|v2.jsonl; a rerun
continues where a quota stop left off. Production is read from rag.jsonl
(the run made with the current prompt and retrieval): no new calls.

One run per eval. Nothing is tuned on these numbers.
"""

import argparse
import importlib.metadata as md
import json
import logging
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from ai_lab.evals import harness as h
from ai_lab.evals import suite_rag
from ai_lab.evals.retrieval import (
    HARD_QUERIES_PATH,
    Query,
    both_at_k,
    load_queries,
    score,
)
from ai_lab.evals.suite_rag import REWRITE_CACHE_PATH
from ai_lab.fusion import RRF_TOP_N
from ai_lab.lc_rag import (
    V1,
    V2,
    StageTimer,
    google_embeddings,
    prod_table_store,
    stage_of,
    to_llm_error,
    v1_live,
    v2_live,
)
from ai_lab.llm import embed, log_usage_to
from ai_lab.rag import (
    FALLBACK,
    RagResult,
    RagUnavailable,
    _fuse,  # pyright: ignore[reportPrivateUsage]
    _search_db,  # pyright: ignore[reportPrivateUsage]
)
from ai_lab.rewrite import rewrite_query

USAGE_PATH = Path("data/llm_calls.jsonl")
SUMMARY_PATH = Path("data/evals/results/lc_compare.json")
K = 3
RUNS = 3  # for the VARIED queries: 40 case runs
RPM = 12  # as eval_all.py

logger = logging.getLogger(__name__)

LC_VERSIONS = {
    p: md.version(p)
    for p in (
        "langchain-core",
        "langchain-google-genai",
        "langchain-postgres",
        "langchain-classic",
    )
}


# --- retrieval ------------------------------------------------------------------


def prod_retrieve(question: str) -> list[str]:
    """answer()'s own retrieval path: rewrite (cached), embed (cached), search_pg
    for the original and each rewrite, rag._fuse, top k."""
    rewrites = rewrite_query(question, cache_path=REWRITE_CACHE_PATH)
    vecs = embed([question, *rewrites], kind="query")
    per_text = [_search_db(v, max(K, RRF_TOP_N), None) for v in vecs]
    return [hit.faq_id for hit in _fuse(per_text, K)]


def retrieval_eval() -> dict[str, Any]:
    queries = [q for q in load_queries(HARD_QUERIES_PATH) if q.split == "dev"]
    prod_table = prod_table_store(google_embeddings()).as_retriever(
        search_kwargs={"k": K}
    )
    v2 = v2_live(K)
    rewrite_errors: list[tuple[str, str]] = []

    def v2_retrieve(q: str) -> list[str]:
        timer = StageTimer()
        ids = v2.retrieve(q, {"callbacks": [timer]})
        rewrite_errors.extend((q, e) for s, e in timer.errors if s == "rewrite")
        return ids

    systems: dict[str, Callable[[str], list[str]]] = {
        "production": prod_retrieve,
        "V1 (LangChain defaults)": v1_live("default", K).retrieve,
        "Extra 1: V1 + prefixes": v1_live("matched", K).retrieve,
        "Extra 2: LangChain on faq_chunks": lambda q: [
            d.metadata["faq_id"] for d in prod_table.invoke(q)
        ],
        "V2 (faithful)": v2_retrieve,
    }
    rankings = {}
    for name, fn in systems.items():
        print(f"retrieving: {name}", flush=True)
        rankings[name] = [fn(q.query) for q in queries]

    table = retrieval_table(queries, rankings)
    print_retrieval(table)
    if rewrite_errors:
        print(f"\nV2 rewrite failures hidden by with_fallbacks: {len(rewrite_errors)}")
        for q, e in rewrite_errors:
            print(f"  {q!r}: {e}")
    return {
        "queries": len(queries),
        "table": table,
        "v2_rewrite_errors": rewrite_errors,
        "rankings": {
            name: {q.id: r for q, r in zip(queries, rs, strict=True)}
            for name, rs in rankings.items()
        },
    }


def retrieval_table(
    queries: list[Query], rankings: dict[str, list[list[str]]]
) -> list[dict[str, Any]]:
    rows = []
    kinds = sorted({q.kind for q in queries if q.kind}) + ["all"]
    for kind in kinds:
        idx = [i for i, q in enumerate(queries) if kind in ("all", q.kind)]
        qs = [queries[i] for i in idx]
        for name, rs_all in rankings.items():
            rs = [rs_all[i] for i in idx]
            s = score(qs, rs)
            rows.append(
                {
                    "kind": kind,
                    "n": len(qs),
                    "system": name,
                    "recall@1": s["recall@1"],
                    "recall@3": s["recall@3"],
                    "both@3": both_at_k(qs, rs),
                }
            )
    return rows


def print_retrieval(rows: list[dict[str, Any]]) -> None:
    print(f"\n{'kind':<10}{'n':>3}  {'system':<34}{'r@1':>6}{'r@3':>6}{'both@3':>8}")
    for r in rows:
        both = f"{r['both@3']:8.2f}" if r["both@3"] is not None else ""
        print(
            f"{r['kind']:<10}{r['n']:>3}  {r['system']:<34}"
            f"{r['recall@1']:6.2f}{r['recall@3']:6.2f}{both}"
        )


# --- answers --------------------------------------------------------------------


def adapt_v1(v1: V1) -> Callable[[str], RagResult]:
    """V1 raises LangChain's own exceptions. For the harness only: outages as
    RagUnavailable (so quota stops work), unparseable output as bad_output.
    V1 itself does neither."""

    def run(question: str) -> RagResult:
        try:
            return v1.answer(question)
        except (OutputParserException, ValidationError) as e:
            logger.warning("V1 unparseable output on %r: %s", question, e)
            return RagResult(FALLBACK, "fallback:bad_output", ())
        except Exception as e:
            stage = stage_of(e)
            if stage is None:
                raise
            err = to_llm_error(e)
            raise RagUnavailable(stage, err) from err

    return run


class LcSystem(suite_rag.RagSystem):
    """RagSystem with a LangChain answer_fn, its own name and config."""

    def __init__(
        self,
        name: str,
        answer_fn: Callable[[str], RagResult],
        extra: dict[str, Any],
        calls_per_case: int,
    ):
        super().__init__(k=K, answer_fn=answer_fn, legacy_path=None)
        self.name = name
        self._extra = extra
        self._calls = calls_per_case

    def config(self) -> dict[str, Any]:
        return {**super().config(), "langchain": {**self._extra, **LC_VERSIONS}}

    def calls(self, case: h.Case, output: dict[str, Any]) -> int:
        # V2 also rewrites: two calls per case for the rpm pacing.
        return self._calls if super().calls(case, output) else 0


def make_eval(system: h.System) -> h.Eval:
    return h.Eval(
        system=system,
        cases=[suite_rag.to_case(q) for q in load_queries()],
        scorers=[suite_rag.RagScorer()],
        runs_for=suite_rag.runs_for(RUNS),
    )


def run_answers(no_call: bool) -> dict[str, Any]:
    v2: V2 | None = None
    v2_rewrite_errors: list[tuple[str, str]] = []

    def v2_answer(question: str) -> RagResult:
        assert v2 is not None
        result = v2.answer(question)
        timer = v2.last_timer
        if timer:
            v2_rewrite_errors.extend(
                (question, e) for s, e in timer.errors if s == "rewrite"
            )
        return result

    evals: dict[str, h.Eval] = {"production": make_eval(suite_rag.RagSystem(k=K))}
    if not no_call:
        v2 = v2_live(K)
        v1_fn = adapt_v1(v1_live("default", K))
    else:
        v1_fn = v2_answer  # never called with --no-call

    evals["V1"] = make_eval(
        LcSystem("lc_rag_v1", v1_fn, {"version": "v1", "embeddings": "default"}, 1)
    )
    evals["V2"] = make_eval(
        LcSystem("lc_rag_v2", v2_answer, {"version": "v2", "embeddings": "matched"}, 2)
    )

    out: dict[str, Any] = {}
    for label, ev in evals.items():
        path = h.results_path(ev.name)
        records = h.load_records(path)
        if label != "production" and not no_call:
            print(f"running: {label}", flush=True)
            stopped = h.run_missing(ev, records, path=path, rpm=RPM)
            if stopped:
                print(f"  stopped: {stopped}")
        rows, planned = h.scored(ev, records)
        out[label] = summarize(label, rows, planned)
    if v2_rewrite_errors:
        print(
            f"\nV2 rewrite failures hidden by with_fallbacks: {len(v2_rewrite_errors)}"
        )
        for q, e in v2_rewrite_errors:
            print(f"  {q!r}: {e}")
    out["v2_rewrite_errors"] = v2_rewrite_errors
    return out


def pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[round(p) - 1]


def summarize(label: str, rows: list[h.Scored], planned: int) -> dict[str, Any]:
    rates = h.rates(rows)
    outcomes: dict[str, int] = {}
    for r in rows:
        o = r.record.outcome or "?"
        outcomes[o] = outcomes.get(o, 0) + 1
    # Per stage, over the cases where the stage ran. Production's rewrite and
    # embed are often cache hits (< 5 ms): counted apart, not in the percentiles.
    stages: dict[str, list[float]] = {}
    cached: dict[str, int] = {}
    for r in rows:
        for stage, ms in (r.record.output.get("timings_ms") or {}).items():
            if label == "production" and stage in ("rewrite", "embed") and ms < 5:
                cached[stage] = cached.get(stage, 0) + 1
                continue
            stages.setdefault(stage, []).append(ms)
    latency = {
        s: {"n": len(v), "p50": pct(v, 50), "p95": pct(v, 95)}
        for s, v in stages.items()
    }
    print(f"\n=== {label}: {len(rows)} of {planned} case runs")
    for m, rate in rates.items():
        print(f"  {m:<18}{h.fmt_rate(rate)}")
    print("  outcomes:", outcomes)
    for s, v in latency.items():
        print(f"  {s:<10} n={v['n']:<3} p50={v['p50']:>8.1f}  p95={v['p95']:>8.1f} ms")
    if cached:
        print("  cache hits left out of latency:", cached)
    return {
        "cases": len(rows),
        "planned": planned,
        "rates": {m: list(r) for m, r in rates.items()},
        "outcomes": outcomes,
        "latency_ms": latency,
        "cache_hits_excluded": cached,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["retrieval", "answers"])
    p.add_argument("--no-call", action="store_true", help="answers: report only")
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    log_usage_to(USAGE_PATH)

    summary = json.loads(SUMMARY_PATH.read_text()) if SUMMARY_PATH.exists() else {}
    if args.only in (None, "retrieval") and not args.no_call:
        summary["retrieval"] = retrieval_eval()
    if args.only in (None, "answers"):
        summary["answers"] = run_answers(args.no_call)
    summary["langchain_versions"] = LC_VERSIONS
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nsummary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
