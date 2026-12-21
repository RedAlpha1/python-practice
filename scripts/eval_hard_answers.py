"""Phase 7 end-to-end: answer() on the hard set, Phase 6 retrieval vs orig+rewrite.

    docker compose up -d
    uv run python scripts/eval_hard_answers.py              # dev split
    uv run python scripts/eval_hard_answers.py --split test   # end of phase only

The retrieval eval measures ranks; this measures what the user gets. Scored
with the RAG eval's score_case. The hard set has no key_facts, so
answer_correct is not measured: retrieval_hit (expected FAQ among the k
sources), decision, cited (model cites the expected FAQ), language_ok, and for
two-topic queries both_in_sources.

Every answer is cached in data/evals/cache/hard_answers.jsonl, keyed by
retrieval, query and everything that shapes the reply: a rerun makes no calls.
"""

import argparse
import time
from pathlib import Path
from typing import Any

from ai_lab.config import get_settings
from ai_lab.evals import rag as rag_eval
from ai_lab.evals.retrieval import HARD_QUERIES_PATH, Query, load_queries
from ai_lab.evals.suite_rag import REWRITE_CACHE_PATH
from ai_lab.jsonl_cache import JsonlCache, hash_json
from ai_lab.rag import (
    PROMPT_VERSION,
    RETRIEVAL,
    RagResult,
    RagUnavailable,
    answer,
    apply_guard,
)
from ai_lab.rewrite import rewrite_query

CACHE_PATH = Path("data/evals/cache/hard_answers.jsonl")
K = 3
# Seconds between uncached answer() calls. The free tier allows 15 requests a
# minute on flash-lite, and an uncached answer() can make 2 (rewrite + answer).
PACE_S = 8.0

RETRIEVALS: dict[str, Any] = {
    "phase6": lambda text: [],  # no rewrite: exactly Phase 6 retrieval
    "rewrite": lambda text: rewrite_query(text, cache_path=REWRITE_CACHE_PATH),
}
RETRIEVAL_CONFIG: dict[str, Any] = {"phase6": "embeddings", "rewrite": RETRIEVAL}

_cache = JsonlCache("hard answer")
_last_call = 0.0


def run(q: Query, retrieval: str) -> RagResult | None:
    """The cached answer, else one paced answer() call. None if the API is
    unavailable (quota): not cached, the next run tries again."""
    global _last_call
    s = get_settings()
    key = hash_json(
        {
            "query": q.query,
            "retrieval": RETRIEVAL_CONFIG[retrieval],
            "prompt_version": PROMPT_VERSION,
            "model": s.default_model,
            "embed_model": s.embed_model,
            "k": K,
        }
    )
    if (hit := _cache.get(key, CACHE_PATH)) is not None:
        return rag_eval.from_entry(hit["result"])
    time.sleep(max(0.0, _last_call + PACE_S - time.monotonic()))
    _last_call = time.monotonic()
    try:
        result = answer(q.query, k=K, rewrite_fn=RETRIEVALS[retrieval])
    except RagUnavailable as e:
        print(f"{q.id} {retrieval}: unavailable ({e.stage}), rerun to finish")
        return None
    _cache.put(
        key,
        {"id": q.id, "retrieval": retrieval, "result": rag_eval.result_fields(result)},
        CACHE_PATH,
    )
    return result


def rate(values: list[bool | None]) -> str:
    known = [v for v in values if v is not None]
    if not known:
        return f"{'-':>10}"
    return f"{sum(known):>3}/{len(known):<3}{sum(known) / len(known):4.0%}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument(
        "--retrieval",
        choices=[*RETRIEVALS, "both"],
        default="both",
        help="rewrite alone: after a prompt change, compare with the doc's numbers",
    )
    args = parser.parse_args()
    names = list(RETRIEVALS) if args.retrieval == "both" else [args.retrieval]
    hard = [q for q in load_queries(HARD_QUERIES_PATH) if q.split == args.split]

    results = {name: [run(q, name) for q in hard] for name in names}
    missing = sum(r is None for rs in results.values() for r in rs)
    if missing:
        print(
            f"\nINCOMPLETE: {missing} answers missing. Rerun: cached ones are reused."
        )
        return
    rows: dict[str, list[tuple[Query, RagResult, rag_eval.CaseScore]]] = {}
    for name, rs in results.items():
        rows[name] = []
        for q, r in zip(hard, rs, strict=True):
            assert r is not None
            result = apply_guard(r)
            rows[name].append((q, result, rag_eval.score_case(q, result)))

    print(f"answer() on the hard set, split={args.split}: {len(hard)} queries, k={K}")
    print("answer_correct not measured: the hard set has no key_facts\n")
    head = ["retrieval_hit", "decision", "cited", "language_ok", "both_in_src"]
    print(f"{'kind':<11}{'retrieval':<10}" + "".join(f"{h:>14}" for h in head))
    kinds = sorted({q.kind for q in hard if q.kind}) + ["all"]
    for kind in kinds:
        for name, rs in rows.items():
            sel = [(q, r, s) for q, r, s in rs if kind in ("all", q.kind)]
            both = [
                {q.expected, *q.also} <= {x.faq_id for x in r.sources}
                for q, r, _ in sel
                if q.kind == "two_topic"
            ]
            cols = [
                rate([s.retrieval_hit for _, _, s in sel]),
                rate([s.decision_correct for _, _, s in sel]),
                rate([s.citation_correct for _, _, s in sel]),
                rate([s.language_ok for _, _, s in sel]),
                rate(list(both)),
            ]
            print(f"{kind:<11}{name:<10}" + "".join(f"{c:>14}" for c in cols))

    if len(rows) < 2:
        print_answers(rows[names[0]])
        return
    print(f"\n{'id':<4} {'kind':<10} {'exp':<4}  {'phase6':<34} {'rewrite':<34}")
    for (q, r6, s6), (_, rr, sr) in zip(rows["phase6"], rows["rewrite"], strict=True):
        cells = []
        for r, s in ((r6, s6), (rr, sr)):
            src = " ".join(x.faq_id for x in r.sources)
            cite = ",".join(r.answer.citations) or "-"
            cells.append(f"{r.outcome:<18}{src:<12}c:{cite}"[:34])
        changed = (s6.retrieval_hit, s6.decision_correct, s6.citation_correct) != (
            sr.retrieval_hit,
            sr.decision_correct,
            sr.citation_correct,
        )
        print(
            f"{q.id:<4} {q.kind or '':<10} {q.expected or '-':<4}  {cells[0]:<34} "
            f"{cells[1]:<34}{'  *' if changed else ''}"
        )
        if changed:
            print(f"     {q.query}")
            for name, r in (("phase6", r6), ("rewrite", rr)):
                print(f"       {name}: {rag_eval.model_text(r)[:150]}")


def print_answers(rows: list[tuple[Query, RagResult, rag_eval.CaseScore]]) -> None:
    """One retrieval: every query with its outcome, sources and reply."""
    for q, r, s in rows:
        src = " ".join(x.faq_id for x in r.sources)
        cite = ",".join(r.answer.citations) or "-"
        flag = "" if s.decision_correct and s.citation_correct is not False else "  <-"
        print(
            f"\n{q.id:<4} {q.kind or '':<10} exp {q.expected}  {r.outcome}"
            f"  src {src}  cited {cite}{flag}"
        )
        print(f"     {q.query}\n     -> {rag_eval.model_text(r)[:200]}")


if __name__ == "__main__":
    main()
