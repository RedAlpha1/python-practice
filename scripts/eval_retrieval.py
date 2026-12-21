"""Task 3/4: does search() find the right FAQ, and does it beat word overlap?

    uv run python scripts/eval_retrieval.py                 # with prefixes
    uv run python scripts/eval_retrieval.py --no-prefixes   # Task 4
    uv run python scripts/eval_retrieval.py --set hard      # Phase 7, dev split
    uv run python scripts/eval_retrieval.py --set hard --split test   # end of phase only
    uv run python scripts/eval_retrieval.py --set hard --fts-config english
    uv run python scripts/eval_retrieval.py --set hard --rewrite   # + query rewriting
    uv run --extra rerank python scripts/eval_retrieval.py --set hard --rewrite  # + rerank

--set hard also runs the Postgres methods (fts_pg, hybrid_pg) when the database
is up: docker compose up -d && uv run python scripts/migrate.py

Embeddings come from embed(), so they are cached: a rerun makes no API calls.
"""

import argparse
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import psycopg

from ai_lab.db import connect
from ai_lab.evals.retrieval import (
    HARD_QUERIES_PATH,
    K,
    Query,
    best_threshold,
    both_at_k,
    keyword_matches,
    keyword_rank,
    load_queries,
    margin,
    rank_of,
    score,
)
from ai_lab.evals.suite_rag import REWRITE_CACHE_PATH
from ai_lab.faq import Faq, load_faqs
from ai_lab.fusion import RRF_TOP_N, rrf
from ai_lab.llm import embed
from ai_lab.pg_search import FTS_CONFIGS, hybrid_search_pg, keyword_search_pg
from ai_lab.rerank import CrossEncoderReranker, LlmReranker
from ai_lab.rewrite import REWRITE_MODEL, RewriteResult, rewrite
from ai_lab.vectors import search

# Committed like the other eval caches: the rewrites are part of the result,
# worth reading in review, and a rerun must not spend quota or change them.
# Shared with the RAG eval.
REWRITE_CACHE = REWRITE_CACHE_PATH
RERANK_CACHE = Path("data/evals/cache/rerank.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-prefixes", action="store_true")
    parser.add_argument("--set", choices=["main", "hard"], default="main")
    parser.add_argument(
        "--split",
        choices=["dev", "test", "all"],
        default="dev",
        help="hard set only. test is for the end of the phase: don't tune on it",
    )
    parser.add_argument(
        "--fts-config",
        choices=sorted(FTS_CONFIGS),
        default="simple",
        help="hard set only: text-search config for fts_pg and hybrid_pg",
    )
    parser.add_argument(
        "--rewrite",
        action="store_true",
        help="hard set only: add query-rewriting methods (LLM calls, cached)",
    )
    args = parser.parse_args()
    prefixed = not args.no_prefixes
    if args.set == "hard":
        main_hard(prefixed, args.split, args.fts_config, args.rewrite)
        return

    faqs = load_faqs()
    everything = load_queries()
    queries = [q for q in everything if q.expected is not None]
    no_answer = [q for q in everything if q.expected is None]
    ids = [f.id for f in faqs]

    doc_vecs = embed([f.text for f in faqs], kind="document", prefixed=prefixed)
    query_vecs = embed([q.query for q in queries], kind="query", prefixed=prefixed)

    emb_hits = [
        [(ids[i], s) for i, s in search(v, doc_vecs, k=len(faqs))] for v in query_vecs
    ]
    emb_rankings = [[i for i, _ in hits] for hits in emb_hits]
    margins = [
        margin(q.expected, h)
        for q, h in zip(queries, emb_hits, strict=True)
        if q.expected is not None
    ]
    kw_rankings = [keyword_rank(q.query, faqs) for q in queries]

    label = "embeddings" + ("" if prefixed else " (no prefixes)")
    print(f"{'method':<26}{'recall@1':>9}{'recall@3':>9}{'mrr':>7}")
    for name, rankings in (("keywords", kw_rankings), (label, emb_rankings)):
        s = score(queries, rankings)
        print(f"{name:<26}{s['recall@1']:9.2f}{s['recall@3']:9.2f}{s['mrr']:7.2f}")

    print(
        f"embedding margin: mean {sum(margins) / len(margins):+.3f}  "
        f"min {min(margins):+.3f}"
    )

    print(
        f"\n{'id':<4} {'lang':<10} {'exp':<4} {'kw':>3} {'emb':>3} {'margin':>7}"
        "  emb top 3"
    )
    for q, kw, emb, m in zip(queries, kw_rankings, emb_rankings, margins, strict=True):
        assert q.expected is not None
        flag = "" if rank_of(q.expected, emb) == 1 else "  <-"
        print(
            f"{q.id:<4} {q.lang:<10} {q.expected:<4} {rank_of(q.expected, kw):>3} "
            f"{rank_of(q.expected, emb):>3} {m:+7.3f}  {' '.join(emb[:K])}{flag}"
        )

    report_no_answer(queries, emb_hits, no_answer, faqs, prefixed)


def timed[T](
    fn: Callable[[int], T], n: int, warmup: bool = True
) -> tuple[list[T], list[float]]:
    """fn(i) for i in range(n), with each call's wall time in ms.

    warmup: one untimed call first, so first-use costs (a cold plan cache, lazy
    imports) don't land on query 0.
    """
    if warmup and n:
        fn(0)
    out: list[T] = []
    ms: list[float] = []
    for i in range(n):
        t = time.perf_counter()
        out.append(fn(i))
        ms.append((time.perf_counter() - t) * 1000)
    return out, ms


def main_hard(prefixed: bool, split: str, fts_config: str, with_rewrite: bool) -> None:
    """Phase 7 hard set: recall@1/@3 and MRR per kind, plus both@3 for two-topic.

    Latency is per query, retrieval only: query embeddings come from the cache,
    so the embed API call every method except keywords needs in production is
    not in the numbers.
    """
    faqs = load_faqs()
    ids = [f.id for f in faqs]
    n_faqs = len(faqs)
    hard = load_queries(HARD_QUERIES_PATH)
    if split != "all":
        hard = [q for q in hard if q.split == split]
    n = len(hard)

    doc_vecs = embed([f.text for f in faqs], kind="document", prefixed=prefixed)
    doc_matrix = np.asarray(doc_vecs)  # stacked once, as a server would at startup
    vecs = embed([q.query for q in hard], kind="query", prefixed=prefixed)
    hits = [[(ids[i], s) for i, s in search(v, doc_matrix, k=n_faqs)] for v in vecs]

    def emb_rank(i: int) -> list[str]:
        return [ids[j] for j, _ in search(vecs[i], doc_matrix, k=n_faqs)]

    kw, kw_ms = timed(lambda i: keyword_rank(hard[i].query, faqs), n)
    emb, emb_ms = timed(emb_rank, n)
    # naive: full rankings, zero-overlap FAQs in file order. Kept as the before.
    naive, naive_ms = timed(
        lambda i: rrf([keyword_rank(hard[i].query, faqs), emb_rank(i)]), n
    )
    fused, fused_ms = timed(
        lambda i: rrf(
            [keyword_matches(hard[i].query, faqs), emb_rank(i)], top_n=RRF_TOP_N
        ),
        n,
    )
    methods = {
        "keywords": (kw, kw_ms),
        "embeddings" + ("" if prefixed else " (no prefixes)"): (emb, emb_ms),
        "rrf naive": (naive, naive_ms),
        f"rrf top{RRF_TOP_N}, kw overlap>0": (fused, fused_ms),
    }
    pg = pg_methods(hard, vecs, n_faqs, fts_config) if prefixed else None
    if pg is None and not prefixed:
        print("Postgres rows skipped: faq_chunks holds prefixed vectors only")
    methods |= pg or {}
    shorts = ["kw", "emb", "naiv", "rrf"] + (["fts", "hyb"] if pg else [])
    rewrites: list[RewriteResult] = []
    if with_rewrite:
        rw_methods, rewrites = rewrite_methods(hard, vecs, faqs, doc_matrix)
        methods |= rw_methods
        shorts += ["rw", "o+rw", "rwh", "wtd"]
        reranked = rerank_methods(hard, emb, methods["orig+rewrite"][0], faqs)
        methods |= reranked
        shorts += [n.split()[0] for n in reranked]

    print(f"hard set, split={split}: {len(hard)} queries")
    print(
        f"\n{'kind':<11}{'n':>3}  {'method':<26}{'recall@1':>9}{'recall@3':>9}"
        f"{'mrr':>7}{'both@3':>8}"
    )
    kinds = sorted({q.kind for q in hard if q.kind}) + ["all"]
    for kind in kinds:
        idx = [
            i
            for i, q in enumerate(hard)
            if q.expected is not None and kind in ("all", q.kind)
        ]
        if not idx:
            continue
        qs = [hard[i] for i in idx]
        for name, (rankings, _) in methods.items():
            rs = [rankings[i] for i in idx]
            s = score(qs, rs)
            both = both_at_k(qs, rs)
            both_s = f"{both:8.2f}" if both is not None else f"{'':8}"
            print(
                f"{kind:<11}{len(qs):>3}  {name:<26}{s['recall@1']:9.2f}"
                f"{s['recall@3']:9.2f}{s['mrr']:7.2f}{both_s}"
            )

    print(
        "\nlatency per query, ms (retrieval, embeddings cached; rewrite rows add"
        " the rewrite call as first measured; A1-B2 rows are the rerank step"
        " alone)"
    )
    print(f"{'method':<26}{'p50':>8}{'p95':>8}{'max':>8}")
    for name, (_, ms) in methods.items():
        p95 = statistics.quantiles(ms, n=20)[-1] if len(ms) > 1 else ms[0]
        print(f"{name:<26}{statistics.median(ms):8.2f}{p95:8.2f}{max(ms):8.2f}")

    rankings = [r for r, _ in methods.values()]
    emb = rankings[1]
    head = " ".join(f"{s:>4}" for s in shorts)
    print(
        f"\n{'id':<4} {'kind':<10} {'split':<5} {'exp':<4} {head}"
        f"  {'also@emb':<10}{'top':>6}  emb top 3"
    )
    for i, (q, h) in enumerate(zip(hard, hits, strict=True)):
        e = emb[i]
        also = " ".join(f"{a}:{rank_of(a, e)}" for a in q.also)
        if q.expected is None:  # no FAQ answers it: the top score is what matters
            exp, ranks, flag = "-", ["-"] * len(shorts), "  (should refuse)"
        else:
            exp = q.expected
            ranks = [rank_of(exp, r[i]) for r in rankings]
            solved = {exp, *q.also} <= set(e[:K]) if q.also else ranks[1] == 1
            flag = "" if solved else "  <-"
        cells = " ".join(f"{r!s:>4}" for r in ranks)
        print(
            f"{q.id:<4} {q.kind or '':<10} {q.split or '':<5} {exp:<4} {cells}"
            f"  {also:<10}{h[0][1]:6.3f}  {' '.join(e[:K])}{flag}"
        )
        if rewrites:
            r = rewrites[i]
            said = " | ".join(r.queries) or (
                f"(failed: {r.error})" if r.error else "(no rewrite)"
            )
            print(f"     {q.query}\n       -> {said}")

    if rewrites:
        report_rewrites(hard, rewrites)


def rerank_methods(
    hard: list[Query],
    emb: list[list[str]],
    orig_rw: list[list[str]],
    faqs: list[Faq],
) -> dict[str, tuple[list[list[str]], list[float]]]:
    """Rerank the top RRF_TOP_N of two first stages with two rerankers.

    A = embeddings of the original, B = orig+rewrite. 1 = cross-encoder,
    2 = LLM. Both rerank with the ORIGINAL message, never the rewrite.
    Latency = the rerank step alone: measured for the cross-encoder, the API
    call as first measured (cached since) for the LLM.
    """
    by_id = {f.id: f for f in faqs}
    n = len(hard)

    def top(rankings: list[list[str]], i: int) -> list[Faq]:
        return [by_id[x] for x in rankings[i][:RRF_TOP_N]]

    methods: dict[str, tuple[list[list[str]], list[float]]] = {}
    try:
        ce = CrossEncoderReranker()
    except ImportError as e:
        print(f"cross-encoder rows skipped, run with --extra rerank: {e}")
        ce = None
    if ce is not None:
        print(f"\ncross-encoder {ce.model_name}: load {ce.load_s:.1f} s (from disk)")
        for name, first in (
            ("A1 emb -> cross-enc", emb),
            ("B1 o+rw -> cross-enc", orig_rw),
        ):
            rankings, ms = timed(
                lambda i, r=first: ce.rerank(hard[i].query, top(r, i)), n
            )
            methods[name] = (rankings, ms)

    llm = LlmReranker(cache_path=RERANK_CACHE)
    for name, first in (("A2 emb -> llm", emb), ("B2 o+rw -> llm", orig_rw)):
        results = [
            llm.rerank_detailed(q.query, top(first, i)) for i, q in enumerate(hard)
        ]
        failed = [q.id for q, r in zip(hard, results, strict=True) if r.error]
        if failed:
            print(f"{name}: FAILED, kept retrieval order (not cached): {failed}")
        methods[name] = (
            [r.ids for r in results],
            [float(r.call_ms or 0) for r in results],
        )
    return methods


def rewrite_methods(
    hard: list[Query],
    vecs: list[list[float]],
    faqs: list[Faq],
    doc_matrix: np.ndarray,
) -> tuple[dict[str, tuple[list[list[str]], list[float]]], list[RewriteResult]]:
    """Three ways to use the rewrites, all in Python, all fused with rrf():

    rewrite: embeddings of the rewrites only (the original only if none came back).
    orig+rewrite: embeddings of the original AND each rewrite: a bad rewrite
      (drift) can't hide the right FAQ completely.
    orig+rewrite hybrid: the same plus keyword_matches on every text.
    orig+rewrite weighted: the rewrite ranking and the original's, weighted
      0.7 / 0.3 (fixed before the run, not tuned). Embeddings only.

    Latency = this query's rewrite API call as first measured (cached since;
    call_ms, so free-tier rate-limit waits are left out) plus retrieval.
    Embedding the rewrites is another API call, not included.
    """
    results = [rewrite(q.query, cache_path=REWRITE_CACHE) for q in hard]
    texts = sorted({t for r in results for t in r.queries})
    rw_vec = dict(zip(texts, embed(texts, kind="query"), strict=True)) if texts else {}
    ids = [f.id for f in faqs]
    n_faqs = len(faqs)

    def emb_of(v: list[float]) -> list[str]:
        return [ids[j] for j, _ in search(v, doc_matrix, k=n_faqs)]

    def only_rw(i: int) -> list[str]:
        qs = results[i].queries
        if not qs:  # failed or nothing better: fall back, as production would
            return emb_of(vecs[i])
        return rrf([emb_of(rw_vec[t]) for t in qs], top_n=RRF_TOP_N)

    def orig_rw(i: int) -> list[str]:
        lists = [emb_of(vecs[i])] + [emb_of(rw_vec[t]) for t in results[i].queries]
        return rrf(lists, top_n=RRF_TOP_N)

    def orig_rw_hybrid(i: int) -> list[str]:
        texts_vecs = [(hard[i].query, vecs[i])] + [
            (t, rw_vec[t]) for t in results[i].queries
        ]
        lists: list[list[str]] = []
        for text, v in texts_vecs:
            lists += [keyword_matches(text, faqs), emb_of(v)]
        return rrf(lists, top_n=RRF_TOP_N)

    n = len(hard)
    rw_ms = [float(r.call_ms or 0) for r in results]

    def orig_rw_weighted(i: int) -> list[str]:
        return rrf([only_rw(i), emb_of(vecs[i])], weights=[0.7, 0.3], top_n=RRF_TOP_N)

    methods: dict[str, tuple[list[list[str]], list[float]]] = {}
    for name, fn in (
        ("rewrite", only_rw),
        ("orig+rewrite", orig_rw),
        ("orig+rewrite hybrid", orig_rw_hybrid),
        ("orig+rewrite weighted", orig_rw_weighted),
    ):
        rankings, ms = timed(fn, n)
        methods[name] = (rankings, [a + b for a, b in zip(ms, rw_ms, strict=True)])
    return methods, results


def report_rewrites(hard: list[Query], results: list[RewriteResult]) -> None:
    """How the rewriter behaved: failures, queries per message, call latency."""
    failed = [q.id for q, r in zip(hard, results, strict=True) if r.error]
    counts = [len(r.queries) for r in results if not r.error]
    ms = [r.call_ms for r in results if r.call_ms is not None]
    print(f"\nrewriter {REWRITE_MODEL}: {len(results)} messages")
    if failed:
        print(f"  FAILED (searched with the original, not cached): {failed}")
    for c in sorted(set(counts)):
        print(f"  {c} quer{'y' if c == 1 else 'ies'}: {counts.count(c)} messages")
    if ms:
        p95 = statistics.quantiles(ms, n=20)[-1] if len(ms) > 1 else ms[0]
        print(
            f"  API call ms, first measured: p50 {statistics.median(ms):.0f}"
            f"  p95 {p95:.0f}  max {max(ms)}"
        )
    slow = sum(
        r.latency_ms - r.call_ms > 1000
        for r in results
        if r.latency_ms is not None and r.call_ms is not None
    )
    if slow:
        print(f"  {slow} calls also waited >1 s in retries (rate limits, 503s)")


def pg_methods(
    hard: list[Query], vecs: list[list[float]], n_faqs: int, config: str
) -> dict[str, tuple[list[list[str]], list[float]]] | None:
    """fts_pg and hybrid_pg over the hard set, or None if Postgres is down.

    k = every FAQ so MRR sees deep ranks. fts_pg still returns only FAQs sharing
    a word; hybrid_pg at most 2 x RRF_TOP_N.
    """
    try:
        conn = connect(connect_timeout=2)
    except psycopg.OperationalError as e:
        print(f"Postgres rows skipped, database not reachable: {e}")
        return None
    n = len(hard)
    with conn:
        fts, fts_ms = timed(
            lambda i: [
                h.faq_id
                for h in keyword_search_pg(conn, hard[i].query, n_faqs, config=config)
            ],
            n,
        )
        hyb, hyb_ms = timed(
            lambda i: hybrid_search_pg(
                conn, hard[i].query, vecs[i], n_faqs, config=config
            ),
            n,
        )
    return {
        f"fts_pg ({config})": (fts, fts_ms),
        f"hybrid_pg ({config})": (hyb, hyb_ms),
    }


def report_no_answer(
    queries: list[Query],
    emb_hits: list[list[tuple[str, float]]],
    no_answer: list[Query],
    faqs: list[Faq],
    prefixed: bool,
) -> None:
    """Can the top score tell 'has an answer' from 'has none'?"""
    if not no_answer:
        return
    ids = [f.id for f in faqs]
    doc_vecs = embed([f.text for f in faqs], kind="document", prefixed=prefixed)
    vecs = embed([q.query for q in no_answer], kind="query", prefixed=prefixed)
    none_hits = [[(ids[i], s) for i, s in search(v, doc_vecs, k=1)] for v in vecs]

    answer_tops = [h[0][1] for h in emb_hits]
    refuse_tops = [h[0][1] for h in none_hits]
    t, acc = best_threshold(answer_tops, refuse_tops)

    print(f"\nno-answer: {len(no_answer)} queries")
    print(f"answerable top score: {min(answer_tops):.3f} - {max(answer_tops):.3f}")
    print(f"no-answer  top score: {min(refuse_tops):.3f} - {max(refuse_tops):.3f}")
    print(f"best threshold {t:.3f}: accuracy {acc:.2f}")

    print("\nall queries by top score (A = should answer, R = should refuse)")
    rows = [
        (s, "A", q.id, h[0][0], q.query)
        for q, h, s in zip(queries, emb_hits, answer_tops, strict=True)
    ]
    rows += [
        (s, "R", q.id, h[0][0], f"{q.query}  [{q.note}]")
        for q, h, s in zip(no_answer, none_hits, refuse_tops, strict=True)
    ]
    for s, want, qid, top, text in sorted(rows, reverse=True):
        got = "A" if s >= t else "R"
        flag = "" if got == want else "  <- wrong"
        print(f"{s:.3f} {want} {qid:<4} {top:<4} {text}{flag}")


if __name__ == "__main__":
    main()
