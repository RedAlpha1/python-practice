"""Task 3/4: does search() find the right FAQ, and does it beat word overlap?

    uv run python scripts/eval_retrieval.py                 # with prefixes
    uv run python scripts/eval_retrieval.py --no-prefixes   # Task 4
    uv run python scripts/eval_retrieval.py --set hard      # Phase 7, dev split
    uv run python scripts/eval_retrieval.py --set hard --split test   # end of phase only

Embeddings come from embed(), so they are cached: a rerun makes no API calls.
"""

import argparse

from ai_lab.evals.retrieval import (
    HARD_QUERIES_PATH,
    RRF_TOP_N,
    K,
    Query,
    best_threshold,
    both_at_k,
    keyword_matches,
    keyword_rank,
    load_queries,
    margin,
    rank_of,
    rrf,
    score,
)
from ai_lab.faq import Faq, load_faqs
from ai_lab.llm import embed
from ai_lab.vectors import search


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
    args = parser.parse_args()
    prefixed = not args.no_prefixes
    if args.set == "hard":
        main_hard(prefixed, args.split)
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


def main_hard(prefixed: bool, split: str) -> None:
    """Phase 7 hard set: recall@1/@3 and MRR per kind, plus both@3 for two-topic."""
    faqs = load_faqs()
    ids = [f.id for f in faqs]
    hard = load_queries(HARD_QUERIES_PATH)
    if split != "all":
        hard = [q for q in hard if q.split == split]

    doc_vecs = embed([f.text for f in faqs], kind="document", prefixed=prefixed)
    vecs = embed([q.query for q in hard], kind="query", prefixed=prefixed)
    hits = [[(ids[i], s) for i, s in search(v, doc_vecs, k=len(faqs))] for v in vecs]
    kw = [keyword_rank(q.query, faqs) for q in hard]
    emb = [[i for i, _ in h] for h in hits]
    # naive: full rankings, zero-overlap FAQs in file order. Kept as the before.
    naive = [rrf([k, e]) for k, e in zip(kw, emb, strict=True)]
    fused = [
        rrf([keyword_matches(q.query, faqs), e], top_n=RRF_TOP_N)
        for q, e in zip(hard, emb, strict=True)
    ]
    methods = {
        "keywords": kw,
        "embeddings" + ("" if prefixed else " (no prefixes)"): emb,
        "rrf naive": naive,
        f"rrf top{RRF_TOP_N}, kw overlap>0": fused,
    }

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
        for name, rankings in methods.items():
            rs = [rankings[i] for i in idx]
            s = score(qs, rs)
            both = both_at_k(qs, rs)
            both_s = f"{both:8.2f}" if both is not None else f"{'':8}"
            print(
                f"{kind:<11}{len(qs):>3}  {name:<26}{s['recall@1']:9.2f}"
                f"{s['recall@3']:9.2f}{s['mrr']:7.2f}{both_s}"
            )

    print(
        f"\n{'id':<4} {'kind':<10} {'split':<5} {'exp':<4} {'kw':>3} {'emb':>3}"
        f" {'naiv':>4} {'rrf':>3}  {'also@emb':<10}{'top':>6}  emb top 3"
    )
    for q, k, e, n, f, h in zip(hard, kw, emb, naive, fused, hits, strict=True):
        also = " ".join(f"{a}:{rank_of(a, e)}" for a in q.also)
        if q.expected is None:  # no FAQ answers it: the top score is what matters
            exp, rk, re_, rn, rf = "-", "-", "-", "-", "-"
            flag = "  (should refuse)"
        else:
            exp = q.expected
            rk, re_, rn, rf = (rank_of(exp, r) for r in (k, e, n, f))
            solved = {q.expected, *q.also} <= set(e[:K]) if q.also else re_ == 1
            flag = "" if solved else "  <-"
        print(
            f"{q.id:<4} {q.kind or '':<10} {q.split or '':<5} {exp:<4} {rk!s:>3} "
            f"{re_!s:>3} {rn!s:>4} {rf!s:>3}  {also:<10}{h[0][1]:6.3f}  {' '.join(e[:K])}{flag}"
        )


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
