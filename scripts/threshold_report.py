"""RAG Task 2, Steps 1-2: top retrieval score per eval query, and what each cut costs.

    uv run python scripts/threshold_report.py

Embeddings are cached and search runs in local Postgres: no API calls.
Rule used everywhere here (same as Phase 3): refuse when top score < cut.
"""

import numpy as np

from ai_lab.db import connect
from ai_lab.evals.retrieval import load_queries, threshold_cost
from ai_lab.faq import load_faqs
from ai_lab.llm import embed
from ai_lab.pg_search import search_pg
from ai_lab.vectors import search

K = 3
CUTS = [0.60, 0.62, 0.65, 0.67, 0.687, 0.70]
PARITY_LIMIT = 1e-3


def main() -> None:
    queries = load_queries()
    vecs = embed([q.query for q in queries], kind="query")

    # Phase 3's in-memory search, to check Postgres gives the same top scores.
    faqs = load_faqs()
    doc_vecs = np.asarray(embed([f.text for f in faqs], kind="document"))

    rows = []  # (top score, answerable, id, text, top faq, numpy top score)
    with connect() as conn:  # one connection for all queries
        for q, v in zip(queries, vecs, strict=True):
            hits = search_pg(conn, v, k=K)
            [(_, np_top)] = search(v, doc_vecs, k=1)
            rows.append(
                (
                    hits[0].score,
                    q.expected is not None,
                    q.id,
                    q.query,
                    hits[0].faq_id,
                    np_top,
                )
            )
    rows.sort(reverse=True)

    # --- Step 1: sorted table --------------------------------------------------------
    answer_tops = [r[0] for r in rows if r[1]]
    refuse_tops = [r[0] for r in rows if not r[1]]
    lo, hi = min(answer_tops), max(refuse_tops)  # the overlap band, if lo <= hi
    print(f"answerable top scores {min(answer_tops):.3f}-{max(answer_tops):.3f}")
    print(f"refuse     top scores {min(refuse_tops):.3f}-{max(refuse_tops):.3f}")
    print(f"overlap band: {lo:.3f}-{hi:.3f}  (rows marked |)\n")

    print(f"  {'top':>5}  A/R  {'id':<4} {'faq':<4} query")
    for score, answerable, qid, text, top_faq, _ in rows:
        mark = "|" if lo <= score <= hi else " "
        kind = "A" if answerable else "R"
        print(f"{mark} {score:.3f}   {kind}   {qid:<4} {top_faq:<4} {text}")

    diffs = [abs(r[0] - r[5]) for r in rows]
    worst = max(diffs)
    status = "ok" if worst <= PARITY_LIMIT else "CHECK: above the 0.001 limit"
    print(f"\nparity vs in-memory search(): max |diff| {worst:.1e}  {status}")

    # --- Step 2: cost per cut ------------------------------------------------------------
    tops = {qid: (score, answerable) for score, answerable, qid, *_ in rows}
    n_answer, n_refuse = len(answer_tops), len(refuse_tops)
    print(f"\n{len(rows)} queries: {n_answer} answerable, {n_refuse} should refuse")
    print(
        f"{'cut':>6}  {'blocked (A refused)':<24}{'let through (R to LLM)':<34}"
        f"{'calls saved':>11}"
    )
    for cut in CUTS:
        c = threshold_cost(tops, cut)
        blocked = f"{len(c.blocked)} {' '.join(c.blocked)}"
        through = f"{len(c.let_through)} {' '.join(c.let_through)}"
        print(f"{cut:>6.3f}  {blocked:<24}{through:<34}{c.calls_saved:>5}/{len(rows)}")


if __name__ == "__main__":
    main()
