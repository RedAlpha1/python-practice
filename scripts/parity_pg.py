"""Task 3: does search_pg() rank like the NumPy search()? All eval queries.

    docker compose up -d && uv run python scripts/load_faq.py
    uv run python -m scripts.parity_pg     # -m: it imports scripts.eval_retrieval

Both sides use the same cached vectors, so this makes no API calls.
"""

from ai_lab.db import connect
from ai_lab.faq import load_faqs, load_jsonl
from ai_lab.llm import embed
from ai_lab.pg_search import search_pg
from ai_lab.vectors import search
from scripts.eval_retrieval import QUERIES_PATH, Query, margin

FOCUS = "q01"


def main() -> None:
    faqs = load_faqs()
    queries = load_jsonl(QUERIES_PATH, Query)
    ids = [f.id for f in faqs]
    n = len(faqs)

    doc_vecs = embed([f.text for f in faqs], kind="document")
    query_vecs = embed([q.query for q in queries], kind="query")

    max_diff = 0.0
    rank_mismatch: list[str] = []
    top3_mismatch: list[str] = []
    with connect() as conn:
        for q, v in zip(queries, query_vecs, strict=True):
            np_hits = [(ids[i], s) for i, s in search(v, doc_vecs, k=n)]
            pg_hits = [(h.faq_id, h.score) for h in search_pg(conn, v, k=n)]
            assert len(pg_hits) == n, f"{q.id}: Postgres returned {len(pg_hits)} rows"

            pg_score = dict(pg_hits)
            max_diff = max(max_diff, *(abs(s - pg_score[f]) for f, s in np_hits))
            if [f for f, _ in np_hits] != [f for f, _ in pg_hits]:
                rank_mismatch.append(q.id)
            if [f for f, _ in np_hits[:3]] != [f for f, _ in pg_hits[:3]]:
                top3_mismatch.append(q.id)

            if q.id == FOCUS and q.expected is not None:
                for name, hits in (("numpy", np_hits), ("pg", pg_hits)):
                    order = [f for f, _ in hits]
                    print(
                        f"{FOCUS} {name:<5}: rank {order.index(q.expected) + 1}, "
                        f"margin {margin(q.expected, hits):+.6f}, "
                        f"top 3 {' '.join(order[:3])}, "
                        f"top score {hits[0][1]:.6f}"
                    )

    print(f"\nqueries: {len(queries)}  x  FAQs: {n}  = {len(queries) * n} scores")
    print(f"max |numpy - pg| score: {max_diff:.2e}")
    print(f"full ranking differs: {len(rank_mismatch)}/{len(queries)} {rank_mismatch}")
    print(f"top 3 differs:        {len(top3_mismatch)}/{len(queries)} {top3_mismatch}")


if __name__ == "__main__":
    main()
