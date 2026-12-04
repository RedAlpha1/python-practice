"""Task 5: HNSW vs exact search on the real FAQ table.

    uv run python -m scripts.hnsw_experiment

Settings are SET LOCAL inside rolled-back transactions: nothing persists.
Vectors come from the embed() cache: no API calls.
"""

import psycopg
from pgvector import HalfVector

from ai_lab import pg_search as P
from ai_lab.db import connect
from ai_lab.faq import load_jsonl
from ai_lab.llm import embed
from ai_lab.pg_search import search_pg
from scripts.eval_retrieval import QUERIES_PATH, Query

K = 3
EF_SEARCH = [1, 2, 3, 5, 10, 20, 40]
SMALL = "support"  # 2 of 30 FAQs: the category most likely to vanish


def force_hnsw(conn: psycopg.Connection) -> None:
    for setting in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
        conn.execute(f"SET LOCAL {setting} = off")


def run(conn, vecs, *, ef: int | None, iterative: bool = False, category=None):
    """ids per query. ef=None: exact (no HNSW)."""
    out = []
    with conn.transaction(force_rollback=True):
        if ef is None:
            conn.execute("SET LOCAL enable_indexscan = off")  # no HNSW: exact
        else:
            force_hnsw(conn)
            conn.execute(f"SET LOCAL hnsw.ef_search = {ef}")
            if iterative:
                conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        for v in vecs:
            out.append([h.faq_id for h in search_pg(conn, v, k=K, category=category)])
    return out


def plan(conn, vec, category=None) -> str:
    sql = P.SELECT_ROWS + (P.CATEGORY_FILTER if category else "") + P.ORDER
    params = {
        "q": HalfVector(vec),
        "model": "gemini-embedding-2",
        "k": K,
        "category": category,
    }
    rows = conn.execute("EXPLAIN " + sql, params).fetchall()  # pyright: ignore[reportArgumentType]
    # Keep the step names; drop detail lines (they print the 3072-number vector).
    steps = [r[0].strip().removeprefix("->").strip().split("  (")[0] for r in rows]
    return " -> ".join(s for s in steps if ":" not in s)


def main() -> None:
    queries = load_jsonl(QUERIES_PATH, Query)
    vecs = embed([q.query for q in queries], kind="query")
    q01 = next(i for i, q in enumerate(queries) if q.id == "q01")

    with connect() as conn:
        size = conn.execute(
            "SELECT pg_size_pretty(pg_relation_size('faq_chunks_embedding_hnsw')),"
            " pg_size_pretty(pg_total_relation_size('faq_chunks'))"
        ).fetchone()
        print(f"index size {size[0]}, table incl. indexes {size[1]}" if size else "")
        print(f"planner's own choice: {plan(conn, vecs[q01])}")

        exact = run(conn, vecs, ef=None)
        exact_small = run(conn, vecs, ef=None, category=SMALL)
        n_small = sum(len(r) for r in exact_small)
        print(
            f"\nexact: q01 {SMALL} -> {exact_small[q01]}, "
            f"{SMALL} rows over all queries {n_small}"
        )

        print(
            f"\n{'ef_search':>9} {'rows/q':>7} {'recall@3':>9}   "
            f"{SMALL}: q01 rows, all-query rows   (+ iterative_scan)"
        )
        for ef in EF_SEARCH:
            got = run(conn, vecs, ef=ef)
            rows = sum(len(r) for r in got) / len(got)
            recall = sum(len(set(g) & set(e)) for g, e in zip(got, exact, strict=True))
            recall /= sum(len(e) for e in exact)
            small = run(conn, vecs, ef=ef, category=SMALL)
            small_it = run(conn, vecs, ef=ef, category=SMALL, iterative=True)
            print(
                f"{ef:>9} {rows:>7.2f} {recall:>9.2f}   "
                f"{len(small[q01])}, {sum(map(len, small)):>2}/{n_small}"
                f"          ({len(small_it[q01])}, {sum(map(len, small_it)):>2}/{n_small})"
            )


if __name__ == "__main__":
    main()
