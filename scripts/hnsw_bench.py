"""Task 5b: HNSW at 48,000 rows, clustered vs random. Results: Document/pgvector.md.

    uv run python scripts/hnsw_bench.py                  # both tables, reuse if loaded
    uv run python scripts/hnsw_bench.py --only random
    uv run python scripts/hnsw_bench.py --rebuild        # reload data, rebuild index
    uv run python scripts/hnsw_bench.py --drop           # remove both tables

Synthetic rows live in their own tables (bench_clustered, bench_random), never
in faq_chunks. This script owns them; they are not part of the sql/ migrations.
Real vectors come from the embed() cache: no API calls.
"""

import argparse
import json
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import numpy as np
import psycopg
from pgvector import HalfVector
from psycopg import sql as S

from ai_lab.db import connect
from ai_lab.evals.hnsw_bench import (
    DIMS,
    noisy_variants,
    random_unit,
    recall_at_k,
    sigma_for_cosine,
)
from ai_lab.evals.retrieval import load_queries
from ai_lab.faq import load_faqs
from ai_lab.llm import embed

TABLES = ("bench_clustered", "bench_random")
PER_FAQ = 1_600  # x 30 FAQs = 48,000 rows; the random table matches it
VARIANT_COS = 0.95  # how close a variant stays to its FAQ
RARE = 0.05  # share of rows the filter keeps
K = 10
N_QUERIES = 100
EF_SEARCH = [10, 40, 100, 200]
FILTER_EF = 40  # pgvector's default
SEED = 20261207

Mode = Literal["exact", "hnsw", "planner"]


# --- data ----------------------------------------------------------------------


def clustered_rows(rng: np.random.Generator) -> Iterator[tuple[str, np.ndarray]]:
    faqs = load_faqs()
    sigma = sigma_for_cosine(VARIANT_COS)
    for faq, vec in zip(
        faqs, embed([f.text for f in faqs], kind="document"), strict=True
    ):
        for v in noisy_variants(vec, PER_FAQ, sigma, rng):
            yield faq.id, v


def random_rows(rng: np.random.Generator) -> Iterator[tuple[str, np.ndarray]]:
    for _ in range(30):  # same 30 x 1,600 shape, in chunks to keep memory low
        for v in random_unit(PER_FAQ, rng):
            yield "random", v


def bench_queries(table: str, rng: np.random.Generator) -> np.ndarray:
    if table == "bench_random":
        return random_unit(N_QUERIES, rng)
    # The 24 real queries, round-robin, each with fresh noise: queries are near
    # real FAQs like real traffic, but never identical to a stored row.
    real = embed([q.query for q in load_queries()], kind="query")
    sigma = sigma_for_cosine(VARIANT_COS)
    return np.stack(
        [
            noisy_variants(real[i % len(real)], 1, sigma, rng)[0]
            for i in range(N_QUERIES)
        ]
    )


def load_table(conn: psycopg.Connection, table: str) -> None:
    rng = np.random.default_rng([SEED, TABLES.index(table)])
    rows = clustered_rows(rng) if table == "bench_clustered" else random_rows(rng)
    rare = rng.random(30 * PER_FAQ) < RARE
    t = S.Identifier(table)
    conn.execute(S.SQL("DROP TABLE IF EXISTS {}").format(t))
    conn.execute(
        S.SQL(
            """CREATE TABLE {} (
                   id        integer PRIMARY KEY,
                   source    text    NOT NULL,  -- FAQ id the variant came from
                   rare      boolean NOT NULL,  -- the 5% filter, unrelated to the vector
                   embedding halfvec({}) NOT NULL
               )"""
        ).format(t, S.Literal(DIMS))
    )
    copy_sql = S.SQL(
        "COPY {} (id, source, rare, embedding) FROM STDIN WITH (FORMAT BINARY)"
    ).format(t)
    start = time.perf_counter()
    with conn.cursor() as cur, cur.copy(copy_sql) as copy:
        copy.set_types(["int4", "text", "bool", "halfvec"])
        for i, (source, vec) in enumerate(rows):
            copy.write_row((i, source, bool(rare[i]), HalfVector(vec)))
    conn.execute(S.SQL("ANALYZE {}").format(t))
    conn.commit()
    print(f"  loaded {30 * PER_FAQ:,} rows in {time.perf_counter() - start:.0f} s")


def build_index(conn: psycopg.Connection, table: str) -> None:
    """Build the HNSW index, timed. The time is kept as the index's COMMENT, so a
    later run without --rebuild can still report it."""
    conn.execute("SET maintenance_work_mem = '1GB'")  # default 64 MB: graph won't fit
    idx = S.Identifier(f"{table}_hnsw")
    start = time.perf_counter()
    conn.execute(
        S.SQL(
            "CREATE INDEX {} ON {} USING hnsw (embedding halfvec_cosine_ops) "
            "WITH (m = 16, ef_construction = 64)"
        ).format(idx, S.Identifier(table))
    )
    seconds = time.perf_counter() - start
    info = json.dumps({"build_seconds": round(seconds, 1)})
    conn.execute(S.SQL("COMMENT ON INDEX {} IS {}").format(idx, S.Literal(info)))
    conn.commit()
    conn.execute("RESET maintenance_work_mem")


def table_exists(conn: psycopg.Connection, table: str) -> bool:
    row = conn.execute("SELECT to_regclass(%s) IS NOT NULL", (table,)).fetchone()
    return bool(row and row[0])


# --- measuring -----------------------------------------------------------------


@dataclass
class Run:
    ids: list[list[int]]
    sources: list[list[str]]  # FAQ id each returned row was made from
    sims: list[list[float]]  # cosine similarity of each returned row
    ms: list[float]  # server-side Execution Time per query
    plan: str  # node types of the first query's plan


def plan_steps(node: dict) -> list[str]:
    name = node["Node Type"]
    if "Index Name" in node:
        name += f" ({node['Index Name']})"
    if node.get("Workers Planned"):
        name += f" [{node['Workers Planned']} workers]"
    return [name] + [s for child in node.get("Plans", []) for s in plan_steps(child)]


def measure(
    conn: psycopg.Connection,
    table: str,
    queries: np.ndarray,
    mode: Mode,
    *,
    ef: int = FILTER_EF,
    iterative: bool = False,
    rare: bool = False,
) -> Run:
    where = S.SQL("WHERE rare" if rare else "")
    # Timed: ids only, the shape an app would send.
    query = S.SQL(
        "SELECT id FROM {} {} ORDER BY embedding <=> %(q)s LIMIT %(k)s"
    ).format(S.Identifier(table), where)
    # Not timed: also which FAQ each row came from and its similarity.
    fetch = S.SQL(
        "SELECT id, source, 1 - (embedding <=> %(q)s) FROM {} {} "
        "ORDER BY embedding <=> %(q)s LIMIT %(k)s"
    ).format(S.Identifier(table), where)
    explain = S.SQL("EXPLAIN (ANALYZE, TIMING OFF, FORMAT JSON) ") + query
    run = Run([], [], [], [], "")
    # Settings are SET LOCAL in a rolled-back transaction: nothing leaks out.
    with conn.transaction(force_rollback=True):
        if mode == "exact":
            conn.execute("SET LOCAL enable_indexscan = off")
        if mode == "hnsw":
            for setting in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
                conn.execute(S.SQL("SET LOCAL {} = off").format(S.Identifier(setting)))
        conn.execute(S.SQL("SET LOCAL hnsw.ef_search = {}").format(S.Literal(ef)))
        if iterative:
            conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
        for q in queries:
            params = {"q": HalfVector(q), "k": K}
            # The first run fetches the ids and warms the cache; the EXPLAIN
            # ANALYZE right after is the one timed.
            rows = conn.execute(fetch, params).fetchall()
            run.ids.append([r[0] for r in rows])
            run.sources.append([r[1] for r in rows])
            run.sims.append([float(r[2]) for r in rows])
            row = conn.execute(explain, params).fetchone()
            assert row is not None
            result = row[0][0]
            run.ms.append(result["Execution Time"])
            if not run.plan:
                run.plan = " > ".join(plan_steps(result["Plan"]))
    return run


def row(label: str, run: Run, truth: Run) -> str:
    """recall, rows/query, latency, plus two "how wrong is a miss" columns:

    same FAQ: share of returned rows from a FAQ that is also in the true top 10
      (clustered only: in the random table every row's source is "random").
    lost: queries where NO returned row is from a true-top-10 FAQ: the search
      ended in the wrong cluster altogether (clustered only).
    -sim: mean similarity of the true top 10 minus that of the returned rows.
      Near 0 = the misses were near-ties, as good as the right answer.
    """
    rows = sum(map(len, run.ids)) / len(run.ids)
    same = [
        s in set(t)
        for got, t in zip(run.sources, truth.sources, strict=True)
        for s in got
    ]
    lost = sum(
        bool(got) and not set(got) & set(t)
        for got, t in zip(run.sources, truth.sources, strict=True)
    )
    gap = [
        np.mean(t) - np.mean(g)
        for g, t in zip(run.sims, truth.sims, strict=True)
        if g and t
    ]
    return (
        f"  {label:<26}{recall_at_k(run.ids, truth.ids):>8.2f}{rows:>6.1f}"
        f"{np.median(run.ms):>8.1f}{np.percentile(run.ms, 95):>8.1f}"
        f"{np.mean(same) if same else 0:>9.2f}{lost:>6}{np.mean(gap):>9.4f}"
    )


def bench(conn: psycopg.Connection, table: str, rebuild: bool) -> None:
    print(f"\n=== {table} ===")
    if rebuild or not table_exists(conn, table):
        load_table(conn, table)
        build_index(conn, table)

    info = conn.execute(
        S.SQL(
            """SELECT count(*) FILTER (WHERE rare), count(*),
                      pg_size_pretty(pg_table_size(%(t)s::regclass)),
                      pg_size_pretty(pg_relation_size(%(i)s::regclass)),
                      obj_description(%(i)s::regclass, 'pg_class')
               FROM {}"""
        ).format(S.Identifier(table)),
        {"t": table, "i": f"{table}_hnsw"},
    ).fetchone()
    assert info is not None
    n_rare, n, table_size, index_size, comment = info
    build = json.loads(comment)["build_seconds"] if comment else "?"
    print(
        f"  {n:,} rows ({n_rare:,} rare = {n_rare / n:.1%}), table {table_size}, "
        f"index {index_size}, build {build} s"
    )

    queries = bench_queries(
        table, np.random.default_rng([SEED, 99, TABLES.index(table)])
    )
    for rare in (False, True):
        print(
            f"  planner's own choice{' (WHERE rare)' if rare else ''}: "
            f"{measure(conn, table, queries[:1], 'planner', rare=rare).plan}"
        )

    exact = measure(conn, table, queries, "exact")
    print(f"  exact plan: {exact.plan}")
    header = (
        f"\n  {'k = 10, 100 queries':<26}{'recall':>8}{'rows':>6}{'median':>8}"
        f"{'p95 ms':>8}{'same FAQ':>9}{'lost':>6}{'-sim':>9}"
    )
    print(header)
    print(row("exact (no index)", exact, exact))
    for ef in EF_SEARCH:
        print(
            row(
                f"hnsw ef_search {ef}",
                measure(conn, table, queries, "hnsw", ef=ef),
                exact,
            )
        )

    exact_rare = measure(conn, table, queries, "exact", rare=True)
    print(f"\n  WHERE rare, ef_search {FILTER_EF}")
    print(row("exact (no index)", exact_rare, exact_rare))
    print(row("hnsw", measure(conn, table, queries, "hnsw", rare=True), exact_rare))
    print(
        row(
            "hnsw + iterative_scan",
            measure(conn, table, queries, "hnsw", rare=True, iterative=True),
            exact_rare,
        )
    )
    print(
        row(
            "planner's own choice",
            measure(conn, table, queries, "planner", rare=True),
            exact_rare,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["clustered", "random"])
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--drop", action="store_true")
    args = parser.parse_args()
    tables = [t for t in TABLES if args.only is None or t.endswith(args.only)]

    with connect() as conn:
        conn.add_notice_handler(lambda d: print(f"  postgres: {d.message_primary}"))
        if args.drop:
            for t in tables:
                conn.execute(S.SQL("DROP TABLE IF EXISTS {}").format(S.Identifier(t)))
            conn.commit()
            print(f"dropped {', '.join(tables)}")
            return
        for t in tables:
            bench(conn, t, args.rebuild)


if __name__ == "__main__":
    main()
