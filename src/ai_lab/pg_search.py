"""Top-k FAQ search inside Postgres, the database version of vectors.search()."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector import HalfVector
from psycopg import sql

from ai_lab.config import get_settings

# Tables search_pg may read. poisoned_faq_chunks is a copy of faq_chunks with
# some FAQs replaced by poisoned versions, for the injection eval (RAG Task 4,
# scripts/load_poisoned.py). An allowlist, not free text: the name goes into SQL.
SEARCH_TABLES = frozenset({"faq_chunks", "poisoned_faq_chunks"})

# Must match faq_chunks.embedding halfvec(3072) in sql/001.
PG_DIMS = 3072

# <=> is pgvector's cosine DISTANCE: 1 - cosine similarity. 0 = same direction,
# 2 = opposite. ORDER BY distance ascending = most similar first; we report
# 1 - distance so scores read the same as vectors.search().
#
# The ORDER BY must be exactly `embedding <=> query` (not the score column):
# that is the shape an HNSW index can serve once we add one.
SELECT_ROWS = """
SELECT faq_id, chunk_index, content, category, 1 - (embedding <=> %(q)s) AS score
FROM faq_chunks
WHERE model = %(model)s
"""
CATEGORY_FILTER = "AND category = %(category)s\n"
ORDER = """ORDER BY embedding <=> %(q)s
LIMIT %(k)s
"""


@dataclass(frozen=True)
class PgHit:
    faq_id: str
    chunk_index: int
    content: str
    category: str | None
    score: float  # cosine similarity, 1 = same direction


def search_pg(
    conn: psycopg.Connection,
    query: Sequence[float] | np.ndarray,
    k: int,
    model: str | None = None,
    category: str | None = None,
    table: str = "faq_chunks",
) -> list[PgHit]:
    """The k rows most like `query`, best first, among rows made by `model`.

    `model` defaults to the current embed model: a query vector can only be
    compared with document vectors from the same model.

    `category` limits the search to that category. Fewer than k rows come back
    if the category has fewer; an unknown category gives []. Exact while there
    is no index: an HNSW index filters AFTER picking candidates, so it can
    return fewer than k even when the category has enough rows.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    q = np.asarray(query, dtype=np.float32)
    if q.shape != (PG_DIMS,):
        raise ValueError(f"query has {q.size} dims, faq_chunks stores {PG_DIMS}")
    model = get_settings().embed_model if model is None else model

    # HalfVector: send the query as halfvec too. halfvec <=> vector has no
    # operator, so both sides must be the same type.
    # Plain string pieces, not user text: the value goes in as a parameter.
    if table not in SEARCH_TABLES:
        raise ValueError(f"table must be one of {sorted(SEARCH_TABLES)}, got {table!r}")
    query_sql = SELECT_ROWS + (CATEGORY_FILTER if category is not None else "") + ORDER
    composed = sql.SQL(query_sql.replace("FROM faq_chunks", "FROM {table}")).format(
        table=sql.Identifier(table)
    )
    params = {"q": HalfVector(q), "model": model, "k": k, "category": category}
    rows = conn.execute(composed, params).fetchall()
    return [PgHit(f, c, text, cat, float(s)) for f, c, text, cat, s in rows]
