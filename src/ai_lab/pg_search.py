"""Top-k FAQ search inside Postgres, the database version of vectors.search()."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector import HalfVector

from ai_lab.config import get_settings

# Must match faq_chunks.embedding halfvec(3072) in sql/001.
PG_DIMS = 3072

# <=> is pgvector's cosine DISTANCE: 1 - cosine similarity. 0 = same direction,
# 2 = opposite. ORDER BY distance ascending = most similar first; we report
# 1 - distance so scores read the same as vectors.search().
#
# The ORDER BY must be exactly `embedding <=> query` (not the score column):
# that is the shape an HNSW index can serve once we add one.
SEARCH = """
SELECT faq_id, chunk_index, content, 1 - (embedding <=> %(q)s) AS score
FROM faq_chunks
WHERE model = %(model)s
ORDER BY embedding <=> %(q)s
LIMIT %(k)s
"""


@dataclass(frozen=True)
class PgHit:
    faq_id: str
    chunk_index: int
    content: str
    score: float  # cosine similarity, 1 = same direction


def search_pg(
    conn: psycopg.Connection,
    query: Sequence[float] | np.ndarray,
    k: int,
    model: str | None = None,
) -> list[PgHit]:
    """The k rows most like `query`, best first, among rows made by `model`.

    `model` defaults to the current embed model: a query vector can only be
    compared with document vectors from the same model.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    q = np.asarray(query, dtype=np.float32)
    if q.shape != (PG_DIMS,):
        raise ValueError(f"query has {q.size} dims, faq_chunks stores {PG_DIMS}")
    model = get_settings().embed_model if model is None else model

    # HalfVector: send the query as halfvec too. halfvec <=> vector has no
    # operator, so both sides must be the same type.
    rows = conn.execute(SEARCH, {"q": HalfVector(q), "model": model, "k": k}).fetchall()
    return [PgHit(f, c, text, float(s)) for f, c, text, s in rows]
