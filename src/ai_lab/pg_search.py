"""FAQ search inside Postgres: vector (search_pg), keyword (keyword_search_pg),
and both fused (hybrid_search_pg).

In production: search_pg only (rag.answer()).
keyword_search_pg and hybrid_search_pg: EVALUATED, NOT USED. On the Phase 7
hard set, hybrid tied plain embeddings (recall@1 0.76 vs 0.79): Hinglish shares
few words with the English FAQ. See docs/phase7-retrieval.md.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import LiteralString

import numpy as np
import psycopg
from pgvector import HalfVector
from psycopg import sql

from ai_lab.config import get_settings
from ai_lab.fusion import RRF_TOP_N, rrf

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


# tsvector expression per text-search config: the stored, indexed column for
# 'simple' (sql/005), computed per row for 'english' (no index: fine for a
# 30-FAQ comparison, a full scan at scale). An allowlist, not free text: the
# expression goes into SQL. The query side gets the same config, or stemmed
# document words and unstemmed query words never line up.
FTS_CONFIGS: dict[str, LiteralString] = {
    "simple": "content_tsv",
    "english": "to_tsvector('english', content)",
}

# plainto_tsquery joins words with AND: "salary kab aayegi" would need all three
# words in the FAQ. Swap & for | to OR them. plainto_tsquery does the escaping
# first, so quotes, | or & typed by the user stay plain text.
#
# One row per FAQ: its best chunk's ts_rank. ts_rank counts how often and how
# close query words appear; it has no IDF, so a common word like "the" (kept by
# 'simple') counts as much as "salary". faq_id breaks ties: stable order.
KEYWORD_SQL = """
WITH q AS (
    SELECT replace(plainto_tsquery(%(config)s::regconfig, %(text)s)::text,
                   '&', '|')::tsquery AS q
)
SELECT faq_id, max(ts_rank({tsv}, q.q)) AS score
FROM faq_chunks, q
WHERE model = %(model)s AND {tsv} @@ q.q
GROUP BY faq_id
ORDER BY score DESC, faq_id
LIMIT %(k)s
"""


@dataclass(frozen=True)
class KeywordHit:
    faq_id: str
    score: float  # ts_rank: comparable within one query only


def keyword_search_pg(
    conn: psycopg.Connection,
    text: str,
    k: int,
    model: str | None = None,
    config: str = "simple",
) -> list[KeywordHit]:
    """FAQs sharing at least one word with `text`, best ts_rank first, at most k.

    Only matching FAQs come back: no shared word, no row. That is what rrf()
    needs, since an unranked FAQ must contribute nothing. `model` only picks
    which copy of each row to read; the words are the same for every model.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if config not in FTS_CONFIGS:
        raise ValueError(f"config must be one of {sorted(FTS_CONFIGS)}, got {config!r}")
    model = get_settings().embed_model if model is None else model
    query = sql.SQL(KEYWORD_SQL).format(tsv=sql.SQL(FTS_CONFIGS[config]))
    params = {"text": text, "config": config, "model": model, "k": k}
    return [KeywordHit(f, float(s)) for f, s in conn.execute(query, params)]


def hybrid_search_pg(
    conn: psycopg.Connection,
    text: str,
    query: Sequence[float] | np.ndarray,
    k: int,
    model: str | None = None,
    config: str = "simple",
) -> list[str]:
    """FAQ ids from keyword and vector search fused with rrf(), best first, at most k.

    Each retriever hands over its top RRF_TOP_N. Keywords go first, so on an RRF
    tie the keyword side's order wins (same as the in-Python eval). Ids only:
    RRF scores mean nothing outside one fusion, so there is no score to return.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    words = [h.faq_id for h in keyword_search_pg(conn, text, RRF_TOP_N, model, config)]
    # dict.fromkeys: one entry per FAQ, best chunk first. rrf() rejects repeats.
    vector = list(
        dict.fromkeys(h.faq_id for h in search_pg(conn, query, RRF_TOP_N, model))
    )
    return rrf([words, vector])[:k]
