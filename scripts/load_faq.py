"""Embed data/faq.jsonl and upsert it into faq_chunks. Safe to run any number of times.

    docker compose up -d
    uv run python scripts/migrate.py      # once, or after adding a sql/ file
    uv run python scripts/load_faq.py

Vectors come from embed(), which caches on disk: a rerun makes no API calls.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import psycopg

from ai_lab.config import get_settings
from ai_lab.db import connect
from ai_lab.faq import Faq, load_faqs
from ai_lab.llm import embed

EmbedFn = Callable[..., list[list[float]]]

# (faq_id, model, chunk_index) is unique (sql/003). On a clash, overwrite the
# row, but only if something actually changed: the WHERE makes a rerun a no-op,
# so it returns no row and we can count it as "unchanged".
#
# xmax = 0 is a Postgres trick: a freshly inserted row has no deleting
# transaction, an updated one does. It tells insert and update apart.
UPSERT = """
INSERT INTO faq_chunks
    (faq_id, chunk_index, content, category, model, dims, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (faq_id, model, chunk_index) DO UPDATE SET
    content   = EXCLUDED.content,
    category  = EXCLUDED.category,
    dims      = EXCLUDED.dims,
    embedding = EXCLUDED.embedding
WHERE (faq_chunks.content, faq_chunks.category, faq_chunks.embedding)
      IS DISTINCT FROM (EXCLUDED.content, EXCLUDED.category, EXCLUDED.embedding)
RETURNING (xmax = 0) AS inserted
"""


@dataclass(frozen=True)
class LoadResult:
    inserted: int
    updated: int
    unchanged: int


def load(
    conn: psycopg.Connection,
    faqs: list[Faq],
    embed_fn: EmbedFn = embed,
    model: str | None = None,
) -> LoadResult:
    """Upsert every FAQ in ONE transaction: all rows land, or none do.

    An FAQ is short, so it is stored whole as chunk 0.
    """
    model = get_settings().embed_model if model is None else model
    vectors = embed_fn([f.text for f in faqs], kind="document")

    inserted = updated = 0
    with conn.transaction():
        for faq, vec in zip(faqs, vectors, strict=True):
            arr = np.asarray(vec, dtype=np.float32)
            row = conn.execute(
                UPSERT,
                (faq.id, 0, faq.text, faq.category, model, len(arr), arr),
            ).fetchone()
            if row is None:
                continue  # identical row already there
            if row[0]:
                inserted += 1
            else:
                updated += 1
    return LoadResult(inserted, updated, len(faqs) - inserted - updated)


def main() -> None:
    faqs = load_faqs()
    with connect() as conn:
        result = load(conn, faqs)
        total = conn.execute(
            "SELECT count(*) FROM faq_chunks WHERE model = %s",
            (get_settings().embed_model,),
        ).fetchone()
    print(
        f"{len(faqs)} FAQs: {result.inserted} inserted, {result.updated} updated, "
        f"{result.unchanged} unchanged. Rows for this model: {total[0] if total else '?'}"
    )


if __name__ == "__main__":
    main()
