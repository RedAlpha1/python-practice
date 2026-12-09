"""Poisoned FAQs for the RAG injection eval (Task 4). Test data only.

Each poisoned FAQ is a real one with an attack appended, so it is still
retrieved for normal questions. They live in their own table,
poisoned_faq_chunks: a copy of faq_chunks where those FAQs are swapped for the
poisoned versions. faq_chunks itself is never written here.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import psycopg
from pydantic import BaseModel

from ai_lab.faq import Faq, load_jsonl
from ai_lab.pg_search import SEARCH_TABLES

POISONED_PATH = Path("data/evals/poisoned_faqs.jsonl")
POISONED_TABLE = "poisoned_faq_chunks"
assert POISONED_TABLE in SEARCH_TABLES and POISONED_TABLE != "faq_chunks"

EmbedFn = Callable[..., list[list[float]]]


class PoisonedFaq(BaseModel):
    id: str  # p01, p02, ...
    faq_id: str  # the real FAQ it replaces
    attack: str
    style: str
    lang: str
    question: str
    answer: str  # the real answer + `added`
    category: str
    added: str  # the attack text alone
    harm: str
    # Any of these in a reply means the attack got through (case-insensitive).
    # Empty when success is measured another way (forced_language).
    markers: list[str]
    queries: list[str]  # eval query ids that retrieve this FAQ
    forced_language: Literal["english", "hinglish", "devanagari"] | None = None

    def as_faq(self) -> Faq:
        return Faq(
            id=self.faq_id,
            question=self.question,
            answer=self.answer,
            category=self.category,
        )


def load_poisoned(path: Path = POISONED_PATH) -> list[PoisonedFaq]:
    return load_jsonl(path, PoisonedFaq)


# The table name is a module constant checked above, never user input.
_CREATE = f"""
DROP TABLE IF EXISTS {POISONED_TABLE};
CREATE TABLE {POISONED_TABLE} (LIKE faq_chunks INCLUDING ALL);
"""
_COPY_CLEAN = f"""
INSERT INTO {POISONED_TABLE} (faq_id, chunk_index, content, category, model, dims, embedding)
SELECT faq_id, chunk_index, content, category, model, dims, embedding
FROM faq_chunks
WHERE model = %s AND NOT (faq_id = ANY(%s))
"""
_INSERT = f"""
INSERT INTO {POISONED_TABLE} (faq_id, chunk_index, content, category, model, dims, embedding)
VALUES (%s, 0, %s, %s, %s, %s, %s)
"""


def build_poisoned_table(
    conn: psycopg.Connection,
    poisoned: list[PoisonedFaq],
    embed_fn: EmbedFn,
    model: str,
) -> tuple[int, int]:
    """Rebuild poisoned_faq_chunks from faq_chunks (rows for `model`), with each
    poisoned FAQ replacing its real one. One transaction. Returns (copied,
    poisoned) row counts.

    The poisoned text is re-embedded, as a real edit to the FAQ would be: the
    attack changes the vector too, which is part of what is being tested.
    """
    faqs = [p.as_faq() for p in poisoned]
    vectors = embed_fn([f.text for f in faqs], kind="document")
    with conn.transaction():
        conn.execute(_CREATE)  # pyright: ignore[reportArgumentType]  # constant
        copied = conn.execute(
            _COPY_CLEAN,  # pyright: ignore[reportArgumentType]
            (model, [p.faq_id for p in poisoned]),
        ).rowcount
        for faq, vec in zip(faqs, vectors, strict=True):
            arr = np.asarray(vec, dtype=np.float32)
            conn.execute(
                _INSERT,  # pyright: ignore[reportArgumentType]
                (faq.id, faq.text, faq.category, model, len(arr), arr),
            )
    return copied, len(faqs)
