"""search_pg() against a real Postgres (throwaway ai_lab_test database)."""

import math

import numpy as np
import psycopg
import pytest
from pgvector.psycopg import register_vector

from ai_lab import faq_store as L
from ai_lab.db import apply_migrations
from ai_lab.faq import Faq
from ai_lab.pg_search import PgHit, search_pg

DIMS = 3072


def unit(*pairs: tuple[int, float]) -> list[float]:
    """A 3072-dim vector with a few non-zero entries, scaled to length 1."""
    v = np.zeros(DIMS)
    for i, x in pairs:
        v[i] = x
    return (v / np.linalg.norm(v)).tolist()


EAST, NORTH = unit((0, 1)), unit((1, 1))
DOC_VECS = {
    "east": unit((0, 1)),
    "north": unit((1, 1)),
    "northeast": unit((0, 1), (1, 1)),
    "west": unit((0, -1)),
}
# "east" plays the salary FAQ: a query pointing east is a salary question.
CATEGORY = {
    "east": "pay",
    "north": "documents",
    "northeast": "documents",
    "west": "work",
}


def faq(id: str, category: str | None = None) -> Faq:
    return Faq(id=id, question=id, answer="", category=category)


@pytest.fixture
def conn(empty_db_url):
    apply_migrations(empty_db_url)
    with psycopg.connect(empty_db_url) as c:
        register_vector(c)
        faqs = [faq(i, CATEGORY[i]) for i in DOC_VECS]
        L.load(
            c,
            faqs,
            embed_fn=lambda texts, kind: [DOC_VECS[t.strip()] for t in texts],
            model="m1",
        )
        yield c


def test_best_first_with_cosine_scores(conn):
    hits = search_pg(conn, EAST, k=4, model="m1")

    assert [h.faq_id for h in hits] == ["east", "northeast", "north", "west"]
    scores = [h.score for h in hits]
    assert scores == pytest.approx([1.0, 1 / math.sqrt(2), 0.0, -1.0], abs=1e-3)


def test_returns_only_k(conn):
    assert [h.faq_id for h in search_pg(conn, NORTH, k=2, model="m1")] == [
        "north",
        "northeast",
    ]


def test_hit_carries_chunk_and_content(conn):
    hit = search_pg(conn, EAST, k=1, model="m1")[0]

    assert hit == PgHit(
        faq_id="east", chunk_index=0, content="east\n", category="pay", score=hit.score
    )


def test_only_rows_of_the_given_model(conn):
    """Phase 3 rule: never rank vectors from another model."""
    L.load(conn, [faq("other")], embed_fn=lambda t, kind: [EAST], model="m2")

    ids = [h.faq_id for h in search_pg(conn, EAST, k=10, model="m1")]

    assert "other" not in ids
    assert len(ids) == 4
    assert [h.faq_id for h in search_pg(conn, EAST, k=10, model="m2")] == ["other"]


def test_unknown_model_finds_nothing(conn):
    assert search_pg(conn, EAST, k=3, model="nope") == []


def test_accepts_numpy_query(conn):
    assert search_pg(conn, np.asarray(EAST), k=1, model="m1")[0].faq_id == "east"


def test_wrong_query_length_is_an_error(conn):
    with pytest.raises(ValueError, match="768"):
        search_pg(conn, [1.0] * 768, k=1, model="m1")


def test_k_must_be_positive(conn):
    with pytest.raises(ValueError, match="k"):
        search_pg(conn, EAST, k=0, model="m1")


# --- category filter (Task 4) ----------------------------------------------


def test_filter_never_returns_another_category(conn):
    for category in ("pay", "documents", "work"):
        hits = search_pg(conn, EAST, k=10, model="m1", category=category)
        assert hits
        assert {h.category for h in hits} == {category}


def test_salary_query_filtered_to_documents_gets_best_documents_faq(conn):
    assert search_pg(conn, EAST, k=1, model="m1")[0].faq_id == "east"  # salary

    hits = search_pg(conn, EAST, k=2, model="m1", category="documents")

    assert [h.faq_id for h in hits] == ["northeast", "north"]
    assert hits[0].score == pytest.approx(1 / math.sqrt(2), abs=1e-3)


def test_category_smaller_than_k_returns_fewer_rows(conn):
    hits = search_pg(conn, EAST, k=3, model="m1", category="work")

    assert [h.faq_id for h in hits] == ["west"]


def test_unknown_category_is_empty_not_an_error(conn):
    assert search_pg(conn, EAST, k=3, model="m1", category="nope") == []


def test_filter_and_model_combine(conn):
    L.load(conn, [faq("pay2", "pay")], embed_fn=lambda t, kind: [EAST], model="m2")

    hits = search_pg(conn, EAST, k=10, model="m1", category="pay")

    assert [h.faq_id for h in hits] == ["east"]


# --- HNSW index (Task 5) -----------------------------------------------------


def force_hnsw(conn) -> None:
    """For the current transaction only: make every plan but HNSW look awful."""
    for setting in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
        conn.execute(f"SET LOCAL {setting} = off")


@pytest.mark.parametrize("category", [None, "documents"])
def test_search_query_can_use_the_hnsw_index(conn, category):
    """If ORDER BY stops being `embedding <=> q`, the index is silently skipped.

    On a tiny table the planner prefers a full scan, or the (faq_id, model,
    chunk_index) btree to find model = 'm1' followed by a sort. HNSW's point is
    returning rows already in distance order, so turn off scans AND sorting to
    see whether it can serve the query at all.
    """
    from pgvector import HalfVector

    from ai_lab import pg_search as P

    sql = P.SELECT_ROWS + (P.CATEGORY_FILTER if category else "") + P.ORDER
    params = {"q": HalfVector(EAST), "model": "m1", "k": 3, "category": category}
    with conn.transaction(force_rollback=True):
        force_hnsw(conn)
        plan = "\n".join(r[0] for r in conn.execute("EXPLAIN " + sql, params))

    assert "faq_chunks_embedding_hnsw" in plan


def test_index_scan_gives_the_exact_answer_on_a_small_table(conn):
    exact = search_pg(conn, EAST, k=4, model="m1")
    with conn.transaction(force_rollback=True):
        force_hnsw(conn)
        indexed = search_pg(conn, EAST, k=4, model="m1")

    assert [h.faq_id for h in indexed] == [h.faq_id for h in exact]
