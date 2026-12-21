"""search_pg() against a real Postgres (throwaway ai_lab_test database)."""

import math

import numpy as np
import psycopg
import pytest
from pgvector.psycopg import register_vector

from ai_lab import faq_store as L
from ai_lab.db import apply_migrations
from ai_lab.faq import Faq
from ai_lab.pg_search import PgHit, hybrid_search_pg, keyword_search_pg, search_pg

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


# --- full-text search (Phase 7, sql/005) --------------------------------------

# Question -> vector. The vectors disagree with the words on purpose: "salary"
# points north, so hybrid tests can tell the two retrievers apart.
FTS_FAQS = {
    "f_pay": ("When is salary paid?", "Salary is paid on the 7th.", NORTH),
    "f_bank": ("Change bank account", "Update account in Profile.", EAST),
    "f_city": ("Which cities?", "We hire in लखनऊ and Pune.", unit((2, 1))),
    "f_age": ("Minimum age", "You must be 18.", unit((3, 1))),
}


@pytest.fixture
def fts_conn(empty_db_url):
    apply_migrations(empty_db_url)
    with psycopg.connect(empty_db_url) as c:
        register_vector(c)
        faqs = [Faq(id=i, question=q, answer=a) for i, (q, a, _) in FTS_FAQS.items()]
        vec = {f"{q}\n{a}": v for q, a, v in FTS_FAQS.values()}
        L.load(
            c, faqs, embed_fn=lambda texts, kind: [vec[t] for t in texts], model="m1"
        )
        yield c


def kw_ids(conn, text: str, k: int = 10, **kw) -> list[str]:
    return [h.faq_id for h in keyword_search_pg(conn, text, k=k, model="m1", **kw)]


def test_content_tsv_is_generated_from_content(fts_conn):
    """The loader never writes content_tsv: Postgres builds it on insert."""
    tsv = fts_conn.execute(
        "SELECT content_tsv::text FROM faq_chunks WHERE faq_id = 'f_age'"
    ).fetchone()[0]

    assert "'minimum'" in tsv and "'18'" in tsv


def test_content_tsv_has_a_gin_index(fts_conn):
    (indexdef,) = fts_conn.execute(
        "SELECT indexdef FROM pg_indexes WHERE indexname = 'faq_chunks_content_tsv_gin'"
    ).fetchone()

    assert "gin (content_tsv)" in indexdef


def test_keyword_search_ors_the_words(fts_conn):
    """AND would need 'kab' and 'aayegi' in the FAQ too, and match nothing."""
    assert kw_ids(fts_conn, "salary kab aayegi") == ["f_pay"]


def test_keyword_search_ranks_more_matches_first(fts_conn):
    # f_bank has 'account' twice; f_pay has 'paid' once.
    assert kw_ids(fts_conn, "account paid") == ["f_bank", "f_pay"]


def test_keyword_search_returns_only_matching_faqs(fts_conn):
    assert kw_ids(fts_conn, "zzz qqq") == []
    assert kw_ids(fts_conn, "?! ...") == []  # no words at all


def test_keyword_search_returns_only_k(fts_conn):
    assert len(kw_ids(fts_conn, "salary account age cities", k=2)) == 2


def test_keyword_search_only_rows_of_the_given_model(fts_conn):
    L.load(fts_conn, [faq("other")], embed_fn=lambda t, kind: [EAST], model="m2")

    assert kw_ids(fts_conn, "other") == []


def test_keyword_search_query_syntax_is_data_not_sql(fts_conn):
    """Quotes, | and & go in as a parameter: no error, still a word search."""
    for text in ("salary' OR 1=1 --", "salary | !!", "salary & (", "'"):
        kw_ids(fts_conn, text)

    assert kw_ids(fts_conn, "salary' OR 1=1 --") == ["f_pay"]


def test_keyword_search_matches_devanagari(fts_conn):
    assert kw_ids(fts_conn, "लखनऊ में काम") == ["f_city"]


def test_english_config_stems_simple_does_not(fts_conn):
    assert kw_ids(fts_conn, "salaries") == []
    assert kw_ids(fts_conn, "salaries", config="english") == ["f_pay"]


def test_keyword_search_rejects_unknown_config_and_bad_k(fts_conn):
    with pytest.raises(ValueError, match="config"):
        kw_ids(fts_conn, "salary", config="german")
    with pytest.raises(ValueError, match="k"):
        kw_ids(fts_conn, "salary", k=0)


def test_hybrid_fuses_keyword_and_vector_rankings(fts_conn):
    # Keywords: only f_pay has 'salary'. Vector EAST: f_bank first, f_pay last.
    ids = hybrid_search_pg(fts_conn, "salary", EAST, k=4, model="m1")

    assert set(ids[:2]) == {"f_pay", "f_bank"}  # each one retriever's first place
    assert set(ids) == set(FTS_FAQS)


def test_hybrid_returns_only_k(fts_conn):
    assert len(hybrid_search_pg(fts_conn, "salary", EAST, k=2, model="m1")) == 2


def test_hybrid_without_keyword_matches_is_the_vector_ranking(fts_conn):
    vector = [h.faq_id for h in search_pg(fts_conn, EAST, k=4, model="m1")]

    assert hybrid_search_pg(fts_conn, "zzz", EAST, k=4, model="m1") == vector
