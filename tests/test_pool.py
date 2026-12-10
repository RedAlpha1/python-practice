"""The connection pool against a real Postgres (throwaway ai_lab_test database):
make_pool, pooled_search, and the API's lifespan. Skipped without Postgres."""

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pgvector import Vector

from ai_lab import faq_store as L
from ai_lab.api import app
from ai_lab.config import get_settings
from ai_lab.db import apply_migrations, make_pool
from ai_lab.faq import Faq
from ai_lab.rag import RagUnavailable, answer, pooled_search

DIMS = 3072


def unit(i: int) -> list[float]:
    v = np.zeros(DIMS)
    v[i] = 1.0
    return v.tolist()


@pytest.fixture
def db_url(empty_db_url, monkeypatch):
    """DATABASE_URL pointed at a migrated test DB holding one FAQ, f05."""
    apply_migrations(empty_db_url)
    monkeypatch.setenv("DATABASE_URL", empty_db_url)
    get_settings.cache_clear()
    with make_pool(min_size=1, max_size=1) as pool, pool.connection() as conn:
        faq = Faq(
            id="f05",
            question="When is the salary paid?",
            answer="On the 7th.",
            category="pay",
        )
        # search_pg only compares rows made by the current embed model.
        model = get_settings().embed_model
        L.load(conn, [faq], embed_fn=lambda texts, kind: [unit(0)], model=model)
    yield empty_db_url
    get_settings.cache_clear()


def test_pooled_connections_have_vector_types_registered(db_url):
    with make_pool(min_size=1, max_size=1) as pool, pool.connection() as conn:
        row = conn.execute("SELECT '[1,2,3]'::vector").fetchone()

    # Unregistered, psycopg hands back the text "[1,2,3]".
    assert row is not None
    assert isinstance(row[0], Vector)


def test_pooled_search_finds_rows_and_gives_the_connection_back(db_url):
    with make_pool(min_size=1, max_size=1, timeout=1) as pool:
        search = pooled_search(pool)

        # max_size=1: the second call only works if the first returned it.
        first = search(unit(0), 3, None)
        second = search(unit(0), 3, "pay")

        assert [h.faq_id for h in first] == ["f05"]
        assert [h.faq_id for h in second] == ["f05"]
        assert pool.get_stats()["pool_available"] == 1


def test_exhausted_pool_is_rag_unavailable_search(db_url):
    # The outer pool.connection(): someone else holds the only connection.
    with make_pool(min_size=1, max_size=1, timeout=0.2) as pool, pool.connection():
        start = time.perf_counter()
        with pytest.raises(RagUnavailable) as info:
            answer(
                "salary kab aati hai?",
                embed_fn=lambda texts, kind: [unit(0)],
                search_fn=pooled_search(pool),
                ask_fn=lambda *a, **kw: pytest.fail("LLM must not be called"),
            )

    assert info.value.stage == "search"
    assert time.perf_counter() - start < 2  # waited the pool timeout, not forever


def test_lifespan_opens_one_pool_and_closes_it(db_url):
    with TestClient(app) as client:
        pool = app.state.pool
        assert client.get("/health").status_code == 200
        assert client.get("/health").status_code == 200
        assert app.state.pool is pool  # one per process, not per request
        assert not pool.closed

    assert pool.closed


def test_health_is_503_when_db_down_and_service_still_starts(monkeypatch):
    # Nothing listens on this port. The app must start anyway (open() doesn't
    # wait for Postgres) and /health must say so within its own timeout.
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@127.0.0.1:5999/d")
    get_settings.cache_clear()
    try:
        with TestClient(app) as client:
            start = time.perf_counter()
            r = client.get("/health")
            elapsed = time.perf_counter() - start
    finally:
        get_settings.cache_clear()

    assert r.status_code == 503
    assert elapsed < 5
