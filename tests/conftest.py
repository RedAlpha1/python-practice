import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from ai_lab.config import get_settings

TEST_DB = "ai_lab_test"


@pytest.fixture
def empty_db_url() -> str:
    """A brand-new, empty ai_lab_test database; returns its URL.

    Skipped (not failed) when Postgres is not running: `docker compose up -d`.
    """
    get_settings.cache_clear()
    url = get_settings().database_url.get_secret_value()
    try:
        admin = psycopg.connect(url, autocommit=True, connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("Postgres not running (docker compose up -d)")
    with admin:
        admin.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
        admin.execute(f"CREATE DATABASE {TEST_DB}")
    return make_conninfo(url, dbname=TEST_DB)


@pytest.fixture(autouse=True)
def no_live_rewrite(monkeypatch):
    """answer() rewrites the question with an LLM by default. No test may make
    that call: the rewriter returns [] (= search with the original) unless a
    test passes its own rewrite_fn."""
    monkeypatch.setattr("ai_lab.rag.rewrite_query", lambda text, **kw: [])
