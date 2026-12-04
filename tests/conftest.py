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
