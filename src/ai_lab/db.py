"""Postgres connection with the pgvector types registered, and migrations."""

from pathlib import Path
from typing import LiteralString, cast

import psycopg
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

from ai_lab.config import get_settings


def connect(*, connect_timeout: int | None = None) -> psycopg.Connection:
    """Open a connection to DATABASE_URL, ready to send and receive vectors.

    register_vector teaches psycopg the vector/halfvec types, so a NumPy array
    can be passed as a query parameter and comes back as one. It needs the
    extension to exist, so run sql/001_init.sql first.

    connect_timeout (seconds): without it, a host that drops packets makes the
    call hang. None keeps libpq's default (wait forever).
    """
    conn = psycopg.connect(
        get_settings().database_url.get_secret_value(),
        connect_timeout=connect_timeout,
    )
    register_vector(conn)
    return conn


# Pool sizing for the API (Document/api.md, "Connection pool", has the reasoning).
# A connection is held only for the vector search (~ms), never across the
# Gemini call, so a few connections serve many concurrent requests.
POOL_MIN_SIZE = 2  # kept open even when idle: the first requests skip the handshake
POOL_MAX_SIZE = 10  # x workers must stay under Postgres max_connections (100)
POOL_TIMEOUT_S = 5.0  # wait this long for a free connection, then PoolTimeout -> 503
# Each new connection's own handshake; without it a host that drops packets
# blocks a pool worker forever.
POOL_CONNECT_TIMEOUT_S = 5


def make_pool(
    *,
    min_size: int = POOL_MIN_SIZE,
    max_size: int = POOL_MAX_SIZE,
    timeout: float = POOL_TIMEOUT_S,
) -> ConnectionPool:
    """A connection pool to DATABASE_URL, every connection ready for vectors.

    Created closed: the caller opens it (pool.open()) and closes it, once per
    process. Opening doesn't wait for Postgres, so the API can start while the
    DB is down and report it on /health instead of crashing at startup.

    configure: register_vector on each new connection, as connect() does.
    check: a quick ping when a connection is handed out, so one killed by a
    Postgres restart is replaced instead of failing the request.
    """
    return ConnectionPool(
        get_settings().database_url.get_secret_value(),
        min_size=min_size,
        max_size=max_size,
        timeout=timeout,
        kwargs={"connect_timeout": POOL_CONNECT_TIMEOUT_S},
        configure=register_vector,
        check=ConnectionPool.check_connection,
        open=False,
        name="ai_lab",
    )


MIGRATIONS_DIR = Path("sql")

# Any fixed number: all migrators take the same lock, so two runs at once queue
# up instead of applying the same file twice.
_MIGRATION_LOCK = 4_1_0_0_1


def apply_migrations(conninfo: str, directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Run the sql/NNN_*.sql files not yet applied, in name order. Returns their names.

    schema_migrations remembers what ran (like Room's schema version), so a file
    runs exactly once and does not have to be safe to repeat. Each file runs in
    its own transaction together with its schema_migrations row: it either fully
    applies and is recorded, or leaves no trace. So files must not contain
    BEGIN/COMMIT themselves.
    """
    files = sorted(directory.glob("[0-9][0-9][0-9]_*.sql"))
    ran: list[str] = []
    with psycopg.connect(conninfo, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (_MIGRATION_LOCK,))
        conn.execute(
            """CREATE TABLE IF NOT EXISTS schema_migrations (
                   name       text PRIMARY KEY,
                   applied_at timestamptz NOT NULL DEFAULT now()
               )"""
        )
        done = {r[0] for r in conn.execute("SELECT name FROM schema_migrations")}
        for path in files:
            if path.name in done:
                continue
            # psycopg's types only accept SQL written in source code (a guard
            # against injection). These files are ours, in the repo: trusted.
            # No parameters: psycopg then allows several statements in one call.
            sql = cast(LiteralString, path.read_text(encoding="utf-8"))
            with conn.transaction():
                conn.execute(sql)
                conn.execute(
                    "INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,)
                )
            ran.append(path.name)
    return ran
