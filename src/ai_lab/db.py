"""Postgres connection with the pgvector types registered, and migrations."""

from pathlib import Path
from typing import LiteralString, cast

import psycopg
from pgvector.psycopg import register_vector

from ai_lab.config import get_settings


def connect() -> psycopg.Connection:
    """Open a connection to DATABASE_URL, ready to send and receive vectors.

    register_vector teaches psycopg the vector/halfvec types, so a NumPy array
    can be passed as a query parameter and comes back as one. It needs the
    extension to exist, so run sql/001_init.sql first.
    """
    conn = psycopg.connect(get_settings().database_url.get_secret_value())
    register_vector(conn)
    return conn


MIGRATIONS_DIR = Path("sql")


def apply_migrations(conninfo: str, directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Run every sql/NNN_*.sql file in name order. Returns the file names run.

    There is no table recording what already ran, so every file must be safe to
    run again (IF NOT EXISTS everywhere). Autocommit, because the files manage
    their own transactions (001 has BEGIN/COMMIT).
    """
    files = sorted(directory.glob("[0-9][0-9][0-9]_*.sql"))
    with psycopg.connect(conninfo, autocommit=True) as conn:
        for path in files:
            # psycopg's types only accept SQL written in source code (a guard
            # against injection). These files are ours, in the repo: trusted.
            # No parameters: psycopg then allows several statements in one call.
            sql = cast(LiteralString, path.read_text(encoding="utf-8"))
            conn.execute(sql)
    return [p.name for p in files]
