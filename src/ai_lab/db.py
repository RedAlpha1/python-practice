"""Postgres connection with the pgvector types registered."""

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
