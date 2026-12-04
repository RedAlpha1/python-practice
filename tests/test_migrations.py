"""apply_migrations() against a real, empty Postgres database."""

from pathlib import Path

import psycopg
import pytest

from ai_lab.db import MIGRATIONS_DIR, apply_migrations


def applied(url: str) -> list[str]:
    with psycopg.connect(url) as c:
        return [
            r[0] for r in c.execute("SELECT name FROM schema_migrations ORDER BY name")
        ]


def test_first_run_applies_every_file_in_order(empty_db_url):
    ran = apply_migrations(empty_db_url)

    expected = sorted(p.name for p in MIGRATIONS_DIR.glob("[0-9][0-9][0-9]_*.sql"))
    assert ran == expected
    assert applied(empty_db_url) == expected


def test_second_run_applies_nothing(empty_db_url):
    """003 drops an index: it would fail if it ran twice."""
    apply_migrations(empty_db_url)

    assert apply_migrations(empty_db_url) == []


def test_only_new_files_run(empty_db_url, tmp_path: Path):
    (tmp_path / "001_a.sql").write_text("CREATE TABLE a (x int);")
    apply_migrations(empty_db_url, tmp_path)
    (tmp_path / "002_b.sql").write_text("CREATE TABLE b (x int);")

    assert apply_migrations(empty_db_url, tmp_path) == ["002_b.sql"]


def test_failed_file_is_rolled_back_and_not_recorded(empty_db_url, tmp_path: Path):
    (tmp_path / "001_ok.sql").write_text("CREATE TABLE ok (x int);")
    (tmp_path / "002_bad.sql").write_text("CREATE TABLE half (x int); SELECT nope;")

    with pytest.raises(psycopg.errors.UndefinedColumn):
        apply_migrations(empty_db_url, tmp_path)

    assert applied(empty_db_url) == ["001_ok.sql"]
    with psycopg.connect(empty_db_url) as c:
        half = c.execute("SELECT to_regclass('half')").fetchone()
    assert half == (None,)  # the CREATE TABLE before the error was undone too


def test_chunk_index_is_part_of_the_unique_key(empty_db_url):
    apply_migrations(empty_db_url)
    with psycopg.connect(empty_db_url) as c:
        cols = c.execute(
            """SELECT a.attname FROM pg_index i
               JOIN pg_attribute a ON a.attrelid = i.indrelid
                                  AND a.attnum = ANY(i.indkey)
               WHERE i.indrelid = 'faq_chunks'::regclass
                 AND i.indisunique AND NOT i.indisprimary"""
        ).fetchall()
    assert sorted(r[0] for r in cols) == ["chunk_index", "faq_id", "model"]
