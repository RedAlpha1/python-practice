"""Loader against a real Postgres: a throwaway ai_lab_test database per test.

Skipped (not failed) when Postgres is not running: `docker compose up -d`.
"""

import hashlib

import numpy as np
import psycopg
import pytest
from pgvector.psycopg import register_vector
from psycopg.conninfo import make_conninfo

from ai_lab.config import get_settings
from ai_lab.db import apply_migrations
from ai_lab.faq import Faq
from scripts import load_faq as L

TEST_DB = "ai_lab_test"
DIMS = 3072


def fake_embed(texts: list[str], kind: str) -> list[list[float]]:
    """Deterministic 3072-dim vector per text: no API, same text -> same vector."""
    assert kind == "document"
    out = []
    for t in texts:
        seed = int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "big")
        out.append(np.random.default_rng(seed).standard_normal(DIMS).tolist())
    return out


@pytest.fixture
def conn():
    url = get_settings().database_url.get_secret_value()
    try:
        admin = psycopg.connect(url, autocommit=True, connect_timeout=2)
    except psycopg.OperationalError:
        pytest.skip("Postgres not running (docker compose up -d)")
    with admin:
        admin.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
        admin.execute(f"CREATE DATABASE {TEST_DB}")
    test_url = make_conninfo(url, dbname=TEST_DB)
    apply_migrations(test_url)
    with psycopg.connect(test_url) as c:
        register_vector(c)
        yield c


FAQS = [
    Faq(id="f01", question="How do I apply?", answer="Tap Apply.", category="apply"),
    Faq(
        id="f02", question="When is salary paid?", answer="On the 7th.", category="pay"
    ),
    Faq(id="f03", question="Joining fee?", answer="No fee.", category=None),
]


def count(conn) -> int:
    row = conn.execute("SELECT count(*) FROM faq_chunks").fetchone()
    return row[0]


def test_loading_twice_does_not_duplicate(conn):
    first = L.load(conn, FAQS, embed_fn=fake_embed, model="m1")
    second = L.load(conn, FAQS, embed_fn=fake_embed, model="m1")

    assert count(conn) == 3
    assert first == L.LoadResult(inserted=3, updated=0, unchanged=0)
    assert second == L.LoadResult(inserted=0, updated=0, unchanged=3)


def test_changed_faq_is_updated_in_place(conn):
    L.load(conn, FAQS, embed_fn=fake_embed, model="m1")
    edited = [FAQS[0], FAQS[1].model_copy(update={"answer": "On the 1st."}), FAQS[2]]

    result = L.load(conn, edited, embed_fn=fake_embed, model="m1")

    assert result == L.LoadResult(inserted=0, updated=1, unchanged=2)
    assert count(conn) == 3
    content, vec = conn.execute(
        "SELECT content, embedding FROM faq_chunks WHERE faq_id = 'f02'"
    ).fetchone()
    assert content.endswith("On the 1st.")
    expected = np.asarray(fake_embed([edited[1].text], "document")[0], np.float16)
    assert np.allclose(vec.to_numpy(), expected, atol=1e-2)


def test_category_change_alone_is_an_update(conn):
    L.load(conn, FAQS, embed_fn=fake_embed, model="m1")
    recat = [FAQS[0].model_copy(update={"category": "new"}), *FAQS[1:]]

    assert L.load(conn, recat, embed_fn=fake_embed, model="m1").updated == 1


def test_another_model_gets_its_own_rows(conn):
    """Phase 3 rule: vectors from different models never share a row."""
    L.load(conn, FAQS, embed_fn=fake_embed, model="m1")
    L.load(conn, FAQS, embed_fn=fake_embed, model="m2")

    assert count(conn) == 6
    rows = conn.execute(
        "SELECT model, count(*) FROM faq_chunks GROUP BY model ORDER BY model"
    ).fetchall()
    assert rows == [("m1", 3), ("m2", 3)]


def test_rows_store_text_category_model_and_dims(conn):
    L.load(conn, FAQS, embed_fn=fake_embed, model="m1")

    row = conn.execute(
        "SELECT content, category, model, dims FROM faq_chunks WHERE faq_id = 'f01'"
    ).fetchone()
    assert row == (FAQS[0].text, "apply", "m1", DIMS)


def test_failed_load_writes_nothing(conn):
    """One transaction: a bad vector halfway leaves the table as it was."""

    def short_second(texts, kind):
        vecs = fake_embed(texts, kind)
        vecs[1] = vecs[1][:768]
        return vecs

    with pytest.raises(psycopg.errors.DataException):
        L.load(conn, FAQS, embed_fn=short_second, model="m1")
    conn.rollback()

    assert count(conn) == 0
