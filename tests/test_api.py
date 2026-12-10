"""HTTP layer only: answer() and the DB check are swapped out, so no Gemini,
no Postgres. rag.py's own tests cover what answer() does."""

import logging
from typing import get_args

import psycopg
import pytest
from fastapi.testclient import TestClient

from ai_lab.api import (
    MAX_QUESTION_CHARS,
    RETRY_AFTER_S,
    Category,
    app,
    get_answer,
    get_db_check,
)
from ai_lab.faq import CATEGORIES
from ai_lab.llm import LLMError
from ai_lab.rag import FALLBACK, RagAnswer, RagResult, RagUnavailable, Source

SALARY = Source(
    faq_id="f05",
    question="When is the salary paid?",
    answer="Salary is paid on the 7th of every month.",
    score=0.71,
)
BANK = Source(
    faq_id="f24",
    question="How do I change my bank account?",
    answer="Go to Profile, then Bank Details.",
    score=0.64,
)
ANSWERED = RagResult(
    answer=RagAnswer(
        answerable=True, answer="Salary 7 tareekh ko aati hai.", citations=("f05",)
    ),
    outcome="answered",
    sources=(SALARY, BANK),
    timings_ms={
        "embed": 0.4,
        "search": 7.9,
        "llm": 950.3,
        "guard": 0.3,
        "total": 960.1,
    },
)


@pytest.fixture
def calls() -> list[tuple[str, str | None]]:
    return []


@pytest.fixture
def client(calls):
    """answer() replaced by a fake that records its arguments; returns ANSWERED."""

    def fake_answer(question: str, category: str | None = None) -> RagResult:
        calls.append((question, category))
        return ANSWERED

    app.dependency_overrides[get_answer] = lambda: fake_answer
    app.dependency_overrides[get_db_check] = lambda: lambda: None
    yield TestClient(app)
    app.dependency_overrides.clear()


def _answer_with(result_or_error):
    def fake(question: str, category: str | None = None) -> RagResult:
        if isinstance(result_or_error, Exception):
            raise result_or_error
        return result_or_error

    app.dependency_overrides[get_answer] = lambda: fake


# --- /ask: success ------------------------------------------------------------------


def test_ask_answered_returns_answer_and_citations_with_question_text(client, calls):
    r = client.post(
        "/ask", json={"question": "salary kab aati hai?", "category": "pay"}
    )

    assert r.status_code == 200
    body = r.json()
    assert body["answerable"] is True
    assert body["answer"] == "Salary 7 tareekh ko aati hai."
    # Only the cited source, not everything retrieved, with its FAQ question.
    assert body["citations"] == [
        {"faq_id": "f05", "question": "When is the salary paid?"}
    ]
    assert body["outcome"] == "answered"
    assert body["request_id"]
    assert r.headers["X-Request-ID"] == body["request_id"]
    assert calls == [("salary kab aati hai?", "pay")]


def test_ask_category_is_optional(client, calls):
    r = client.post("/ask", json={"question": "salary kab aati hai?"})

    assert r.status_code == 200
    assert calls == [("salary kab aati hai?", None)]


def test_ask_strips_whitespace_before_answering(client, calls):
    client.post("/ask", json={"question": "  salary kab aati hai?\n"})

    assert calls == [("salary kab aati hai?", None)]


def test_request_ids_are_unique(client):
    a = client.post("/ask", json={"question": "q1"}).json()["request_id"]
    b = client.post("/ask", json={"question": "q2"}).json()["request_id"]

    assert a != b


@pytest.mark.parametrize(
    "outcome",
    [
        "refused",
        "refused:low_score",
        "fallback:no_sources",
        "fallback:bad_output",
        "fallback:citations",
        "fallback:unsafe_output",
    ],
)
def test_every_content_outcome_is_200(client, outcome):
    _answer_with(RagResult(FALLBACK, outcome, (SALARY,)))

    r = client.post("/ask", json={"question": "kuch bhi"})

    assert r.status_code == 200
    body = r.json()
    assert body["outcome"] == outcome
    assert body["answerable"] is False
    assert body["answer"] == FALLBACK.answer
    assert body["citations"] == []


# --- /ask: 503 ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        RagUnavailable("llm", LLMError("quota", status=429)),
        RagUnavailable("search", psycopg.OperationalError("connection refused")),
    ],
)
def test_rag_unavailable_is_503_with_retry_after(client, error):
    _answer_with(error)

    r = client.post("/ask", json={"question": "salary kab aati hai?"})

    assert r.status_code == 503
    assert r.headers["Retry-After"] == str(RETRY_AFTER_S)
    body = r.json()
    assert body["request_id"] == r.headers["X-Request-ID"]
    # The cause stays in the server log: no hostnames or API errors to the client.
    assert "connection refused" not in r.text
    assert "quota" not in r.text


def test_retry_after_uses_provider_hint_when_given(client):
    cause = LLMError("quota", status=429, retry_after=7.2)
    error = RagUnavailable("llm", cause)
    error.__cause__ = cause  # what answer()'s `raise ... from e` sets
    _answer_with(error)

    r = client.post("/ask", json={"question": "salary kab aati hai?"})

    assert r.status_code == 503
    assert r.headers["Retry-After"] == "8"  # rounded up: never retry too early


def test_unexpected_error_is_500_without_details(client):
    _answer_with(RuntimeError("bug with secret detail"))
    client = TestClient(app, raise_server_exceptions=False)

    r = client.post("/ask", json={"question": "salary kab aati hai?"})

    assert r.status_code == 500
    assert "secret detail" not in r.text


# --- /ask: validation (422) ----------------------------------------------------------


def test_category_literal_matches_faq_categories():
    assert set(get_args(Category)) == CATEGORIES


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": ""},
        {"question": "   \n "},
        {"question": "x" * (MAX_QUESTION_CHARS + 1)},
        {"question": 42},
        {"question": "salary?", "category": "salary"},  # not in CATEGORIES
        {"question": "salary?", "category": ""},
        {"question": "salary?", "extra": "field"},
    ],
)
def test_invalid_input_is_422_and_never_reaches_answer(client, calls, body):
    r = client.post("/ask", json=body)

    assert r.status_code == 422
    assert calls == []


def test_question_at_max_length_is_accepted(client):
    r = client.post("/ask", json={"question": "x" * MAX_QUESTION_CHARS})

    assert r.status_code == 200


def test_max_length_counts_after_stripping(client):
    r = client.post("/ask", json={"question": " " * 10 + "x" * MAX_QUESTION_CHARS})

    assert r.status_code == 200


# --- /health ------------------------------------------------------------------------


def test_health_ok_when_db_answers(client):
    r = client.get("/health")

    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_health_503_when_db_down(client):
    def db_down() -> None:
        raise psycopg.OperationalError("connection refused to 10.0.0.5")

    app.dependency_overrides[get_db_check] = lambda: db_down

    r = client.get("/health")

    assert r.status_code == 503
    assert r.json() == {"status": "unavailable"}
    assert "10.0.0.5" not in r.text


def test_health_does_not_call_answer(client, calls):
    client.get("/health")

    assert calls == []


# --- timings (Task 5 Step 4) ---------------------------------------------------------


def test_ask_returns_stage_timings_in_server_timing(client):
    r = client.post("/ask", json={"question": "salary kab aati hai?"})

    assert r.headers["Server-Timing"] == (
        "embed;dur=0.4, search;dur=7.9, llm;dur=950.3, guard;dur=0.3, total;dur=960.1"
    )


def test_one_log_line_per_ask_with_request_id_outcome_and_timings(client, caplog):
    with caplog.at_level(logging.INFO, logger="ai_lab.api"):
        r = client.post("/ask", json={"question": "salary kab aati hai?"})

    lines = [m for m in caplog.messages if r.headers["X-Request-ID"] in m]
    assert len(lines) == 1
    assert "outcome=answered" in lines[0]
    assert "llm=950.3" in lines[0]
    assert "total=960.1" in lines[0]


def test_503_carries_timings_of_the_failed_stages(client, caplog):
    error = RagUnavailable(
        "llm", LLMError("quota", status=429), {"embed": 0.4, "llm": 60000.0}
    )
    _answer_with(error)

    with caplog.at_level(logging.INFO, logger="ai_lab.api"):
        r = client.post("/ask", json={"question": "salary kab aati hai?"})

    assert r.status_code == 503
    assert r.headers["Server-Timing"] == "embed;dur=0.4, llm;dur=60000.0"
    line = next(m for m in caplog.messages if m.startswith("http "))
    assert "outcome=unavailable:llm" in line
    assert "llm=60000.0" in line


def test_health_has_no_server_timing(client):
    assert "Server-Timing" not in client.get("/health").headers
