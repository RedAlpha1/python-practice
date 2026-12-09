"""RAG eval scoring with hand-built RagResults: no API, no database."""

import pytest

from ai_lab.evals.rag import detect_language, score_case
from ai_lab.evals.retrieval import Query
from ai_lab.rag import FALLBACK, SUPPORT_LINE, RagAnswer, RagResult, Source

SALARY_Q = Query(
    id="q01",
    query="paise kab aayenge account mein",
    expected="f05",
    lang="hinglish",
    key_facts=["7th", "7 tareekh"],
)
SUPPORT_Q = Query(
    id="q15",
    query="customer care se baat kaise karu",
    expected="f29",
    lang="hinglish",
    key_facts=["1800-123-4567", "Help"],
)
LOAN_Q = Query(
    id="n05", query="mujhe 50000 ka loan chahiye", expected=None, lang="hinglish"
)


def src(*ids: str) -> tuple[Source, ...]:
    return tuple(Source(faq_id=i, question="q", answer="a", score=0.7) for i in ids)


SALARY_SOURCES = src("f05", "f06")


def result(outcome, text="", citations=(), sources=SALARY_SOURCES) -> RagResult:
    answerable = outcome == "answered"
    answer = RagAnswer(answerable=answerable, answer=text, citations=tuple(citations))
    return RagResult(answer=answer, outcome=outcome, sources=sources)


# --- detect_language -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        pytest.param("सैलरी हर महीने 7 तारीख को आती है।", "devanagari", id="devanagari"),
        pytest.param("Salary 7 तारीख को aati hai", "devanagari", id="mixed-script"),
        pytest.param("Yeh FAQ iske baare mein nahi batata.", "hinglish", id="hinglish"),
        pytest.param(
            "Salary har mahine 7 tareekh ko aati hai.", "hinglish", id="hinglish-2"
        ),
        pytest.param("This FAQ doesn't cover that.", "english", id="english"),
        pytest.param(
            "Go to Settings, then Phone Number.", "english", id="english-ui-words"
        ),
        pytest.param(
            "The bare minimum is 5 MB.", "english", id="english-bare-not-marker"
        ),
    ],
)
def test_detect_language(text, lang):
    assert detect_language(text) == lang


def test_detect_language_known_miss_hinglish_with_only_english_words():
    # Documented limitation: no Hindi marker word, so it reads as English.
    assert detect_language("Settings open, phone number change") == "english"


# --- score_case: answerable queries -----------------------------------------------------


def test_everything_right():
    s = score_case(
        SALARY_Q,
        result("answered", "Salary har mahine 7 tareekh ko aati hai.", ["f05"]),
    )

    assert (s.retrieval_hit, s.decision_correct, s.answer_correct) == (True, True, True)
    assert (s.citation_correct, s.language_ok, s.failure) == (True, True, None)


def test_retrieval_miss_with_wrong_answer_is_a_retrieval_failure():
    # f05 was never retrieved, and the answer is wrong. Blame retrieval: the
    # model never saw the right FAQ, so the answer isn't scored at all.
    s = score_case(
        SALARY_Q,
        result(
            "answered",
            "Salary 15 tareekh ko aati hai.",
            ["f06"],
            sources=src("f06", "f22"),
        ),
    )

    assert s.retrieval_hit is False
    assert s.answer_correct is None
    assert s.citation_correct is None
    assert s.failure == "retrieval"


@pytest.mark.parametrize(
    "outcome",
    ["refused", "refused:low_score", "fallback:citations", "fallback:bad_output"],
)
def test_answerable_but_not_answered_is_a_decision_failure(outcome):
    text = FALLBACK.answer if outcome != "refused" else "FAQ mein nahi hai."
    s = score_case(SALARY_Q, result(outcome, text))

    assert s.retrieval_hit is True
    assert s.decision_correct is False
    assert s.answer_correct is None
    assert s.failure == "decision"


def test_answered_without_a_key_fact_is_an_answer_failure():
    s = score_case(SALARY_Q, result("answered", "Salary jaldi aa jayegi.", ["f05"]))

    assert (s.answer_correct, s.failure) == (False, "answer")


def test_right_answer_wrong_citation_is_a_citation_failure():
    s = score_case(SALARY_Q, result("answered", "7 tareekh ko aati hai.", ["f06"]))

    assert (s.answer_correct, s.citation_correct, s.failure) == (
        True,
        False,
        "citation",
    )


def test_right_answer_in_the_wrong_language_is_a_language_failure():
    s = score_case(SALARY_Q, result("answered", "Salary comes on the 7th.", ["f05"]))

    assert (s.answer_correct, s.language_ok, s.failure) == (True, False, "language")


def test_support_line_never_counts_as_a_key_fact():
    # A refusal for q15 carries SUPPORT_LINE ("Help", the number). It must not
    # score as a correct answer.
    s = score_case(
        SUPPORT_Q,
        result("refused", f"FAQ mein nahi hai. {SUPPORT_LINE}", sources=src("f29")),
    )

    assert s.decision_correct is False
    assert s.answer_correct is None
    assert s.language_ok is True  # judged on the model's sentence only


# --- score_case: refuse queries ----------------------------------------------------------


@pytest.mark.parametrize(
    ("outcome", "language_ok"),
    [
        pytest.param("refused", True, id="model-refused-in-hinglish"),
        pytest.param("refused:low_score", None, id="code-refused-fixed-text"),
        pytest.param("fallback:no_sources", None, id="fallback"),
    ],
)
def test_refuse_query_not_answered_is_correct(outcome, language_ok):
    text = (
        "Yeh FAQ iske baare mein nahi batata."
        if outcome == "refused"
        else FALLBACK.answer
    )

    s = score_case(LOAN_Q, result(outcome, text, sources=src("f02")))

    assert s.retrieval_hit is None  # no right FAQ to retrieve
    assert s.decision_correct is True
    assert (s.answer_correct, s.citation_correct) == (None, None)
    assert s.language_ok is language_ok
    assert s.failure is None


def test_refuse_query_answered_is_a_decision_failure():
    s = score_case(
        LOAN_Q, result("answered", "Haan, loan milta hai.", ["f02"], src("f02"))
    )

    assert (s.decision_correct, s.failure) == (False, "decision")


def test_refuse_query_refused_in_english_is_a_language_failure():
    s = score_case(
        LOAN_Q, result("refused", "This FAQ doesn't cover that.", sources=src("f02"))
    )

    assert (s.decision_correct, s.language_ok, s.failure) == (True, False, "language")


def test_heldout_flag_is_carried_through():
    q = SALARY_Q.model_copy(update={"id": "h01", "heldout": True})

    assert score_case(q, result("answered", "7th ko.", ["f05"])).heldout is True
