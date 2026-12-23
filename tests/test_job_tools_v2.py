import pytest

from ai_lab.job_tools_v2 import (
    HANDLERS,
    TOOLS,
    ask_faq,
    find_my_application,
    list_my_applications,
)
from ai_lab.llm.schemas import LLMError, ToolCall
from ai_lab.llm.tools import run_tool
from ai_lab.rag import FALLBACK, RagAnswer, RagResult, RagUnavailable


def test_tools_and_handlers_match_and_v1_only_tools_are_gone():
    assert [t.name for t in TOOLS] == list(HANDLERS)
    assert set(HANDLERS) == {"find_my_application", "list_my_applications", "ask_faq"}


# ── find_my_application ───────────────────────────────────────────────
@pytest.mark.parametrize(
    "name", ["QuickKart", "quickkart", "QUICKKART", "Quick Kart", " quick  kart "]
)
def test_find_matches_ignoring_case_and_spaces(name):
    assert find_my_application(name) == {
        "found": True,
        "application_id": "A17",
        "company": "QuickKart",
        "role": "Delivery partner",
        "status": "shortlisted",
        "interview_at": "2026-12-23 11:00",
    }


def test_find_fresh_box_has_no_interview():
    out = find_my_application("fresh box")
    assert (out["application_id"], out["status"], out["interview_at"]) == (
        "A21",
        "applied",
        None,
    )


def test_partial_name_is_not_a_match():
    assert find_my_application("Quick")["found"] is False


def test_not_found_is_a_normal_result_listing_the_companies():
    result = run_tool(
        ToolCall(name="find_my_application", args={"company": "SpeedyBox"}), HANDLERS
    )
    assert result.error is None
    assert result.output == {
        "found": False,
        "your_companies": ["QuickKart", "FreshBox"],
    }


def test_list_includes_status():
    assert [(a["company"], a["status"]) for a in list_my_applications()] == [
        ("QuickKart", "shortlisted"),
        ("FreshBox", "applied"),
    ]


# ── ask_faq ───────────────────────────────────────────────────────────
def rag_result(outcome, answer: RagAnswer) -> RagResult:
    return RagResult(answer=answer, outcome=outcome, sources=())


ANSWERED = RagAnswer(answerable=True, answer="7 tarikh ko.", citations=("f05",))
REFUSED = RagAnswer(answerable=False, answer="FAQ mein nahi hai.", citations=())


def test_ask_faq_passes_the_original_question_to_rag_answer(monkeypatch):
    seen: list = []

    def fake_answer(question, *args, **kwargs):
        seen.append((question, args, kwargs))
        return rag_result("answered", ANSWERED)

    monkeypatch.setattr("ai_lab.job_tools_v2.answer", fake_answer)
    run_tool(
        ToolCall(name="ask_faq", args={"question": "Salary kab aati hai?"}), HANDLERS
    )
    # no rewrite_fn, k or category: production defaults, rewrite on
    assert seen == [("Salary kab aati hai?", (), {})]


@pytest.mark.parametrize(
    ("outcome", "ans", "expected"),
    [
        (
            "answered",
            ANSWERED,
            {"answerable": True, "answer": "7 tarikh ko.", "citations": ["f05"]},
        ),
        (
            "refused",
            REFUSED,
            {"answerable": False, "answer": "FAQ mein nahi hai.", "citations": []},
        ),
        (
            "refused:low_score",
            FALLBACK,
            {"answerable": False, "answer": FALLBACK.answer, "citations": []},
        ),
        (
            "fallback:citations",
            FALLBACK,
            {"answerable": False, "answer": FALLBACK.answer, "citations": []},
        ),
    ],
)
def test_ask_faq_maps_each_outcome(outcome, ans, expected):
    out = ask_faq("q", answer_fn=lambda q: rag_result(outcome, ans))
    assert out == {"outcome": outcome, **expected}


def test_rag_unavailable_becomes_a_tool_error(monkeypatch):
    def down(question):
        raise RagUnavailable("llm", LLMError("quota", status=429))

    monkeypatch.setattr("ai_lab.job_tools_v2.answer", down)
    result = run_tool(ToolCall(name="ask_faq", args={"question": "q"}), HANDLERS)
    assert result.output is None
    assert result.error == "RagUnavailable: llm failed: quota"


def test_ask_faq_schema_says_do_not_translate():
    spec = next(t for t in TOOLS if t.name == "ask_faq")
    desc = spec.parameter["properties"]["question"]["description"]
    assert "Do not translate" in desc
    assert "do not translate" in spec.description
