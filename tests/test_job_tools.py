import pytest

from ai_lab.job_tools import (
    FAQ_TOP_K,
    HANDLERS,
    TOOLS,
    get_application_status,
    list_my_applications,
    search_faq,
)
from ai_lab.llm.schemas import ToolCall
from ai_lab.llm.tools import run_tool
from ai_lab.pg_search import PgHit


def hit(faq_id: str) -> PgHit:
    return PgHit(faq_id, 0, f"text of {faq_id}", "pay", 0.9)


def test_every_tool_has_a_handler():
    assert [t.name for t in TOOLS] == list(HANDLERS)


def test_list_has_no_status():
    apps = list_my_applications()
    assert apps == [
        {"application_id": "A17", "company": "QuickKart", "role": "Delivery partner"},
        {"application_id": "A21", "company": "FreshBox", "role": "Picker"},
    ]


def test_list_returns_copies():
    list_my_applications()[0]["company"] = "changed"
    assert list_my_applications()[0]["company"] == "QuickKart"


def test_status_of_known_ids():
    assert get_application_status("A17") == {
        "application_id": "A17",
        "status": "shortlisted",
        "interview_at": "2026-12-23 11:00",
    }
    assert get_application_status("A21")["status"] == "applied"


def test_unknown_id_becomes_a_clear_tool_error():
    with pytest.raises(ValueError, match="no application with id 'SpeedyBox'"):
        get_application_status("SpeedyBox")

    result = run_tool(
        ToolCall(name="get_application_status", args={"application_id": "X9"}),
        HANDLERS,
    )
    assert result.output is None
    assert result.error is not None
    assert "list_my_applications" in result.error


def test_search_faq_embeds_as_query_and_returns_id_and_content():
    seen: dict = {}

    def fake_embed(text: str) -> list[float]:
        seen["text"] = text
        return [0.1]

    def fake_search(vec: list[float], k: int) -> list[PgHit]:
        seen["vec"], seen["k"] = vec, k
        return [hit("f05"), hit("f06")]

    out = search_faq("salary date", embed_fn=fake_embed, search_fn=fake_search)

    assert seen == {"text": "salary date", "vec": [0.1], "k": FAQ_TOP_K}
    assert out == [
        {"faq_id": "f05", "content": "text of f05"},
        {"faq_id": "f06", "content": "text of f06"},
    ]


def test_default_embed_uses_query_kind(monkeypatch):
    calls: list = []
    monkeypatch.setattr(
        "ai_lab.job_tools.embed",
        lambda texts, kind: calls.append((texts, kind)) or [[0.2]],
    )
    out = search_faq("q", search_fn=lambda vec, k: [hit("f01")])
    assert calls == [(["q"], "query")]
    assert out[0]["faq_id"] == "f01"


def test_search_faq_rejects_empty_query():
    with pytest.raises(ValueError, match="empty"):
        search_faq("  ", embed_fn=lambda t: [], search_fn=lambda v, k: [])


def test_search_faq_schema_asks_for_english():
    spec = next(t for t in TOOLS if t.name == "search_faq")
    desc = spec.parameter["properties"]["query"]["description"]
    assert "English" in desc
    assert spec.parameter["required"] == ["query"]


def test_model_cannot_pass_test_hooks():
    # The handler is the wrapper: extra args like search_fn are a TypeError.
    result = run_tool(
        ToolCall(name="search_faq", args={"query": "x", "search_fn": "evil"}),
        HANDLERS,
    )
    assert result.error is not None
    assert "TypeError" in result.error
