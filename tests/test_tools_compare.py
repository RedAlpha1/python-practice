from pathlib import Path

import pytest

from ai_lab.agent_trace import Round, Trace
from ai_lab.evals import tools_compare as C
from ai_lab.llm.schemas import AssistantTurn, LLMResponse, ToolCall


def resp() -> LLMResponse:
    return LLMResponse(
        text="",
        input_tokens=10,
        output_tokens=2,
        thinking_tokens=0,
        finish_reason="stop",
        model="m",
        latency_ms=1,
        first_token_ms=None,
    )


def fake_trace(label: str, **kw) -> Trace:
    rounds = [
        Round(resp(), AssistantTurn(tool_calls=[ToolCall(name="ask_faq")])),
        Round(resp(), AssistantTurn(text="ans")),
    ]
    calls = [
        {"model": "m", "input_tokens": 10, "output_tokens": 2, "thinking_tokens": 0},
        {"model": "m", "input_tokens": 5, "output_tokens": 1, "tool": "ask_faq"},
        {"model": "m", "input_tokens": 10, "output_tokens": 2, "thinking_tokens": 0},
    ]
    base = {"final": "ans", "stop_reason": "answered", "calls": calls}
    return Trace(label, C.COMPARE_QUESTIONS[label], rounds, **{**base, **kw})


class FakeTracer:
    """trace_fn stand-in: returns scripted traces by label, records what ran."""

    def __init__(self, **overrides: dict) -> None:
        self.overrides = overrides
        self.ran: list[str] = []
        self.tools: list[list[str]] = []

    def __call__(self, label, question, tools, handlers, generate) -> Trace:
        self.ran.append(label)
        self.tools.append([t.name for t in tools])
        return fake_trace(label, **self.overrides.get(label, {}))


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "compare.jsonl"


def no_model(*_):
    raise AssertionError("no model call in tests")


def test_questions_a_to_g():
    assert list(C.COMPARE_QUESTIONS) == list("abcdefg")
    assert C.SYSTEM_V2.startswith(C.SYSTEM)
    assert "call ask_faq" in C.SYSTEM_V2


def test_row_counts_loop_and_in_tool_calls(path):
    tracer = FakeTracer()
    saved, _ = C.run("v2", ["b"], path=path, trace_fn=tracer, generate=no_model)

    [row] = saved
    assert (row.rounds, row.loop_calls, row.tool_calls) == (2, 2, 1)
    assert (row.loop_tokens, row.tool_tokens, row.total_tokens) == (24, 6, 30)
    assert row.tools_used == ["ask_faq"]
    assert tracer.tools == [["find_my_application", "list_my_applications", "ask_faq"]]
    assert C.load_rows(path) == saved


def test_resume_skips_pairs_already_saved(path):
    first = FakeTracer()
    C.run("v1", ["a", "b"], path=path, trace_fn=first, generate=no_model)

    again = FakeTracer()
    saved, skipped = C.run(
        "v1", ["a", "b", "c"], path=path, trace_fn=again, generate=no_model
    )
    assert again.ran == ["c"]
    assert skipped == ["a", "b"]
    assert [r.label for r in saved] == ["c"]

    # the other version is not skipped
    other = FakeTracer()
    C.run("v2", ["a"], path=path, trace_fn=other, generate=no_model)
    assert other.ran == ["a"]


def test_429_stops_the_run_and_is_not_saved(path):
    tracer = FakeTracer(b={"rate_limited": True, "final": None, "error": "429"})
    saved, _ = C.run(
        "v1", ["a", "b", "c"], path=path, trace_fn=tracer, generate=no_model
    )

    assert tracer.ran == ["a", "b"]
    assert [r.label for r in saved] == ["a"]
    # next day: b runs again, a is skipped
    retry = FakeTracer()
    C.run("v1", ["a", "b", "c"], path=path, trace_fn=retry, generate=no_model)
    assert retry.ran == ["b", "c"]


def test_api_error_is_not_saved_but_loop_failure_is(path):
    tracer = FakeTracer(
        a={"error": "LLMError(status=503): down", "final": None, "stop_reason": None},
        b={"error": "ToolLoopError: empty", "final": None, "stop_reason": None},
    )
    saved, _ = C.run("v1", ["a", "b"], path=path, trace_fn=tracer, generate=no_model)
    assert tracer.ran == ["a", "b"]  # a 503 does not stop the run
    assert [(r.label, r.stop_reason) for r in saved] == [("b", None)]


def test_report_puts_versions_side_by_side_with_totals(path):
    C.run("v1", ["a", "b"], path=path, trace_fn=FakeTracer(), generate=no_model)
    C.run("v2", ["b"], path=path, trace_fn=FakeTracer(), generate=no_model)

    table = C.report(C.load_rows(path))
    lines = table.splitlines()
    assert lines[0].startswith("| q | v1 rounds |")
    assert "| a | 2 | 2 | 1 | 30 | answered | 0 | - | - | - | - | - | - |" in lines
    assert (
        "| b | 2 | 2 | 1 | 30 | answered | 0 | 2 | 2 | 1 | 30 | answered | 0 |" in lines
    )
    # totals only over questions both versions have: b
    assert (
        lines[-1]
        == "| total (1 q in both) | 2 | 2 | 1 | 30 |  | 0 | 2 | 2 | 1 | 30 |  | 0 |"
    )
