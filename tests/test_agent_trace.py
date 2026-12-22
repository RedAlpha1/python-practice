from collections.abc import Sequence

from ai_lab.agent_trace import (
    QUESTIONS,
    build_rounds,
    format_trace,
    run_all,
    trace_question,
)
from ai_lab.llm.schemas import (
    AssistantTurn,
    LLMError,
    LLMResponse,
    ToolCall,
    ToolSpec,
    Turn,
)

TOOLS: list[ToolSpec] = []  # the fake model ignores the specs


def resp(n: int = 10, model: str = "gemini-3.5-flash") -> LLMResponse:
    return LLMResponse(
        text="",
        input_tokens=n,
        output_tokens=2,
        thinking_tokens=1,
        finish_reason="stop",
        model=model,
        latency_ms=50,
        first_token_ms=None,
    )


def call(name: str, **args) -> AssistantTurn:
    return AssistantTurn(tool_calls=[ToolCall(id=name, name=name, args=args)])


def say(text: str) -> AssistantTurn:
    return AssistantTurn(text=text)


class ScriptedModel:
    """Each call returns the next scripted turn, or raises it if it is an error."""

    def __init__(self, script: Sequence[AssistantTurn | Exception]) -> None:
        self.script = list(script)
        self.calls = 0

    def __call__(
        self, turns: list[Turn], tools: list[ToolSpec]
    ) -> tuple[AssistantTurn, LLMResponse]:
        step = self.script[self.calls]
        self.calls += 1
        if isinstance(step, Exception):
            raise step
        return step, resp(10 * self.calls)


HANDLERS = {"lookup": lambda key: {"key": key}, "boom": lambda: 1 / 0}


def test_full_run_pairs_rounds_with_calls_and_results():
    model = ScriptedModel([call("lookup", key="A17"), say("done")])
    t = trace_question("c", "q?", TOOLS, HANDLERS, model)

    assert t.final == "done" and t.error is None and not t.rate_limited
    assert len(t.rounds) == 2
    first, last = t.rounds
    assert first.turn is not None and first.turn.tool_calls[0].args == {"key": "A17"}
    assert first.results[0].output == {"key": "A17"}
    assert last.results == []
    assert t.tokens == (10 + 20, 4, 2)

    text = format_trace(t)
    assert 'call: lookup({"key": "A17"})' in text
    assert 'result lookup: {"key": "A17"}' in text
    assert "final: 'done'" in text
    assert "rounds=2 tokens=36" in text


def test_tool_error_is_shown():
    t = trace_question(
        "x", "q", TOOLS, HANDLERS, ScriptedModel([call("boom"), say("sorry")])
    )
    assert "error  boom: ZeroDivisionError" in format_trace(t)


def test_tool_loop_error_keeps_partial_trace():
    model = ScriptedModel([call("lookup", key="1"), call("lookup", key="2")])
    t = trace_question("x", "q", TOOLS, HANDLERS, model, max_steps=2)

    assert t.final is None
    assert t.error is not None and t.error.startswith("ToolLoopError")
    assert len(t.rounds) == 2
    assert [r.results[0].output for r in t.rounds] == [{"key": "1"}, {"key": "2"}]


def test_empty_reply_round_is_kept():
    t = trace_question("x", "q", TOOLS, HANDLERS, ScriptedModel([AssistantTurn()]))
    assert len(t.rounds) == 1 and t.rounds[0].turn is None
    assert "(empty reply)" in format_trace(t)


def test_429_mid_question_keeps_finished_rounds():
    model = ScriptedModel([call("lookup", key="A17"), LLMError("quota", status=429)])
    t = trace_question("x", "q", TOOLS, HANDLERS, model)

    assert t.rate_limited and t.final is None
    assert t.error == "LLMError(status=429): quota"
    assert len(t.rounds) == 1
    assert t.rounds[0].results[0].output == {"key": "A17"}


def test_other_llm_error_is_not_a_rate_limit():
    t = trace_question(
        "x", "q", TOOLS, HANDLERS, ScriptedModel([LLMError("bad", status=400)])
    )
    assert not t.rate_limited and t.rounds == []


def test_429_inside_a_tool_marks_rate_limited():
    def quota(**_):
        raise LLMError("embed quota", status=429)

    t = trace_question(
        "x", "q", TOOLS, {"lookup": quota}, ScriptedModel([call("lookup"), say("?")])
    )
    assert t.rate_limited and t.final == "?"


def test_run_all_stops_after_a_429_and_keeps_earlier_traces():
    model = ScriptedModel([say("hi"), LLMError("quota", status=429), say("never")])
    emitted: list = []
    traces = run_all("abc", TOOLS, HANDLERS, model, emitted.append)

    assert [t.label for t in traces] == ["a", "b"]
    assert emitted == traces
    assert traces[0].final == "hi" and traces[1].rate_limited
    assert model.calls == 2


def test_unpriced_model_cost_is_none():
    t = trace_question("x", "q", TOOLS, HANDLERS, ScriptedModel([say("hi")]))
    t.rounds[0].response = resp(model="no-such-model")
    assert t.cost() is None
    assert "n/a" in format_trace(t)


def test_build_rounds_with_no_turns():
    assert build_rounds([], []) == []


def test_default_questions_are_in_order():
    assert list(QUESTIONS) == ["a", "b", "c", "d", "e"]
    assert QUESTIONS["a"] == "Hi"
