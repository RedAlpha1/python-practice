from collections.abc import Sequence

from ai_lab.agent_trace import (
    QUESTIONS,
    build_rounds,
    call_tokens,
    capture_usage,
    format_trace,
    is_429,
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
from ai_lab.llm.usage import record, usage_logger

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
    # max_steps reached, then the forced final call is empty: ToolLoopError
    model = ScriptedModel(
        [call("lookup", key="1"), call("lookup", key="2"), AssistantTurn()]
    )
    t = trace_question("x", "q", TOOLS, HANDLERS, model, max_steps=2)

    assert t.final is None and t.stop_reason is None
    assert t.error is not None and t.error.startswith("ToolLoopError")
    assert len(t.rounds) == 3
    assert [r.results[0].output for r in t.rounds[:2]] == [{"key": "1"}, {"key": "2"}]
    assert t.rounds[2].turn is None
    assert "stop_reason=(failed) repeats=0" in format_trace(t)


def test_answered_run_prints_stop_reason():
    t = trace_question("x", "q", TOOLS, HANDLERS, ScriptedModel([say("hi")]))
    assert (t.stop_reason, t.repeats) == ("answered", 0)
    assert "stop_reason=answered repeats=0" in format_trace(t)


def test_forced_final_round_is_tagged():
    model = ScriptedModel([call("lookup", key="1"), say("from what I have")])
    t = trace_question("x", "q", TOOLS, HANDLERS, model, max_steps=1)

    assert t.stop_reason == "max_steps" and t.final == "from what I have"
    text = format_trace(t)
    assert "round 2 [forced final, no tools]" in text
    assert "round 1 [forced" not in text
    assert "stop_reason=max_steps" in text


def test_repeats_are_counted_and_shown():
    same = call("lookup", key="1")
    model = ScriptedModel([same, same, say("ok")])
    t = trace_question("x", "q", TOOLS, HANDLERS, model)

    assert t.repeats == 1
    assert "error  lookup: repeated call:" in format_trace(t)
    assert "repeats=1" in format_trace(t)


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


# ── hidden calls, from usage records ─────────────────────────────────
class RecordingModel(ScriptedModel):
    """Like ScriptedModel, but emits a usage record per call, as Gemini does."""

    def __call__(self, turns, tools):
        turn, response = super().__call__(turns, tools)
        record(response)
        return turn, response


def faq_tool(**_):
    # a tool that makes two model calls of its own (like ask_faq: rewrite + answer)
    record(resp(n=100))
    record(resp(n=200))
    return {"answer": "x"}


def test_calls_inside_a_tool_are_counted_apart_from_the_loop():
    model = RecordingModel([call("faq"), say("ok")])
    t = trace_question("x", "q", TOOLS, {"faq": faq_tool}, model)

    assert len(t.loop_calls) == 2 and len(t.tool_calls) == 2
    assert {c["tool"] for c in t.tool_calls} == {"faq"}
    assert call_tokens(t.loop_calls) == (10 + 3) + (20 + 3)
    assert call_tokens(t.tool_calls) == (100 + 3) + (200 + 3)
    assert (
        "usage records: loop calls=2 tokens=36 | in-tool calls=2 tokens=306 "
        "{'faq': 2}" in format_trace(t)
    )


def test_records_outside_the_question_are_not_counted():
    record(resp())  # before
    t = trace_question("x", "q", TOOLS, HANDLERS, RecordingModel([say("hi")]))
    record(resp())  # after
    assert len(t.calls) == 1


def test_capture_does_not_leave_the_logger_changed():
    level, handlers = usage_logger.level, list(usage_logger.handlers)
    with capture_usage():
        pass
    assert (usage_logger.level, usage_logger.handlers) == (level, handlers)


def test_429_wrapped_by_rag_unavailable_marks_rate_limited():
    from ai_lab.rag import RagUnavailable

    def down(**_):
        e = LLMError("quota", status=429)
        raise RagUnavailable("llm", e) from e  # as rag.answer() does

    t = trace_question(
        "x", "q", TOOLS, {"lookup": down}, ScriptedModel([call("lookup"), say("?")])
    )
    assert t.rate_limited


def test_is_429_follows_causes_only():
    try:
        try:
            raise LLMError("quota", status=429)
        except LLMError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert is_429(outer)
    assert not is_429(LLMError("bad", status=400))
    assert not is_429(ValueError("x"))
