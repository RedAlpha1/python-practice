from datetime import datetime

import pytest
from pydantic import BaseModel

from ai_lab.llm import cost
from ai_lab.llm.schemas import (
    AssistantTurn,
    LLMResponse,
    ToolCall,
    ToolResultsTurn,
    ToolSpec,
    Turn,
    UserText,
)
from ai_lab.llm.tools import (
    FINAL_INSTRUCTION,
    GenerateFn,
    Handler,
    ToolLoopError,
    run_tool,
    run_with_tools,
)


def scripted(*replies: AssistantTurn, model: str = "fake") -> GenerateFn:
    """A fake `generate` that plays the replies in order. No API call.

    Call number n reports latency_ms == n, so a test can tell the rounds apart.
    """
    it = iter(replies)
    n = 0

    def fake(
        turns: list[Turn], tools: list[ToolSpec]
    ) -> tuple[AssistantTurn, LLMResponse]:
        nonlocal n
        n += 1
        return next(it), LLMResponse(
            text="",
            input_tokens=0,
            output_tokens=0,
            thinking_tokens=0,
            finish_reason="stop",
            model=model,
            latency_ms=n,
            first_token_ms=None,
        )

    return fake


def add(a: int, b: int) -> int:
    return a + b


def boom(**_kwargs) -> int:
    raise ZeroDivisionError("division by zero")


HANDLERS = {"add": add, "boom": boom}
QUESTION: list[Turn] = [UserText(text="17 + 25?")]


def call(name: str, id: str, **args) -> ToolCall:
    return ToolCall(id=id, name=name, args=args)


def last_results(history: list[Turn]):
    turn = history[-2]
    assert isinstance(turn, ToolResultsTurn)
    return turn.results


def history_of(*args, **kwargs) -> list[Turn]:
    return run_with_tools(*args, **kwargs).history


# ── run_with_tools ────────────────────────────────────────────────────
def test_plain_text_answer_is_two_turns():
    history = history_of(
        QUESTION, [], HANDLERS, generate=scripted(AssistantTurn(text="Hi."))
    )
    assert [t.kind for t in history] == ["user", "assistant"]


def test_one_tool_call_then_text():
    generate = scripted(
        AssistantTurn(tool_calls=[call("add", "c1", a=17, b=25)]),
        AssistantTurn(text="It is 42."),
    )
    history = history_of(QUESTION, [], HANDLERS, generate=generate)

    assert [t.kind for t in history] == [
        "user",
        "assistant",
        "tool_results",
        "assistant",
    ]
    [result] = last_results(history)
    assert (result.call_id, result.name, result.output) == ("c1", "add", 42)


def test_two_calls_in_one_round_make_one_results_turn():
    generate = scripted(
        AssistantTurn(
            tool_calls=[call("add", "c1", a=1, b=2), call("add", "c2", a=10, b=20)]
        ),
        AssistantTurn(text="3 and 30."),
    )
    history = history_of(QUESTION, [], HANDLERS, generate=generate)

    results_turns = [t for t in history if isinstance(t, ToolResultsTurn)]
    assert len(results_turns) == 1
    assert [(r.call_id, r.output) for r in results_turns[0].results] == [
        ("c1", 3),
        ("c2", 30),
    ]


def test_unknown_tool_becomes_error_result_not_crash():
    generate = scripted(
        AssistantTurn(tool_calls=[call("get_weather", "c1", city="Pune")]),
        AssistantTurn(text="I have no weather tool."),
    )
    history = history_of(QUESTION, [], HANDLERS, generate=generate)

    [result] = last_results(history)
    assert result.output is None
    assert result.error is not None
    assert "unknown tool 'get_weather'" in result.error
    assert "Available: ['add', 'boom']" in result.error


def test_handler_exception_becomes_error_result():
    generate = scripted(
        AssistantTurn(tool_calls=[call("boom", "c1")]),
        AssistantTurn(text="That failed."),
    )
    history = history_of(QUESTION, [], HANDLERS, generate=generate)

    [result] = last_results(history)
    assert result.error == "ZeroDivisionError: division by zero"


def test_tool_calls_forever_end_with_a_forced_answer():
    # Was: ToolLoopError "after 3 steps". Now one more call, without tools.
    generate = scripted(
        AssistantTurn(tool_calls=[call("add", "c1", a=1, b=1)]),
        AssistantTurn(tool_calls=[call("add", "c2", a=2, b=2)]),
        AssistantTurn(tool_calls=[call("add", "c3", a=3, b=3)]),
        AssistantTurn(text="2, 4 and 6."),
    )
    result = run_with_tools(QUESTION, [], HANDLERS, generate=generate, max_steps=3)
    assert result.stop_reason == "max_steps"
    assert result.history[-1] == AssistantTurn(text="2, 4 and 6.")


def test_empty_reply_raises_and_is_not_added_to_history():
    seen: list[list[Turn]] = []

    def generate(turns: list[Turn], tools: list[ToolSpec]):
        seen.append(list(turns))
        return scripted(AssistantTurn())(turns, tools)

    with pytest.raises(ToolLoopError, match="empty reply, finish_reason=stop"):
        history_of(QUESTION, [], HANDLERS, generate=generate)
    assert len(seen) == 1  # stopped at once, no second round with a bad turn


def test_callers_turns_list_is_not_mutated():
    turns: list[Turn] = [UserText(text="hi")]
    history = history_of(
        turns, [], HANDLERS, generate=scripted(AssistantTurn(text="Hello."))
    )
    assert len(turns) == 1
    assert len(history) == 2
    assert history is not turns


# ── run_tool ──────────────────────────────────────────────────────────
class Point(BaseModel):
    x: int
    y: int


def test_pydantic_output_is_converted_to_json_data():
    result = run_tool(call("origin", "c1"), {"origin": lambda: Point(x=0, y=0)})
    assert result.output == {"x": 0, "y": 0}


def test_datetime_output_is_converted_to_json_data():
    when = datetime(2026, 10, 26, 9, 30)
    result = run_tool(call("now", "c1"), {"now": lambda: when})
    assert result.output == "2026-10-26T09:30:00"


def test_unserializable_output_becomes_error_result():
    result = run_tool(call("odd", "c1"), {"odd": lambda: object()})
    assert result.output is None
    assert result.error is not None
    assert "not JSON-serializable" in result.error


# ── step 7: the usage of every round ──────────────────────────────────
def test_one_round_for_a_plain_answer():
    result = run_with_tools(
        QUESTION, [], HANDLERS, generate=scripted(AssistantTurn(text="Hi."))
    )
    assert [r.latency_ms for r in result.rounds] == [1]


def test_rounds_match_the_number_of_model_calls_in_order():
    generate = scripted(
        AssistantTurn(tool_calls=[call("add", "c1", a=1, b=2)]),
        AssistantTurn(tool_calls=[call("add", "c2", a=3, b=4)]),
        AssistantTurn(text="Done."),
    )
    result = run_with_tools(QUESTION, [], HANDLERS, generate=generate)

    assert len(result.rounds) == 3
    assert [r.latency_ms for r in result.rounds] == [1, 2, 3]  # in call order


def test_two_calls_in_one_round_are_still_one_model_call():
    generate = scripted(
        AssistantTurn(
            tool_calls=[call("add", "c1", a=1, b=2), call("add", "c2", a=3, b=4)]
        ),
        AssistantTurn(text="Done."),
    )
    result = run_with_tools(QUESTION, [], HANDLERS, generate=generate)

    assert len(result.rounds) == 2  # two API calls, although three turns were added


def test_failed_run_still_reports_the_rounds_it_used():
    # Was: three tool rounds then ToolLoopError. Now the run fails only if the
    # forced final call is empty too, and that call is a round as well.
    generate = scripted(
        AssistantTurn(tool_calls=[call("add", "c1", a=1, b=1)]),
        AssistantTurn(tool_calls=[call("add", "c2", a=2, b=2)]),
        AssistantTurn(tool_calls=[call("add", "c3", a=3, b=3)]),
        AssistantTurn(),
    )
    with pytest.raises(ToolLoopError) as info:
        run_with_tools(QUESTION, [], HANDLERS, generate=generate, max_steps=3)
    assert len(info.value.rounds) == 4


def test_empty_reply_error_includes_the_round_that_was_empty():
    with pytest.raises(ToolLoopError) as info:
        run_with_tools(QUESTION, [], HANDLERS, generate=scripted(AssistantTurn()))
    assert len(info.value.rounds) == 1  # tokens were spent on that empty reply


def test_total_cost_adds_up_the_rounds_of_a_known_model(monkeypatch):
    monkeypatch.setattr(
        cost, "PRICES", {"priced": cost.Price(input_per_m=2.0, output_per_m=10.0)}
    )
    generate = scripted(
        AssistantTurn(tool_calls=[call("add", "c1", a=1, b=2)]),
        AssistantTurn(text="3."),
        model="priced",
    )
    result = run_with_tools(QUESTION, [], HANDLERS, generate=generate)
    # give the two rounds known token counts, then check the sum by hand
    result.rounds[0].input_tokens = 500_000
    result.rounds[1].output_tokens = 100_000

    assert result.total_cost_usd() == pytest.approx(
        500_000 * 2 / 1e6 + 100_000 * 10 / 1e6
    )


def test_total_cost_is_none_if_any_round_is_unpriced():
    result = run_with_tools(
        QUESTION, [], HANDLERS, generate=scripted(AssistantTurn(text="Hi."))
    )  # model "fake" has no price
    assert result.total_cost_usd() is None


def test_two_tool_rounds_then_a_final_answer_make_three_rounds():
    generate = scripted(
        AssistantTurn(tool_calls=[call("add", "c1", a=1, b=2)]),
        AssistantTurn(tool_calls=[call("add", "c2", a=3, b=4)]),
        AssistantTurn(text="Done."),
    )
    result = run_with_tools(QUESTION, [], HANDLERS, generate=generate)

    assert len(result.rounds) == 3


def test_failed_run_error_carries_the_history_so_far():
    # Was: ToolLoopError at max_steps. Now: an empty forced final answer.
    generate = scripted(
        AssistantTurn(tool_calls=[call("add", "c1", a=1, b=1)]),
        AssistantTurn(tool_calls=[call("add", "c2", a=2, b=2)]),
        AssistantTurn(),
    )
    with pytest.raises(ToolLoopError) as info:
        run_with_tools(QUESTION, [], HANDLERS, generate=generate, max_steps=2)

    # user, then (assistant, results) twice: everything up to giving up
    assert [t.kind for t in info.value.history] == [
        "user",
        "assistant",
        "tool_results",
        "assistant",
        "tool_results",
    ]


def test_empty_reply_error_history_excludes_the_empty_turn():
    with pytest.raises(ToolLoopError) as info:
        run_with_tools(QUESTION, [], HANDLERS, generate=scripted(AssistantTurn()))

    assert [t.kind for t in info.value.history] == ["user"]


def test_total_tokens_adds_input_output_and_thinking_over_all_rounds():
    generate = scripted(
        AssistantTurn(tool_calls=[call("add", "c1", a=1, b=2)]),
        AssistantTurn(text="3."),
    )
    result = run_with_tools(QUESTION, [], HANDLERS, generate=generate)
    first, second = result.rounds
    first.input_tokens, first.output_tokens, first.thinking_tokens = 10, 5, 100
    second.input_tokens, second.output_tokens, second.thinking_tokens = 20, 7, 0

    assert result.total_tokens == 10 + 5 + 100 + 20 + 7 + 0


# ── Block 1: repeated calls and the forced final answer ───────────────
class Recording:
    """Wraps a fake generate and keeps what each call was sent."""

    def __init__(self, inner: GenerateFn) -> None:
        self.inner = inner
        self.sent: list[tuple[list[Turn], list[ToolSpec]]] = []

    def __call__(self, turns: list[Turn], tools: list[ToolSpec]):
        self.sent.append((list(turns), list(tools)))
        return self.inner(turns, tools)


SPEC = ToolSpec(name="add", description="Add", parameter={"type": "object"})


def counting_add(calls: list) -> dict[str, Handler]:
    def add_(a: int, b: int) -> int:
        calls.append((a, b))
        return a + b

    return {"add": add_}


def test_repeated_identical_call_is_not_run_and_gets_the_repeat_error():
    ran: list = []
    generate = scripted(
        AssistantTurn(tool_calls=[call("add", "c1", a=1, b=2)]),
        AssistantTurn(tool_calls=[call("add", "c2", b=2, a=1)]),  # key order differs
        AssistantTurn(text="3."),
    )
    result = run_with_tools(QUESTION, [], counting_add(ran), generate=generate)

    assert ran == [(1, 2)]  # the handler ran once
    [repeat] = last_results(result.history)
    assert repeat.output is None
    assert repeat.call_id == "c2"
    assert repeat.error == (
        'repeated call: add({"a": 1, "b": 2}) was already run in round 1; '
        "its result is above. Use it, try something different, or answer."
    )
    assert (result.stop_reason, result.repeats) == ("answered", 1)


def test_same_tool_with_different_args_is_not_a_repeat():
    ran: list = []
    generate = scripted(
        AssistantTurn(tool_calls=[call("add", "c1", a=1, b=2)]),
        AssistantTurn(tool_calls=[call("add", "c2", a=1, b=3)]),
        AssistantTurn(text="3 and 4."),
    )
    result = run_with_tools(QUESTION, [], counting_add(ran), generate=generate)

    assert ran == [(1, 2), (1, 3)]
    assert result.repeats == 0
    assert last_results(result.history)[0].output == 4


def test_passing_max_repeats_forces_a_final_answer():
    same = AssistantTurn(tool_calls=[call("add", "c", a=1, b=1)])
    generate = Recording(scripted(same, same, same, AssistantTurn(text="2.")))
    result = run_with_tools(
        QUESTION, [SPEC], HANDLERS, generate=generate, max_steps=10, max_repeats=1
    )

    # round 1 runs it, rounds 2 and 3 repeat it: 2 repeats > 1, so call 4 is forced
    assert (result.stop_reason, result.repeats) == ("repeats", 2)
    assert len(generate.sent) == 4
    assert [tools for _, tools in generate.sent] == [[SPEC], [SPEC], [SPEC], []]
    assert result.history[-1] == AssistantTurn(text="2.")


def test_max_repeats_is_not_passed_at_exactly_the_limit():
    same = AssistantTurn(tool_calls=[call("add", "c", a=1, b=1)])
    generate = scripted(same, same, same, AssistantTurn(text="2."))
    result = run_with_tools(QUESTION, [], HANDLERS, generate=generate)

    assert (result.stop_reason, result.repeats) == ("answered", 2)  # default 2


def test_hitting_max_steps_forces_a_final_answer_without_tools():
    generate = Recording(
        scripted(
            AssistantTurn(tool_calls=[call("add", "c1", a=1, b=1)]),
            AssistantTurn(tool_calls=[call("add", "c2", a=2, b=2)]),
            AssistantTurn(text="2 and 4."),
        )
    )
    result = run_with_tools(QUESTION, [SPEC], HANDLERS, generate=generate, max_steps=2)

    assert (result.stop_reason, result.repeats) == ("max_steps", 0)
    assert generate.sent[-1][1] == []
    assert result.history[-1] == AssistantTurn(text="2 and 4.")


def test_final_instruction_is_sent_but_not_in_the_returned_history():
    generate = Recording(
        scripted(
            AssistantTurn(tool_calls=[call("add", "c1", a=1, b=1)]),
            AssistantTurn(text="2."),
        )
    )
    result = run_with_tools(QUESTION, [], HANDLERS, generate=generate, max_steps=1)

    last_sent = generate.sent[-1][0][-1]
    assert last_sent == UserText(text=FINAL_INSTRUCTION)
    assert all(
        not (isinstance(t, UserText) and t.text == FINAL_INSTRUCTION)
        for t in result.history
    )
    assert [t.kind for t in result.history] == [
        "user",
        "assistant",
        "tool_results",
        "assistant",
    ]


def test_empty_forced_final_answer_still_raises():
    generate = scripted(
        AssistantTurn(tool_calls=[call("add", "c1", a=1, b=1)]), AssistantTurn()
    )
    with pytest.raises(ToolLoopError, match=r"no answer .*\(max_steps\)") as info:
        run_with_tools(QUESTION, [], HANDLERS, generate=generate, max_steps=1)

    assert [t.kind for t in info.value.history] == ["user", "assistant", "tool_results"]
    assert len(info.value.rounds) == 2


def test_rounds_and_totals_include_the_forced_final_call():
    generate = scripted(
        AssistantTurn(tool_calls=[call("add", "c1", a=1, b=1)]),
        AssistantTurn(text="2."),
    )
    result = run_with_tools(QUESTION, [], HANDLERS, generate=generate, max_steps=1)

    assert [r.latency_ms for r in result.rounds] == [1, 2]
    result.rounds[0].input_tokens, result.rounds[1].output_tokens = 10, 7
    assert result.total_tokens == 17


def test_tool_calls_in_the_forced_reply_are_dropped():
    generate = scripted(
        AssistantTurn(tool_calls=[call("add", "c1", a=1, b=1)]),
        AssistantTurn(text="2.", tool_calls=[call("add", "c2", a=5, b=5)]),
    )
    result = run_with_tools(QUESTION, [], HANDLERS, generate=generate, max_steps=1)

    assert result.history[-1] == AssistantTurn(text="2.")
