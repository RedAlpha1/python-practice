"""Provider-neutral tool loop: ask the model, run the tools it asks for, repeat."""

import json
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel
from pydantic_core import PydanticSerializationError, to_jsonable_python

from ai_lab.llm.cost import cost_usd
from ai_lab.llm.gemini import generate_turn
from ai_lab.llm.schemas import (
    AssistantTurn,
    LLMResponse,
    ToolCall,
    ToolResult,
    ToolResultsTurn,
    ToolSpec,
    Turn,
    UserText,
)

GenerateFn = Callable[[list[Turn], list[ToolSpec]], tuple[AssistantTurn, LLMResponse]]
Handler = Callable[..., object]
StopReason = Literal["answered", "max_steps", "repeats"]

# Sent to the model before the forced final answer; never put in the returned history.
FINAL_INSTRUCTION = (
    "Tool step limit reached. Answer the user now using only the tool results "
    "above. If they are not enough, say what you could not find."
)


class ToolLoopError(Exception):
    """The tool loop could not finish with an answer.

    `history` and `rounds` hold what happened before it gave up, so a failed run still
    shows how far it got and what it cost.
    """

    def __init__(
        self, message: str, *, history: list[Turn], rounds: list[LLMResponse]
    ) -> None:
        super().__init__(message)
        self.history = history
        self.rounds = rounds


class ToolRunResult(BaseModel):
    history: list[Turn]
    rounds: list[LLMResponse]  # one per model call, in order, the forced final too
    stop_reason: StopReason = "answered"
    repeats: int = 0  # identical tool calls the loop refused to run again

    @property
    def total_tokens(self) -> int:
        """Input + output + thinking tokens over all rounds."""
        return sum(
            r.input_tokens + r.output_tokens + r.thinking_tokens for r in self.rounds
        )

    def total_cost_usd(self) -> float | None:
        """Cost of the whole question, or None if any round used an unpriced model."""
        costs = [cost_usd(r) for r in self.rounds]
        if any(c is None for c in costs):
            return None
        return sum(c for c in costs if c is not None)


def run_tool(call: ToolCall, handlers: dict[str, Handler]) -> ToolResult:
    """Run one tool call. Failures become an error result the model can read."""

    def failed(message: str) -> ToolResult:
        return ToolResult(call_id=call.id, name=call.name, error=message)

    if call.name not in handlers:
        return failed(f"unknown tool '{call.name}'. Available: {list(handlers)}")
    try:
        output = handlers[call.name](**call.args)
    except Exception as e:  # noqa: BLE001 - any tool failure goes back to the model
        return failed(f"{type(e).__name__}: {e}")
    try:
        # Pydantic models, datetimes, dataclasses... -> plain JSON-safe data
        output = to_jsonable_python(output)
    except (PydanticSerializationError, ValueError, TypeError) as e:
        return failed(f"tool output is not JSON-serializable: {e}")
    return ToolResult(call_id=call.id, name=call.name, output=output)


def _call_key(call: ToolCall) -> tuple[str, str]:
    """Identity of a call: same name and same args (key order ignored)."""
    return call.name, json.dumps(call.args, sort_keys=True, default=str)


def _repeat_error(call: ToolCall, round_no: int) -> ToolResult:
    args = json.dumps(call.args, sort_keys=True, default=str, ensure_ascii=False)
    return ToolResult(
        call_id=call.id,
        name=call.name,
        error=(
            f"repeated call: {call.name}({args}) was already run in round "
            f"{round_no}; its result is above. Use it, try something different, "
            "or answer."
        ),
    )


def run_with_tools(
    turns: list[Turn],
    tools: list[ToolSpec],
    handlers: dict[str, Handler],
    *,
    generate: GenerateFn = generate_turn,
    max_steps: int = 5,
    max_repeats: int = 2,
) -> ToolRunResult:
    """Run the loop; the result has the full history and the usage of every round.

    An identical call (same name and args) is not run twice: the model gets an
    error pointing at the earlier result. After max_steps rounds, or once there
    have been more than max_repeats repeated calls, one last call with no tools
    makes the model answer from what it already has (stop_reason says which).
    """
    history = list(turns)  # copy: never mutate the caller's list
    rounds: list[LLMResponse] = []
    first_run: dict[tuple[str, str], int] = {}  # call key -> round it ran in
    repeats = 0
    stop_reason: StopReason = "max_steps"
    for round_no in range(1, max_steps + 1):
        turn, response = generate(history, tools)
        rounds.append(response)

        # An empty turn must never enter the history: Gemini rejects it next round.
        if not turn.text and not turn.tool_calls:
            raise ToolLoopError(
                f"empty reply, finish_reason={response.finish_reason}",
                history=history,
                rounds=rounds,
            )
        history.append(turn)

        if not turn.tool_calls:
            return ToolRunResult(history=history, rounds=rounds, repeats=repeats)

        results: list[ToolResult] = []
        for call in turn.tool_calls:
            key = _call_key(call)
            if key in first_run:
                repeats += 1
                results.append(_repeat_error(call, first_run[key]))
            else:
                first_run[key] = round_no
                results.append(run_tool(call, handlers))
        history.append(ToolResultsTurn(results=results))

        if repeats > max_repeats:
            stop_reason = "repeats"
            break

    return _forced_answer(history, rounds, generate, stop_reason, repeats)


def _forced_answer(
    history: list[Turn],
    rounds: list[LLMResponse],
    generate: GenerateFn,
    stop_reason: StopReason,
    repeats: int,
) -> ToolRunResult:
    """One more call with no tools. The instruction goes to the model only, so the
    history callers save holds just the real conversation."""
    sent = [*history, UserText(text=FINAL_INSTRUCTION)]
    turn, response = generate(sent, [])
    rounds.append(response)
    if not turn.text:
        raise ToolLoopError(
            f"no answer after the tool loop stopped ({stop_reason}), "
            f"finish_reason={response.finish_reason}",
            history=history,
            rounds=rounds,
        )
    if turn.tool_calls:  # no tools were offered; keep only the text
        turn = AssistantTurn(text=turn.text)
    history.append(turn)
    return ToolRunResult(
        history=history, rounds=rounds, stop_reason=stop_reason, repeats=repeats
    )
