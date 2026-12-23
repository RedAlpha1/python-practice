"""Record what run_with_tools() did, round by round, and print it.

Observation only: run_with_tools() is called as it is. A wrapper around `generate`
keeps a reference to the loop's history and every response, so a run that dies
with an LLMError (e.g. a 429) mid-question still shows the rounds it finished.

Model calls are also counted from the usage records every Gemini call emits
(llm.usage.record): the loop's own calls, and the hidden ones a tool makes (e.g.
ask_faq's rewrite and answer calls). Each handler runs inside
call_context(tool=<name>), so a record made inside a tool carries that tag.
Embedding calls and cache hits emit no record, so they are not counted.
"""

import json
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from ai_lab.llm.cost import cost_usd
from ai_lab.llm.schemas import (
    AssistantTurn,
    LLMError,
    LLMResponse,
    ToolResult,
    ToolResultsTurn,
    ToolSpec,
    Turn,
    UserText,
)
from ai_lab.llm.tools import (
    GenerateFn,
    Handler,
    ToolLoopError,
    run_with_tools,
)
from ai_lab.llm.usage import call_context, usage_logger

RESULT_CHARS = 600  # a FAQ passage is long; the trace shows enough to judge it


@dataclass
class Round:
    response: LLMResponse
    turn: AssistantTurn | None  # None: the model sent an empty reply
    results: list[ToolResult] = field(default_factory=list)


@dataclass
class Trace:
    label: str
    question: str
    rounds: list[Round]
    final: str | None  # the answer, or None if the run did not finish
    error: str | None = None
    rate_limited: bool = False  # a 429 from the model or from a tool's API call
    stop_reason: str | None = None  # from ToolRunResult; None if the run failed
    repeats: int = 0  # repeated calls the loop refused to run
    # Usage records emitted while this question ran, in order. A record with a
    # "tool" key was made inside that tool; the rest are the loop's own calls.
    calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def loop_calls(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if "tool" not in c]

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if "tool" in c]

    @property
    def tokens(self) -> tuple[int, int, int]:
        r = [x.response for x in self.rounds]
        return (
            sum(x.input_tokens for x in r),
            sum(x.output_tokens for x in r),
            sum(x.thinking_tokens for x in r),
        )

    def cost(self) -> float | None:
        costs = [cost_usd(x.response) for x in self.rounds]
        if any(c is None for c in costs):
            return None
        return sum(c for c in costs if c is not None)


class Recorder:
    """Wraps `generate`; sees the history the loop passes and every response."""

    def __init__(self, generate: GenerateFn) -> None:
        self._generate = generate
        self.history: list[Turn] = []
        self.responses: list[LLMResponse] = []

    def __call__(
        self, turns: list[Turn], tools: list[ToolSpec]
    ) -> tuple[AssistantTurn, LLMResponse]:
        self.history = turns  # the loop's own list: it grows after we return
        turn, response = self._generate(turns, tools)
        self.responses.append(response)
        return turn, response


def call_tokens(calls: list[dict[str, Any]]) -> int:
    """Input + output + thinking tokens over usage records."""
    return sum(
        c.get("input_tokens", 0)
        + c.get("output_tokens", 0)
        + c.get("thinking_tokens", 0)
        for c in calls
    )


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.records: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        fields = getattr(record, "llm", None)
        if fields is not None:
            self.records.append(dict(fields))


@contextmanager
def capture_usage() -> Iterator[list[dict[str, Any]]]:
    """Collect the usage records emitted inside the block (any file handler
    attached with log_usage_to still gets them too)."""
    handler = _Collect()
    old_level = usage_logger.level
    usage_logger.addHandler(handler)
    if not usage_logger.isEnabledFor(logging.INFO):
        usage_logger.setLevel(logging.INFO)
    try:
        yield handler.records
    finally:
        usage_logger.removeHandler(handler)
        usage_logger.setLevel(old_level)


def is_429(error: BaseException) -> bool:
    """A 429 LLMError, or one wrapped as a cause (rag.answer raises
    RagUnavailable from the LLMError)."""
    seen: BaseException | None = error
    visited: set[int] = set()  # a chain can, rarely, loop back on itself
    while seen is not None and id(seen) not in visited:
        if isinstance(seen, LLMError) and seen.status == 429:
            return True
        visited.add(id(seen))
        seen = seen.__cause__ or seen.__context__
    return False


def instrument(
    handlers: dict[str, Handler], seen_429: list[BaseException]
) -> dict[str, Handler]:
    """Same handlers, each run inside call_context(tool=name), so its hidden model
    calls are tagged; a 429 raised inside one is noted in `seen_429` before
    run_tool turns it into an error result for the model."""

    def wrap(name: str, fn: Handler) -> Handler:
        def wrapped(**kwargs: object) -> object:
            try:
                with call_context(tool=name):
                    return fn(**kwargs)
            except Exception as e:
                if is_429(e):
                    seen_429.append(e)
                raise

        return wrapped

    return {name: wrap(name, fn) for name, fn in handlers.items()}


def build_rounds(history: list[Turn], responses: list[LLMResponse]) -> list[Round]:
    """Pair each model response with the assistant turn it produced and the tool
    results that followed. A response with no turn (empty reply) gets turn=None."""
    rounds: list[Round] = []
    i = 0
    for turn in history:
        match turn:
            case AssistantTurn():
                rounds.append(Round(response=responses[i], turn=turn))
                i += 1
            case ToolResultsTurn(results=results) if rounds:
                rounds[-1].results = results
            case _:
                pass
    rounds.extend(Round(response=r, turn=None) for r in responses[i:])
    return rounds


def trace_question(
    label: str,
    question: str,
    tools: list[ToolSpec],
    handlers: dict[str, Handler],
    generate: GenerateFn,
    max_steps: int = 5,
    max_repeats: int = 2,
) -> Trace:
    """Run one question through run_with_tools(); never raises for LLM failures."""
    with capture_usage() as calls:
        t = _trace_question(
            label, question, tools, handlers, generate, max_steps, max_repeats
        )
    t.calls = list(calls)
    return t


def _trace_question(
    label: str,
    question: str,
    tools: list[ToolSpec],
    handlers: dict[str, Handler],
    generate: GenerateFn,
    max_steps: int,
    max_repeats: int,
) -> Trace:
    recorder = Recorder(generate)
    tool_429s: list[BaseException] = []
    turns: list[Turn] = [UserText(text=question)]

    def trace(
        history: list[Turn],
        responses: list[LLMResponse],
        *,
        final: str | None = None,
        error: str | None = None,
        model_429: bool = False,
        stop_reason: str | None = None,
    ) -> Trace:
        rounds = build_rounds(history, responses)
        limited = model_429 or bool(tool_429s)
        repeats = sum(
            1
            for r in rounds
            for res in r.results
            if (res.error or "").startswith("repeated call:")
        )
        return Trace(
            label, question, rounds, final, error, limited, stop_reason, repeats
        )

    try:
        result = run_with_tools(
            turns,
            tools,
            instrument(handlers, tool_429s),
            generate=recorder,
            max_steps=max_steps,
            max_repeats=max_repeats,
        )
    except ToolLoopError as e:
        return trace(e.history, e.rounds, error=f"ToolLoopError: {e}")
    except LLMError as e:
        return trace(
            recorder.history,
            recorder.responses,
            error=f"LLMError(status={e.status}): {e}",
            model_429=e.status == 429,
        )
    final = result.history[-1]
    assert isinstance(final, AssistantTurn)
    t = trace(
        result.history, result.rounds, final=final.text, stop_reason=result.stop_reason
    )
    t.repeats = result.repeats  # the loop's own count is the one to report
    return t


def _short(value: object) -> str:
    text = json.dumps(value, ensure_ascii=False)
    if len(text) <= RESULT_CHARS:
        return text
    return f"{text[:RESULT_CHARS]}... ({len(text)} chars)"


def _usd(cost: float | None) -> str:
    return "n/a (unpriced model)" if cost is None else f"${cost:.6f}"


def format_trace(t: Trace) -> str:
    lines = [f"Q{t.label}: {t.question}"]
    forced = t.stop_reason in ("max_steps", "repeats")
    for n, r in enumerate(t.rounds, 1):
        resp = r.response
        tag = " [forced final, no tools]" if forced and n == len(t.rounds) else ""
        lines.append(
            f"  round {n}{tag}: in={resp.input_tokens} out={resp.output_tokens} "
            f"think={resp.thinking_tokens} latency={resp.latency_ms}ms "
            f"finish={resp.finish_reason} cost={_usd(cost_usd(resp))}"
        )
        if r.turn is None:
            lines.append("    (empty reply)")
            continue
        if r.turn.text:
            lines.append(f"    text: {r.turn.text!r}")
        for call in r.turn.tool_calls:
            lines.append(f"    call: {call.name}({_short(call.args)})")
        for res in r.results:
            if res.error is not None:
                lines.append(f"    error  {res.name}: {res.error}")
            else:
                lines.append(f"    result {res.name}: {_short(res.output)}")
    if t.error:
        lines.append(f"  STOPPED: {t.error}")
    if t.rate_limited:
        lines.append("  RATE LIMITED (429)")
    lines.append(f"  final: {t.final!r}" if t.final is not None else "  final: (none)")
    lines.append(f"  stop_reason={t.stop_reason or '(failed)'} repeats={t.repeats}")
    by_tool: dict[str, int] = {}
    for c in t.tool_calls:
        by_tool[c["tool"]] = by_tool.get(c["tool"], 0) + 1
    lines.append(
        f"  usage records: loop calls={len(t.loop_calls)} "
        f"tokens={call_tokens(t.loop_calls)} | in-tool calls={len(t.tool_calls)} "
        f"tokens={call_tokens(t.tool_calls)} {by_tool or ''}".rstrip()
    )
    tin, tout, tthink = t.tokens
    lines.append(
        f"  total: rounds={len(t.rounds)} tokens={tin + tout + tthink} "
        f"(in={tin} out={tout} think={tthink}) cost={_usd(t.cost())}"
    )
    return "\n".join(lines)


SYSTEM = (
    "You are the assistant in a job-application app for gig workers. "
    "Use the tools for every fact about the user's applications and about company "
    "policy (pay, documents, interviews and so on). Never guess: if the tools do not "
    "give the answer, say you don't know. "
    "Reply in the user's language: Hindi, Hinglish or English, as they wrote."
)

QUESTIONS: dict[str, str] = {
    "a": "Hi",
    "b": "Salary kab aati hai?",
    "c": "QuickKart wali job ka kya hua?",
    "d": "QuickKart ka interview kab hai, aur kaun se documents chahiye?",
    "e": "Meri SpeedyBox application ka status kya hai?",
}


def run_all(
    labels: str,
    tools: list[ToolSpec],
    handlers: dict[str, Handler],
    generate: GenerateFn,
    on_trace: Callable[[Trace], None],
    max_steps: int = 5,
) -> list[Trace]:
    """Trace each question in order; stop after the first one that hit a 429."""
    traces: list[Trace] = []
    for label in labels:
        t = trace_question(
            label, QUESTIONS[label], tools, handlers, generate, max_steps=max_steps
        )
        traces.append(t)
        on_trace(t)
        if t.rate_limited:
            break
    return traces
