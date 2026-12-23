"""Tool design, v1 vs v2: the same questions through run_with_tools() with each
tool set, one JSONL row per (version, question).

Rows already in the file are skipped, so a run cut short by the free tier's
daily quota resumes the next day where it stopped. A question that hit a 429, or
any other API error, is not saved: it runs again next time.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ai_lab import job_tools, job_tools_v2
from ai_lab.agent_trace import QUESTIONS, SYSTEM, Trace, call_tokens, trace_question
from ai_lab.llm.gemini import generate_turn
from ai_lab.llm.schemas import ToolSpec
from ai_lab.llm.tools import GenerateFn, Handler

RESULTS_PATH = Path("data/evals/tools_compare.jsonl")

Version = Literal["v1", "v2"]

COMPARE_QUESTIONS: dict[str, str] = {
    **QUESTIONS,
    "f": "FreshBox wali application ka kya status hai?",
    "g": "Python seekhne ke liye best course kaun sa hai?",  # off-topic
}

SYSTEM_V2 = (
    SYSTEM + " For FAQ questions, call ask_faq and give the user its answer, "
    "keeping its meaning and language. Don't add facts it doesn't contain."
)


@dataclass(frozen=True)
class ToolSet:
    tools: list[ToolSpec]
    handlers: dict[str, Handler]
    system: str


TOOL_SETS: dict[Version, ToolSet] = {
    "v1": ToolSet(job_tools.TOOLS, job_tools.HANDLERS, SYSTEM),
    "v2": ToolSet(job_tools_v2.TOOLS, job_tools_v2.HANDLERS, SYSTEM_V2),
}


class Row(BaseModel):
    version: Version
    label: str
    question: str
    rounds: int
    loop_calls: int  # model calls made by the loop (usage records)
    tool_calls: int  # model calls made inside tools (usage records)
    loop_tokens: int
    tool_tokens: int
    total_tokens: int
    stop_reason: str | None  # None: the run failed (ToolLoopError)
    repeats: int
    tools_used: list[str]  # tool names in call order
    final: str | None
    error: str | None
    model: str | None
    ts: str


def to_row(version: Version, t: Trace) -> Row:
    loop, inside = t.loop_calls, t.tool_calls
    models = sorted({c["model"] for c in loop if "model" in c})
    return Row(
        version=version,
        label=t.label,
        question=t.question,
        rounds=len(t.rounds),
        loop_calls=len(loop),
        tool_calls=len(inside),
        loop_tokens=call_tokens(loop),
        tool_tokens=call_tokens(inside),
        total_tokens=call_tokens(t.calls),
        stop_reason=t.stop_reason,
        repeats=t.repeats,
        tools_used=[
            c.name for r in t.rounds if r.turn is not None for c in r.turn.tool_calls
        ],
        final=t.final,
        error=t.error,
        model=",".join(models) or None,
        ts=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def load_rows(path: Path = RESULTS_PATH) -> list[Row]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Row.model_validate_json(line) for line in lines if line.strip()]


def append_row(row: Row, path: Path = RESULTS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(row.model_dump_json() + "\n")


def keep(t: Trace) -> bool:
    """Save a finished run or a loop failure; not a 429 or an API error, which
    say nothing about the tools and should run again."""
    if t.rate_limited:
        return False
    return t.error is None or t.error.startswith("ToolLoopError")


TraceFn = Callable[[str, str, list[ToolSpec], dict[str, Handler], GenerateFn], Trace]


def run(
    version: Version,
    labels: list[str],
    *,
    path: Path = RESULTS_PATH,
    trace_fn: TraceFn = trace_question,
    generate: GenerateFn | None = None,
    on_trace: Callable[[Trace, bool], None] = lambda t, saved: None,
) -> tuple[list[Row], list[str]]:
    """Run the labels not yet in `path` for `version`, in order; stop after a 429.

    Returns (rows saved now, labels skipped because they were already saved).
    """
    ts = TOOL_SETS[version]
    gen = generate or functools.partial(generate_turn, system=ts.system)
    done = {r.label for r in load_rows(path) if r.version == version}
    skipped = [x for x in labels if x in done]
    saved: list[Row] = []
    for label in labels:
        if label in done:
            continue
        t = trace_fn(label, COMPARE_QUESTIONS[label], ts.tools, ts.handlers, gen)
        ok = keep(t)
        if ok:
            row = to_row(version, t)
            append_row(row, path)
            saved.append(row)
        on_trace(t, ok)
        if t.rate_limited:
            break
    return saved, skipped


def _cell(r: Row | None) -> list[str]:
    if r is None:
        return ["-"] * 6
    return [
        str(r.rounds),
        str(r.loop_calls),
        str(r.tool_calls),
        str(r.total_tokens),
        r.stop_reason or "failed",
        str(r.repeats),
    ]


def report(rows: list[Row]) -> str:
    """Markdown table: v1 and v2 side by side per question, then totals over the
    questions both versions have (so a half-finished run doesn't skew them)."""
    latest: dict[tuple[str, str], Row] = {}
    for r in rows:  # the last row wins if a pair was ever saved twice
        latest[(r.version, r.label)] = r
    head = ["rounds", "loop calls", "in-tool calls", "tokens", "stop", "repeats"]
    lines = [
        "| q | "
        + " | ".join(f"v1 {h}" for h in head)
        + " | "
        + " | ".join(f"v2 {h}" for h in head)
        + " |",
        "|---" * (1 + 2 * len(head)) + "|",
    ]
    for label in COMPARE_QUESTIONS:
        v1, v2 = latest.get(("v1", label)), latest.get(("v2", label))
        if v1 is None and v2 is None:
            continue
        lines.append(f"| {label} | " + " | ".join(_cell(v1) + _cell(v2)) + " |")

    both = [x for x in COMPARE_QUESTIONS if ("v1", x) in latest and ("v2", x) in latest]
    totals = []
    for v in ("v1", "v2"):
        rs = [latest[(v, x)] for x in both]
        totals += [
            str(sum(r.rounds for r in rs)),
            str(sum(r.loop_calls for r in rs)),
            str(sum(r.tool_calls for r in rs)),
            str(sum(r.total_tokens for r in rs)),
            "",
            str(sum(r.repeats for r in rs)),
        ]
    lines.append(f"| total ({len(both)} q in both) | " + " | ".join(totals) + " |")
    return "\n".join(lines)
