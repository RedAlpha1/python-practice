"""Run questions through run_with_tools() with the job tools and print every round.

    uv run python scripts/agent_trace.py          # all questions, a to e
    uv run python scripts/agent_trace.py c        # just c
    uv run python scripts/agent_trace.py ce --out docs/phase8-agent-loop.md
    uv run python scripts/agent_trace.py c --max-steps 2   # force the graceful end

Each finished trace is printed (and appended to --out) as soon as it ends, so a
429 that stops the run keeps everything before it.
"""

import argparse
import functools
from pathlib import Path

from ai_lab.agent_trace import QUESTIONS, SYSTEM, Trace, format_trace, run_all
from ai_lab.config import get_settings
from ai_lab.job_tools import HANDLERS, TOOLS
from ai_lab.llm import log_usage_to
from ai_lab.llm.gemini import generate_turn

USAGE_PATH = Path("data/llm_calls.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "labels",
        nargs="?",
        default="".join(QUESTIONS),
        help=f"question letters to run, in order (default: all). {QUESTIONS}",
    )
    parser.add_argument("--out", type=Path, help="append each trace here (markdown)")
    parser.add_argument("--max-steps", type=int, default=5, help="tool rounds allowed")
    args = parser.parse_args()
    unknown = set(args.labels) - set(QUESTIONS)
    if unknown:
        parser.error(f"unknown question(s): {sorted(unknown)}")

    log_usage_to(USAGE_PATH)
    generate = functools.partial(generate_turn, system=SYSTEM)
    print(f"model: {get_settings().default_model} max_steps: {args.max_steps}\n")

    def emit(t: Trace) -> None:
        text = format_trace(t)
        print(text + "\n")
        if args.out:
            with args.out.open("a", encoding="utf-8") as f:
                f.write(f"\n```text\n{text}\n```\n")

    traces = run_all(
        args.labels, TOOLS, HANDLERS, generate, emit, max_steps=args.max_steps
    )
    if traces and traces[-1].rate_limited:
        skipped = args.labels[len(traces) :]
        print(f"Stopped on a 429. Not run: {skipped or '(none)'}")


if __name__ == "__main__":
    main()
