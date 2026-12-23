"""Tool design: run questions a-g with the v1 or v2 tool set, or report both.

    uv run python scripts/compare_tools.py --version v1
    uv run python scripts/compare_tools.py --version v2 --only b,d
    uv run python scripts/compare_tools.py --report

Results go to data/evals/tools_compare.jsonl, one line per version + question.
Pairs already there are skipped, so a run stopped by a 429 resumes later.
"""

import argparse
from pathlib import Path

from ai_lab.agent_trace import Trace, format_trace
from ai_lab.evals.tools_compare import (
    COMPARE_QUESTIONS,
    RESULTS_PATH,
    load_rows,
    report,
    run,
)
from ai_lab.llm import log_usage_to

USAGE_PATH = Path("data/llm_calls.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=["v1", "v2"])
    parser.add_argument("--only", help="comma-separated letters, e.g. b,d")
    parser.add_argument("--report", action="store_true", help="print v1 vs v2")
    args = parser.parse_args()

    if args.report:
        print(report(load_rows(RESULTS_PATH)))
        return
    if args.version is None:
        parser.error("--version is required unless --report")

    labels = list(COMPARE_QUESTIONS)
    if args.only:
        labels = [x.strip() for x in args.only.split(",") if x.strip()]
        unknown = set(labels) - set(COMPARE_QUESTIONS)
        if unknown:
            parser.error(f"unknown question(s): {sorted(unknown)}")

    log_usage_to(USAGE_PATH)

    def show(t: Trace, saved: bool) -> None:
        print(format_trace(t))
        print(f"  [{'saved' if saved else 'NOT saved: will run again next time'}]\n")

    saved, skipped = run(args.version, labels, on_trace=show)
    if skipped:
        print(f"Already saved, skipped: {','.join(skipped)}")
    print(f"Saved now: {','.join(r.label for r in saved) or '(none)'}")
    left = [x for x in labels if x not in skipped and x not in {r.label for r in saved}]
    if left:
        print(f"Not saved yet (429 or API error): {','.join(left)}")


if __name__ == "__main__":
    main()
