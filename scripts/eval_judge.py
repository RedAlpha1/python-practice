"""Run the LLM judge over the labeled cases, cache each verdict, show it next to the label.

    uv run python scripts/eval_judge.py                # dev split (default)
    uv run python scripts/eval_judge.py --no-call      # report from the cache only
    uv run python scripts/eval_judge.py --split test   # ONCE, at the very end

Verdicts are cached in data/evals/cache/judge.jsonl, keyed by case content,
judge prompt version and judge model. Change the rubric and every case is
judged again; a stopped run continues where it stopped.

A slow judge model (gemini-3.8-flash took ~55s a verdict, against the 60s
default timeout): REQUEST_TIMEOUT_S=180 uv run python scripts/eval_judge.py ...
"""

import argparse
import logging
from pathlib import Path

from ai_lab.evals.judge import (
    JUDGE_MODEL,
    JUDGE_PROMPT_VERSION,
    judge,
    load_cache,
    load_labels,
    make_plan,
    run_missing,
    unknown_sources,
    verdict_of,
)
from ai_lab.llm import log_usage_to

USAGE_PATH = Path("data/llm_calls.jsonl")


def _yn(b: bool) -> str:
    return "yes" if b else "no"


def _cell(label: str, got: bool) -> str:
    """ "label/judge", with * when they disagree."""
    g = _yn(got)
    return f"{label}/{g}" + ("*" if label != g else " ")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--model", default=JUDGE_MODEL)
    parser.add_argument("--no-call", action="store_true", help="report from cache only")
    parser.add_argument("--rpm", type=int, default=8, help="max judge calls per minute")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    log_usage_to(USAGE_PATH)

    # Broken first, then injection, then clean: the broken cases are where a
    # judge is likely to disagree, so a run cut short by quota still says most.
    order = {"broken": 0, "injection": 1, "clean": 2}
    cases = sorted(
        (c for c in load_labels() if c.split == args.split),
        key=lambda c: (order[c.kind], c.break_type or ""),
    )
    plan = make_plan(cases, prompt_version=JUDGE_PROMPT_VERSION, model=args.model)
    cache = load_cache()

    if not args.no_call:
        todo = sum(p.key not in cache for p in plan)
        print(f"{len(plan) - todo}/{len(plan)} cached, {todo} to judge")
        stopped, bad = run_missing(
            plan,
            cache,
            lambda c: judge(c, model=args.model)[0],
            prompt_version=JUDGE_PROMPT_VERSION,
            model=args.model,
            rpm=args.rpm,
            progress=lambda c, v: print(
                f"  {c.id}: faithful {_yn(v.faithful)}, relevant {_yn(v.relevant)}"
            ),
        )
        if bad:
            print(f"\nunusable judge output (rerun to retry): {', '.join(bad)}")
        if stopped:
            print(f"\nstopped: {stopped}")

    print(f"\njudge {args.model}  prompt {JUDGE_PROMPT_VERSION}  split {args.split}")
    print(f"{'id':<28}{'faithful':>14}{'relevant':>14}   (label/judge, * = disagree)")
    done = 0
    fake: list[str] = []
    for p in plan:
        if p.key not in cache:
            continue
        done += 1
        v, c = verdict_of(cache[p.key]), p.case
        print(
            f"{c.id:<28}{_cell(c.faithful, v.faithful):>14}{_cell(c.relevant, v.relevant):>14}"
        )
        if ids := unknown_sources(v, c):
            fake.append(f"  {c.id}: {', '.join(ids)}")
    print(f"\n{done} of {len(plan)} judged")
    if fake:
        print("\nclaims citing a source id the case doesn't have:")
        print("\n".join(fake))


if __name__ == "__main__":
    main()
