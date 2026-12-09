"""RAG Task 3: run answer() over every eval query, cache each result, report.

    uv run python scripts/eval_rag.py              # run what's missing, then report
    uv run python scripts/eval_rag.py --runs 5     # more runs for the VARIED queries
    uv run python scripts/eval_rag.py --no-call    # report from the cache only

Each result is cached as soon as it arrives (data/evals/cache/rag.jsonl), keyed
by query, run, prompt version, model, embed model, threshold and k. A run that
hits the daily quota stops cleanly; rerunning continues where it stopped.
Short 503s and per-minute 429s are retried inside the LLM client first.
"""

import argparse
import logging
from pathlib import Path

from ai_lab.config import get_settings
from ai_lab.evals.rag import (
    METRICS,
    CacheEntry,
    CaseScore,
    PlannedCase,
    from_entry,
    load_cache,
    make_plan,
    run_missing,
    score_case,
    summarize,
)
from ai_lab.evals.retrieval import load_queries
from ai_lab.llm import log_usage_to
from ai_lab.rag import PROMPT_VERSION, SCORE_THRESHOLD, answer

USAGE_PATH = Path("data/llm_calls.jsonl")
K = 3
# Where variation matters: the 4 near-domain queries in the 0.62-0.687 band,
# and q01, the weakest real question. They get --runs runs; the rest get 1.
VARIED = ("q01", "n05", "n07", "n08", "n09")


def _rate(t: tuple[int, int]) -> str:
    k, n = t
    return f"{k}/{n} {k / n:4.0%}" if n else "-"


def report(plan: list[PlannedCase], cache: dict[str, CacheEntry]) -> None:
    done = [(c.query, c.run, from_entry(cache[c.key])) for c in plan if c.key in cache]
    scores = [score_case(q, r) for q, _, r in done]
    settings = get_settings()
    print(
        f"\nprompt {PROMPT_VERSION}  model {settings.default_model}  "
        f"threshold {SCORE_THRESHOLD}  k {K}"
    )
    status = "" if len(done) == len(plan) else "  (partial: rerun to continue)"
    print(f"{len(done)} of {len(plan)} cases done{status}")
    if not scores:
        return

    groups: dict[str, list[CaseScore]] = {
        "all": scores,
        "tuned": [s for s in scores if not s.heldout],
        "heldout": [s for s in scores if s.heldout],
    }
    summaries = {name: summarize(g) for name, g in groups.items()}
    print(f"\n{'metric':<18}" + "".join(f"{name:>14}" for name in groups))
    for m in METRICS:
        print(
            f"{m:<18}" + "".join(f"{_rate(s.rates[m]):>14}" for s in summaries.values())
        )
    print(f"{'cases':<18}" + "".join(f"{s.cases:>14}" for s in summaries.values()))

    everything = summaries["all"]
    print("\nfailures by stage:", dict(everything.failures.most_common()) or "none")
    print("outcomes:", dict(everything.outcomes.most_common()))

    print(f"\n{'id':<4} {'run':>3}  {'outcome':<20}{'failure':<10}{'top':>6}  reply")
    for (q, run, r), s in zip(done, scores, strict=True):
        top = max((src.score for src in r.sources), default=0.0)
        reply = r.answer.answer.split(" Madad ke liye")[0][:70]
        tag = "H" if q.heldout else " "
        print(
            f"{q.id:<4}{tag}{run:>3}  {r.outcome:<20}{s.failure or '':<10}{top:>6.3f}  {reply}"
        )

    checks = [
        (q, run, r)
        for (q, run, r), s in zip(done, scores, strict=True)
        if s.needs_manual_check
    ]
    if checks:
        print("\nmanual checks (a string match can't verify these):")
        for q, run, r in checks:
            print(f"  {q.id} run {run}: {q.manual_check}\n    reply: {r.answer.answer}")

    print("\nvariation across runs:")
    for qid in VARIED:
        outs = [r.outcome for q, _, r in done if q.id == qid]
        if outs:
            stable = "stable" if len(set(outs)) == 1 else "VARIES"
            print(f"  {qid}: {', '.join(outs)}  ({stable})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs", type=int, default=3, help=f"runs for {', '.join(VARIED)}"
    )
    parser.add_argument("--no-call", action="store_true", help="report from cache only")
    parser.add_argument(
        "--rpm", type=int, default=12, help="max LLM calls per minute (free tier: 15)"
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    log_usage_to(USAGE_PATH)

    settings = get_settings()
    plan = make_plan(
        load_queries(),
        args.runs,
        VARIED,
        prompt_version=PROMPT_VERSION,
        model=settings.default_model,
        embed_model=settings.embed_model,
        threshold=SCORE_THRESHOLD,
        k=K,
    )
    cache = load_cache()
    if not args.no_call:
        todo = sum(c.key not in cache for c in plan)
        print(f"{len(plan) - todo}/{len(plan)} cached, {todo} to run")
        stopped = run_missing(
            plan,
            cache,
            lambda text: answer(text, k=K),
            prompt_version=PROMPT_VERSION,
            model=settings.default_model,
            rpm=args.rpm,
            progress=lambda c, r: print(f"  {c.query.id} run {c.run}: {r.outcome}"),
        )
        if stopped:
            print(f"\nstopped: {stopped}")
    report(plan, cache)


if __name__ == "__main__":
    main()
