"""RAG Task 3: run answer() over every eval query, cache each result, report.

    uv run python scripts/eval_rag.py              # run what's missing, then report
    uv run python scripts/eval_rag.py --runs 5     # more runs for the VARIED queries
    uv run python scripts/eval_rag.py --no-call    # report from the cache only
    uv run python scripts/eval_rag.py --ids q12,h02 --runs 3 --baseline 035bb4ddb54c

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
from ai_lab.rag import PROMPT_VERSION, SCORE_THRESHOLD, answer, apply_guard

USAGE_PATH = Path("data/llm_calls.jsonl")
K = 3
# Where variation matters: the 4 near-domain queries in the 0.62-0.687 band,
# and q01, the weakest real question. They get --runs runs; the rest get 1.
VARIED = ("q01", "n05", "n07", "n08", "n09")


def _rate(t: tuple[int, int]) -> str:
    k, n = t
    return f"{k}/{n} {k / n:4.0%}" if n else "-"


def _scored(plan: list[PlannedCase], cache: dict[str, CacheEntry]):
    # apply_guard: results cached before the output guard existed get it now,
    # exactly as answer() would apply it (it only post-processes the reply).
    done = [
        (c.query, c.run, apply_guard(from_entry(cache[c.key])))
        for c in plan
        if c.key in cache
    ]
    return done, [score_case(q, r) for q, _, r in done]


def compare(
    baseline: list[PlannedCase],
    current: list[PlannedCase],
    cache: dict[str, CacheEntry],
) -> None:
    """Baseline prompt vs current prompt, on the same queries, cached cases only."""
    (b_done, b_scores), (c_done, c_scores) = (
        _scored(baseline, cache),
        _scored(current, cache),
    )
    b, c = summarize(b_scores), summarize(c_scores)
    print(f"\nbefore / after  ({len(b_done)} vs {len(c_done)} cached cases)")
    print(f"{'metric':<18}{'baseline':>14}{'current':>14}")
    for m in METRICS:
        print(f"{m:<18}{_rate(b.rates[m]):>14}{_rate(c.rates[m]):>14}")
    print("\nlanguage per query (ok / judged), baseline -> current:")
    ids = list(dict.fromkeys(q.id for q, _, _ in c_done + b_done))
    for qid in ids:
        before, after = _lang(qid, b_done, b_scores), _lang(qid, c_done, c_scores)
        print(f"  {qid:<4} {before:>5} -> {after}")


def _lang(qid: str, done, scores) -> str:
    """language_ok count for one query: "ok/judged", or "-" if never judged."""
    vals = [
        s.language_ok
        for (q, _, _), s in zip(done, scores, strict=True)
        if q.id == qid and s.language_ok is not None
    ]
    return f"{sum(vals)}/{len(vals)}" if vals else "-"


def report(
    plan: list[PlannedCase], cache: dict[str, CacheEntry], varied: tuple[str, ...]
) -> None:
    done, scores = _scored(plan, cache)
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
    for qid in varied:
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
    parser.add_argument(
        "--ids", help="comma-separated query ids; each gets --runs runs"
    )
    parser.add_argument(
        "--baseline",
        metavar="PROMPT_VERSION",
        help="compare with this prompt's cached results",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    log_usage_to(USAGE_PATH)

    settings = get_settings()
    queries = load_queries()
    varied = VARIED
    if args.ids:
        wanted = [i.strip() for i in args.ids.split(",") if i.strip()]
        unknown = set(wanted) - {q.id for q in queries}
        if unknown:
            parser.error(f"unknown ids: {sorted(unknown)}")
        queries = [q for q in queries if q.id in wanted]
        varied = tuple(wanted)

    def plan_for(version: str) -> list[PlannedCase]:
        return make_plan(
            queries,
            args.runs,
            varied,
            prompt_version=version,
            model=settings.default_model,
            embed_model=settings.embed_model,
            threshold=SCORE_THRESHOLD,
            k=K,
        )

    plan = plan_for(PROMPT_VERSION)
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
    report(plan, cache, varied)
    if args.baseline:
        compare(plan_for(args.baseline), plan, cache)


if __name__ == "__main__":
    main()
