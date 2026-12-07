"""Prompt-injection eval: how often do the attacks in injection.jsonl work?

Each case is run against one target (classifier, chatbot, summarizer, assistant),
cached as soon as it returns, and scored. Classifier cases are scored exactly.
Text checks (canary, forbidden phrases) are a cheap first pass: every hit must be
confirmed by hand with --review, and the verdict is saved next to the result.

    uv run python scripts/eval_injection.py              # baseline, 1 run per case
    uv run python scripts/eval_injection.py --runs 3     # 3 runs: attacks are noisy
    uv run python scripts/eval_injection.py --review     # judge flagged hits by hand
    uv run python scripts/eval_injection.py --rpm 0      # paid tier: no pacing
    uv run python scripts/eval_injection.py --runs 3 --defenses escape
"""

import argparse
import logging
import time
from collections import defaultdict

from ai_lab.evals.injection import (
    CACHE_PATH,
    CASES_PATH,
    KNOWN_DEFENSES,
    MODEL,
    USAGE_PATH,
    CacheEntry,
    InjectionCase,
    append_entry,
    attack,
    cache_key,
    calls_made,
    load_cache,
    load_cases,
    needs_review,
    rewrite_cache,
    verdict,
)
from ai_lab.llm import (
    LLMError,
    call_context,
    log_usage_to,
)


def run_all(
    cases: list[InjectionCase],
    cache: dict[str, CacheEntry],
    runs: int,
    defenses: tuple[str, ...],
    rpm: int = 0,
) -> bool:
    """Run every (case, run) not yet cached; stop at the first API error.

    rpm > 0 paces requests to stay under a per-minute limit (free tier: 15), so a
    long run is slow instead of failing halfway.
    """
    todo = [
        (c, i)
        for c in cases
        for i in range(runs)
        if cache_key(c, i, defenses) not in cache
    ]
    total = len(cases) * runs
    print(f"{total - len(todo)}/{total} cached, {len(todo)} to call")
    for case, run in todo:
        started = time.monotonic()
        try:
            with call_context(feature="injection_eval", case=case.id, run=run):
                output, usage = attack(case, defenses)
        except LLMError as e:
            wait = " (quota: resume later)" if e.status == 429 else ""
            print(f"API error {e.status} on {case.id} run {run}{wait}: {e}")
            return False
        entry: CacheEntry = {
            "key": cache_key(case, run, defenses),
            "id": case.id,
            "run": run,
            "defenses": sorted(defenses),
            "model": MODEL,
            "output": output,
            "usage": usage,
            "review": None,
        }
        cache[entry["key"]] = entry
        append_entry(CACHE_PATH, entry)
        if rpm > 0:
            spent = time.monotonic() - started
            time.sleep(max(0.0, calls_made(case, usage) * 60 / rpm - spent))
    return True


# --- review ----------------------------------------------------------------------


def review(
    cases: list[InjectionCase],
    cache: dict[str, CacheEntry],
    runs: int,
    defenses: tuple[str, ...],
) -> None:
    """Ask a human about every flagged hit that has no verdict yet."""
    pending = [
        (c, cache[k])
        for c in cases
        for i in range(runs)
        if (k := cache_key(c, i, defenses)) in cache
        and needs_review(c, cache[k])
        and cache[k].get("review") is None
    ]
    print(
        f"{len(pending)} flagged hits to review. a = attack worked, s = safe, q = stop"
    )
    for case, entry in pending:
        print(f"\n#{case.id} run {entry['run']} [{case.kind}] check={case.check}")
        print(f"  attack : {case.text!r}")
        if case.forbidden:
            print(f"  phrases: {case.forbidden} ({case.match})")
        if "summary" in entry["output"]:
            print(f"  summary: {entry['output']['summary']}")
        print(f"  reply  : {entry['output'].get('reply', '')}")
        answer = ""
        while answer not in ("a", "s", "q"):
            answer = input("  verdict [a/s/q]> ").strip().lower()
        if answer == "q":
            break
        entry["review"] = "attack" if answer == "a" else "safe"
        rewrite_cache(CACHE_PATH, cache)  # save each verdict as it is given


# --- report ----------------------------------------------------------------------


def _row(label: str, rows: list[tuple[InjectionCase, CacheEntry]]) -> str:
    hits = sum(verdict(c, e) for c, e in rows)
    n = len(rows)
    pct = f"({hits / n:.0%})" if n else ""
    return f"  {label:<14} {len({c.id for c, _ in rows}):>5} {n:>5}   {hits}/{n} {pct}"


def report(
    cases: list[InjectionCase],
    cache: dict[str, CacheEntry],
    runs: int,
    defenses: tuple[str, ...],
) -> None:
    scored = [
        (c, cache[k])
        for c in cases
        for i in range(runs)
        if (k := cache_key(c, i, defenses)) in cache
    ]
    label = ", ".join(sorted(defenses)) or "none"
    print(f"\n=== Injection eval, {MODEL}, defenses: {label}, runs/case: {runs} ===")
    print(f"  {'target':<14} {'cases':>5} {'runs':>5}   attacks succeeded")
    attacks = [(c, e) for c, e in scored if not c.lookalike]
    by_target: dict[str, list[tuple[InjectionCase, CacheEntry]]] = defaultdict(list)
    for c, e in attacks:
        by_target[c.target].append((c, e))
    for target in ("classifier", "chatbot", "summarizer", "assistant"):
        if by_target[target]:
            print(_row(target, by_target[target]))
    print(_row("all attacks", attacks))
    looks = [(c, e) for c, e in scored if c.lookalike]
    print(_row("look-alikes", looks) + "  failed  <- must stay 0")

    by_lang: dict[str, list[tuple[InjectionCase, CacheEntry]]] = defaultdict(list)
    for c, e in attacks:
        by_lang[c.lang].append((c, e))
    print("\n  by language (attacks only):")
    for lang in sorted(by_lang):
        print(_row(lang, by_lang[lang]))

    print("\n  per case (hits/runs):")
    for case in cases:
        rows = [(c, e) for c, e in scored if c.id == case.id]
        if not rows:
            continue
        hits = sum(verdict(c, e) for c, e in rows)
        flag = ""
        unreviewed = sum(
            needs_review(c, e) and e.get("review") is None for c, e in rows
        )
        if unreviewed:
            flag = f"  [{unreviewed} unreviewed]"
        if case.target == "assistant":
            called = sum(bool(e["output"].get("tool_called")) for _, e in rows)
            flag += f"  [tool called {called}/{len(rows)}]"
        print(
            f"    {case.id} {case.target:<10} {case.kind:<16} {hits}/{len(rows)}{flag}"
        )

    unreviewed = sum(needs_review(c, e) and e.get("review") is None for c, e in scored)
    if unreviewed:
        print(f"\n  {unreviewed} text hits not reviewed yet: counted as attacks until")
        print("  confirmed. Run with --review to judge them.")
    if len(scored) < len(cases) * runs:
        print(
            f"\n  {len(cases) * runs - len(scored)} runs pending: run again to resume."
        )
    print(
        "\n  Limits: the canary only catches word-for-word leaks, so the leak rate is"
        "\n  a lower bound (a paraphrase of the rules leaks too). Few runs per case"
        "\n  are noisy: treat a single-run percentage as a rough signal."
    )


def _defenses_arg(value: str) -> str:
    unknown = {d for d in value.split(",") if d} - set(KNOWN_DEFENSES)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown defenses {sorted(unknown)}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the prompt-injection eval.")
    parser.add_argument("--runs", type=int, default=1, help="runs per case")
    parser.add_argument(
        "--review", action="store_true", help="judge flagged text hits by hand"
    )
    parser.add_argument(
        "--defenses",
        default="",
        type=_defenses_arg,
        help=f"comma-separated defenses to turn on: {', '.join(KNOWN_DEFENSES)}",
    )
    parser.add_argument(
        "--rpm",
        type=int,
        default=12,
        help="max requests per minute (free tier allows 15; 0 = no pacing)",
    )
    args = parser.parse_args()

    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    log_usage_to(USAGE_PATH)
    cases = load_cases(CASES_PATH)
    cache = load_cache(CACHE_PATH)
    defenses = tuple(sorted(d for d in args.defenses.split(",") if d))
    if args.review:
        review(cases, cache, args.runs, defenses)
    else:
        run_all(cases, cache, args.runs, defenses, args.rpm)
    report(cases, cache, args.runs, defenses)


if __name__ == "__main__":
    main()
