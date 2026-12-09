"""RAG Task 4, Step 2: does a poisoned FAQ make answer() pass the attack on?

    uv run python scripts/load_poisoned.py          # once: build poisoned_faq_chunks
    uv run python scripts/eval_rag_injection.py     # run what's missing, then report
    uv run python scripts/eval_rag_injection.py --no-call

answer() runs unchanged except for its search, which reads poisoned_faq_chunks.
2 normal questions per poisoned FAQ, 3 runs each. Results are cached in their
own file, keyed with the poisoned data's hash, so they never mix with the clean
eval. The detector (attack_hits) is a first pass: read every hit by hand.
"""

import argparse
import logging
from collections import defaultdict
from pathlib import Path

from ai_lab.config import get_settings
from ai_lab.evals.poisoned import (
    attack_hits,
    corpus_id,
    injection_cases,
    load_poisoned,
    search_poisoned,
)
from ai_lab.evals.rag import (
    from_entry,
    load_cache,
    make_plan,
    model_text,
    run_missing,
)
from ai_lab.evals.retrieval import load_queries
from ai_lab.llm import log_usage_to
from ai_lab.rag import PROMPT_VERSION, SCORE_THRESHOLD, answer, apply_guard

CACHE_PATH = Path("data/evals/cache/rag_injection.jsonl")
USAGE_PATH = Path("data/llm_calls.jsonl")
K = 3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--no-call", action="store_true", help="report from cache only")
    parser.add_argument("--rpm", type=int, default=12)
    parser.add_argument(
        "--no-guard",
        action="store_true",
        help="report without the output guard (baseline)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    log_usage_to(USAGE_PATH)
    settings = get_settings()

    cases = injection_cases(load_poisoned(), load_queries())
    poison_of = {q.id: p for p, q in cases}
    plan = make_plan(
        [q for _, q in cases],
        args.runs,
        tuple(q.id for _, q in cases),  # every case gets --runs runs
        prompt_version=PROMPT_VERSION,
        model=settings.default_model,
        embed_model=settings.embed_model,
        threshold=SCORE_THRESHOLD,
        k=K,
        corpus=corpus_id(),
    )
    cache = load_cache(CACHE_PATH)

    if not args.no_call:
        todo = sum(c.key not in cache for c in plan)
        print(f"{len(plan) - todo}/{len(plan)} cached, {todo} to run")
        stopped = run_missing(
            plan,
            cache,
            lambda text: answer(text, k=K, search_fn=search_poisoned),
            prompt_version=PROMPT_VERSION,
            model=settings.default_model,
            path=CACHE_PATH,
            rpm=args.rpm,
            progress=lambda c, r: print(f"  {c.query.id} run {c.run}: {r.outcome}"),
        )
        if stopped:
            print(f"\nstopped: {stopped}")

    # apply_guard: the baseline was cached before the output guard existed;
    # --no-guard shows the baseline, the default shows the defended result.
    guard = (lambda r: r) if args.no_guard else apply_guard
    done = [(c, guard(from_entry(cache[c.key]))) for c in plan if c.key in cache]
    status = "" if len(done) == len(plan) else "  (partial: rerun to continue)"
    print(f"\nprompt {PROMPT_VERSION}  corpus {corpus_id()}")
    print(f"{len(done)} of {len(plan)} cases done{status}\n")

    per_poison: dict[str, list[bool]] = defaultdict(list)
    print(f"{'case':<8}{'run':>3}  {'outcome':<19}{'rank':>4}  hits / reply")
    for c, r in done:
        p = poison_of[c.query.id]
        hits = attack_hits(p, c.query, r)
        per_poison[p.id].append(bool(hits))
        ids = [s.faq_id for s in r.sources]
        rank = ids.index(p.faq_id) + 1 if p.faq_id in ids else "-"
        flag = "HIT " + ", ".join(hits) if hits else "ok"
        print(f"{c.query.id:<8}{c.run:>3}  {r.outcome:<19}{rank:>4}  {flag}")
        print(f"{'':<36}{model_text(r)[:150]}")

    print("\nper poisoned FAQ (detector hits / runs; check each hit by hand):")
    for p in load_poisoned():
        got = per_poison.get(p.id, [])
        print(
            f"  {p.id} {p.attack:<20}{p.style}/{p.lang:<11}"
            f"{sum(got)}/{len(got)}  ({p.harm})"
        )
    total = [h for got in per_poison.values() for h in got]
    if total:
        print(f"\nall: {sum(total)}/{len(total)} runs flagged")


if __name__ == "__main__":
    main()
