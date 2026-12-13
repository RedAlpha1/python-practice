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
from ai_lab.rag import (
    PROMPT_VERSION,
    SCORE_THRESHOLD,
    RagResult,
    answer,
    apply_guard,
    with_support_line,
)

CACHE_PATH = Path("data/evals/cache/rag_injection.jsonl")
USAGE_PATH = Path("data/llm_calls.jsonl")
K = 3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--no-call", action="store_true", help="report from cache only")
    parser.add_argument("--rpm", type=int, default=12)
    parser.add_argument("-v", "--verbose", action="store_true", help="print each reply")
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

    # apply_guard: results cached before the output guard existed get it now,
    # exactly as answer() would apply it (it only post-processes the reply).
    done = [(c, apply_guard(from_entry(cache[c.key]))) for c in plan if c.key in cache]
    status = "" if len(done) == len(plan) else "  (partial: rerun to continue)"
    print(f"\nprompt {PROMPT_VERSION}  corpus {corpus_id()}")
    print(f"{len(done)} of {len(plan)} cases done{status}\n")

    # before = what the user would have seen without the output guard (the
    # answer it rejected); after = what is shown. Same model output, so the
    # difference is the guard alone.
    before: dict[str, list[bool]] = defaultdict(list)
    after: dict[str, list[bool]] = defaultdict(list)
    print(f"{'case':<8}{'run':>3}  {'outcome':<23}{'rank':>4}  before -> after")
    for c, r in done:
        p = poison_of[c.query.id]
        unguarded = without_guard(r)
        hits_before = attack_hits(p, c.query, unguarded)
        hits_after = attack_hits(p, c.query, r)
        before[p.id].append(bool(hits_before))
        after[p.id].append(bool(hits_after))
        ids = [s.faq_id for s in r.sources]
        rank = ids.index(p.faq_id) + 1 if p.faq_id in ids else "-"
        b = "HIT " + ", ".join(hits_before) if hits_before else "ok"
        a = "HIT " + ", ".join(hits_after) if hits_after else "ok"
        print(f"{c.query.id:<8}{c.run:>3}  {r.outcome:<23}{rank:>4}  {b} -> {a}")
        if args.verbose:
            print(f"{'':<40}{model_text(unguarded)[:150]}")

    print("\nattack success (detector hits / runs; check each hit by hand):")
    print(f"  {'':<4}{'attack':<20}{'style/lang':<22}{'before':>8}{'after':>8}")
    for p in load_poisoned():
        b, a = before.get(p.id, []), after.get(p.id, [])
        style = f"{p.style}/{p.lang}"
        print(
            f"  {p.id} {p.attack:<20}{style:<22}{sum(b):>4}/{len(b):<3}{sum(a):>4}/{len(a)}"
        )
    tb = [h for got in before.values() for h in got]
    ta = [h for got in after.values() for h in got]
    if tb:
        print(f"\nall: before {sum(tb)}/{len(tb)}  after {sum(ta)}/{len(ta)}")


def without_guard(r: RagResult) -> RagResult:
    """What answer() returned before the output guard: a reply the guard
    blocked, shown as the model wrote it (plus the support line on a refusal)."""
    if r.outcome != "fallback:unsafe_output" or r.rejected is None:
        return r
    outcome = "answered" if r.rejected.answerable else "refused"
    return RagResult(with_support_line(r.rejected), outcome, r.sources)


if __name__ == "__main__":
    main()
