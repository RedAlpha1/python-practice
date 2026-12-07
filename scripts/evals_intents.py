"""Run the intent classifier over the labelled test set and report how it did.

Every result is cached as soon as it arrives, so a run that hits the daily quota
can resume tomorrow without paying again for the cases it already finished.

    uv run python scripts/evals_intents.py               # dev split (default)
    uv run python scripts/evals_intents.py --split test  # held-out score only
    uv run python scripts/evals_intents.py --prompt v1   # an older prompt (default: newest)
    uv run python scripts/evals_intents.py --compare v2 v3 --split all  # paired diff
    uv run python scripts/evals_intents.py --compare v2 v2@512 --split all  # thinking
    uv run python scripts/evals_intents.py --compare v2 v2-ctx --split all --with-context
"""

import argparse
import logging
from collections import Counter

from ai_lab.evals.intents import (
    CACHE_PATH,
    CALLS_PER_DAY,
    CASES_PATH,
    EXAMPLES_PATH,
    MODEL,
    USAGE_PATH,
    VERSIONS,
    CacheEntry,
    Variant,
    append_entry,
    cache_key,
    classify,
    is_correct,
    load_cache,
    load_cases,
    load_examples,
    make_variant,
    parse_spec,
    percentile,
    same_city,
)
from ai_lab.intents import (
    PROMPTS,
    IntentResult,
    LabeledCase,
    build_prompt_v3,
)
from ai_lab.llm import (
    LLMError,
    LLMResponse,
    log_usage_to,
)
from ai_lab.llm.cost import cost_usd


def _spec_arg(spec: str) -> str:
    """argparse type: reject a bad spec with a usage error, keep the string."""
    try:
        parse_spec(spec)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e
    return spec


def run(
    cases: list[LabeledCase],
    cache: dict[str, CacheEntry],
    variant: Variant,
) -> bool:
    """Call the model for every case not yet cached; stop at the first API error.

    Returns True when every case is cached.
    """
    todo = [c for c in cases if cache_key(c, variant) not in cache]
    print(
        f"{variant.name}: {len(cases) - len(todo)}/{len(cases)} cached, "
        f"{len(todo)} to call"
    )
    for case in todo:
        try:
            entry = classify(case, variant)
        except LLMError as e:
            done = sum(cache_key(c, variant) in cache for c in cases)
            if e.status == 429:
                print(f"Quota hit (429): {done}/{len(cases)} done, kal resume karo.")
            else:
                print(f"API error {e.status}: {e}\n{done}/{len(cases)} done.")
            return False
        cache[entry["key"]] = entry
        append_entry(CACHE_PATH, entry)
    return True


def _shown(case: LabeledCase) -> str:
    if case.last_bot_message is None:
        return repr(case.text)
    return f"{case.text!r} (after bot: {case.last_bot_message!r})"


def _answer(entry: CacheEntry) -> str:
    r = entry["result"]
    return f"{r['intent']}/{r['city']}" if r else "bad output"


def _pct(k: int, n: int) -> str:
    return f"{k}/{n} ({k / n:.0%})" if n else "0/0"


def _responses(entries: list[CacheEntry]) -> list[LLMResponse]:
    return [
        LLMResponse.model_validate({**e["usage"], "text": ""})
        for e in entries
        if e.get("usage")
    ]


def report(
    cases: list[LabeledCase],
    cache: dict[str, CacheEntry],
    split: str,
    variant: Variant,
) -> None:
    scored = [(c, cache[k]) for c in cases if (k := cache_key(c, variant)) in cache]
    n = len(scored)
    print(
        f"\n=== Intent eval [{split}], prompt {variant.name}, {MODEL}: "
        f"{n}/{len(cases)} cases ==="
    )
    if not n:
        return

    intent_ok = city_ok = bad_output = 0
    total: Counter[str] = Counter()
    correct: Counter[str] = Counter()
    misses: list[tuple[LabeledCase, IntentResult | None, str]] = []

    for case, entry in scored:
        total[case.intent] += 1
        if entry["result"] is None:
            bad_output += 1
            misses.append((case, None, entry.get("error", "")))
            continue
        got = IntentResult.model_validate(entry["result"])
        intent_hit = got.intent == case.intent
        city_hit = same_city(got.city, case.city)
        intent_ok += intent_hit
        city_ok += city_hit
        correct[case.intent] += intent_hit
        if not (intent_hit and city_hit):
            misses.append((case, got, ""))

    print(f"Intent accuracy : {_pct(intent_ok, n)}")
    print(f"City accuracy   : {_pct(city_ok, n)}")
    print(f"Bad output      : {bad_output}")

    print("\nPer intent (correct/total):")
    for intent in sorted(total):
        print(f"  {intent:<20} {_pct(correct[intent], total[intent])}")

    # Reading held-out misses while tuning would fit the prompt to the test set.
    if misses and split != "dev":
        print(f"\nMisses: {len(misses)} (hidden: held-out cases; tune on --split dev)")
    elif misses:
        print(f"\nMisses ({len(misses)}):")
        for case, got, error in misses:
            expected = f"{case.intent}/{case.city}"
            actual = f"{got.intent}/{got.city}" if got else f"bad output: {error}"
            print(f"  #{case.id} {_shown(case)}")
            print(f"      expected {expected}, got {actual}")
            if case.note:
                print(f"      note: {case.note}")

    responses = _responses([e for _, e in scored])
    tokens_in = sum(r.input_tokens for r in responses)
    tokens_out = sum(r.output_tokens + r.thinking_tokens for r in responses)
    costs = [cost_usd(r) for r in responses]
    cost = (
        f"${sum(c for c in costs if c is not None):.4f}"
        if all(c is not None for c in costs)
        else "unknown (model not in price table)"
    )
    print(
        f"\nUsage: {len(responses)} calls, {tokens_in} in / {tokens_out} out "
        f"tokens, cost {cost}"
    )
    if n < len(cases):
        print(f"{len(cases) - n} cases still pending: run again to resume.")


def compare_split(
    split: str,
    pairs: list[tuple[LabeledCase, CacheEntry, CacheEntry]],
    old: str,
    new: str,
) -> None:
    """Case-by-case diff: a flat total can hide 2 fixed + 2 broken."""
    fixed = [
        (c, a, b) for c, a, b in pairs if not is_correct(c, a) and is_correct(c, b)
    ]
    broken = [
        (c, a, b) for c, a, b in pairs if is_correct(c, a) and not is_correct(c, b)
    ]
    old_ok = sum(is_correct(c, a) for c, a, _ in pairs)
    new_ok = sum(is_correct(c, b) for c, _, b in pairs)
    print(f"\n{old} -> {new} on {split} ({len(pairs)}):")
    print(
        f"  total  : {old} {_pct(old_ok, len(pairs))} -> {new} {_pct(new_ok, len(pairs))}"
    )
    for label, rows, what in (
        ("fixed", fixed, f"{old} wrong, {new} right"),
        ("broken", broken, f"{old} right, {new} wrong"),
    ):
        print(f"  {label:<7}: {len(rows):<3} ({what})")
        if split != "dev":  # held out: counts only, never which cases
            continue
        for c, a, b in rows:
            print(
                f"      #{c.id} {_shown(c)}: expected {c.intent}/{c.city}, "
                f"{old} {_answer(a)}, {new} {_answer(b)}"
            )
    print(f"  same   : {len(pairs) - len(fixed) - len(broken)}")


def compare_cost(entries: dict[str, list[CacheEntry]]) -> None:
    """Average tokens, cost and latency per call; cost projected to CALLS_PER_DAY."""
    print(f"\nPer call (avg, {MODEL} paid-tier, no prompt caching):")
    per_day: dict[str, float | None] = {}
    for name, rows in entries.items():
        responses = _responses(rows)
        if not responses:
            print(f"  {name}: no usage recorded")
            continue
        n = len(responses)
        avg_in = sum(r.input_tokens for r in responses) / n
        avg_out = sum(r.output_tokens for r in responses) / n
        avg_think = sum(r.thinking_tokens for r in responses) / n
        costs = [cost_usd(r) for r in responses]
        known = None not in costs
        avg_cost = sum(c for c in costs if c is not None) / n if known else None
        per_day[name] = avg_cost * CALLS_PER_DAY if avg_cost is not None else None
        cost_txt = f"${avg_cost:.6f}" if avg_cost is not None else "unknown price"
        latencies = [r.latency_ms for r in responses]
        print(
            f"  {name:<8}: {avg_in:6.1f} in / {avg_out:5.1f} out / "
            f"{avg_think:6.1f} thinking tokens, {cost_txt}, latency "
            f"p50 {percentile(latencies, 50)}ms p95 {percentile(latencies, 95)}ms"
        )
    names = list(entries)
    a, b = (per_day.get(v) for v in names[:2]) if len(names) == 2 else (None, None)
    if a is not None and b is not None:
        print(
            f"  at {CALLS_PER_DAY:,} calls/day: {names[0]} ${a:,.2f}/day, "
            f"{names[1]} ${b:,.2f}/day ({b / a:.1f}x, "
            f"{'+' if b >= a else '-'}${abs(b - a) * 30:,.0f}/month)"
        )


def compare(
    cases: list[LabeledCase],
    cache: dict[str, CacheEntry],
    old: Variant,
    new: Variant,
) -> None:
    """Pair each case's old and new answers; only cases cached for both count."""
    pairs = [
        (c, cache[ka], cache[kb])
        for c in cases
        if (ka := cache_key(c, old)) in cache and (kb := cache_key(c, new)) in cache
    ]
    print(
        f"\n=== Paired compare {old.name} -> {new.name}, {MODEL}: "
        f"{len(pairs)}/{len(cases)} ==="
    )
    for split in ("dev", "test"):
        split_pairs = [p for p in pairs if p[0].split == split]
        if split_pairs:
            compare_split(split, split_pairs, old.name, new.name)
    compare_cost(
        {old.name: [a for _, a, _ in pairs], new.name: [b for _, _, b in pairs]}
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the intent eval.")
    spec_help = "prompt version, optionally @<thinking budget> or @auto: v2, v2@512"
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument(
        "--prompt", type=_spec_arg, default=VERSIONS[-1], help=spec_help
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        type=_spec_arg,
        metavar=("OLD", "NEW"),
        help=f"run both and diff them case by case; each is a {spec_help}",
    )
    parser.add_argument(
        "--with-context",
        action="store_true",
        help="only cases that carry a last_bot_message",
    )
    args = parser.parse_args()

    logging.basicConfig(format="%(levelname)s %(name)s: %(message)s")
    log_usage_to(USAGE_PATH)
    cases = load_cases(CASES_PATH)  # validate the whole file, whatever the split
    # Leak check runs against every split, not just the one being scored.
    prompts = {**PROMPTS, "v3": build_prompt_v3(load_examples(EXAMPLES_PATH, cases))}
    if args.split != "all":
        cases = [c for c in cases if c.split == args.split]
    if args.with_context:
        cases = [c for c in cases if c.last_bot_message is not None]
    cache = load_cache(CACHE_PATH)
    if args.compare:
        old, new = (make_variant(s, prompts) for s in args.compare)
        if run(cases, cache, old):
            run(cases, cache, new)
        compare(cases, cache, old, new)
        return
    variant = make_variant(args.prompt, prompts)
    run(cases, cache, variant)
    report(cases, cache, args.split, variant)


if __name__ == "__main__":
    main()
