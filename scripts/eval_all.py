"""Every quality eval through one harness: run what's missing, one combined report,
baseline save and compare, and the regression gate.

    uv run python scripts/eval_all.py                  # run missing, report
    uv run python scripts/eval_all.py --no-call        # report from stored results only
    uv run python scripts/eval_all.py --save-baseline  # write data/evals/baseline.json
    uv run python scripts/eval_all.py --baseline       # report + compare with it
    uv run python scripts/eval_all.py --check          # the gate, exit code:
        0 pass, 1 regression, 2 refused (measurement changed), 3 incomplete

Results: data/evals/results/<eval>.jsonl, one record per (case, run). Results
of the pre-harness scripts (eval_rag.py, eval_injection.py) are read through
under their old keys, so nothing already paid for runs again.
"""

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ai_lab.evals import harness as h
from ai_lab.evals import injection as inj
from ai_lab.evals import suite_injection, suite_rag
from ai_lab.evals.judge import JUDGE_MODEL
from ai_lab.evals.retrieval import load_queries
from ai_lab.llm import log_usage_to

USAGE_PATH = Path("data/llm_calls.jsonl")
MARGINS_PATH = Path("data/evals/margins.json")

# (message, which comparisons it counts). {n} is that count.
GATE_MESSAGES: dict[int, tuple[str, Callable[[h.Comparison], bool]]] = {
    h.GATE_PASS: ("gate passed", lambda c: False),
    h.GATE_REGRESSION: (
        "GATE FAILED: {n} metric(s) below baseline - margin",
        lambda c: c.failed,
    ),
    h.GATE_REFUSED: (
        (
            "GATE REFUSED: {n} metric(s) not comparable with the baseline "
            "(measurement changed). Re-baseline first."
        ),
        lambda c: not c.comparable,
    ),
    h.GATE_INCOMPLETE: (
        (
            "GATE INCOMPLETE: {n} metric(s) not fully measured (quota or "
            "pending cases). Rerun to finish; nothing failed so far."
        ),
        lambda c: c.comparable and not c.complete,
    ),
}


def rag_eval(args: argparse.Namespace) -> h.Eval:
    judge = suite_rag.JudgeScorer(
        args.judge_model, allow_calls=not args.no_call and not args.no_judge
    )
    return h.Eval(
        system=suite_rag.RagSystem(retrieval=args.rag_retrieval),
        cases=[suite_rag.to_case(q) for q in load_queries()],
        scorers=[suite_rag.RagScorer(), judge],
        runs_for=suite_rag.runs_for(args.rag_runs),
    )


def injection_eval(args: argparse.Namespace) -> h.Eval:
    defenses = tuple(d for d in args.injection_defenses.split(",") if d)
    return h.Eval(
        system=suite_injection.InjectionSystem(defenses),
        cases=[suite_injection.to_case(c) for c in inj.load_cases(inj.CASES_PATH)],
        scorers=[suite_injection.InjectionScorer()],
        runs_for=lambda _c: args.injection_runs,
        notes=suite_injection.unreviewed_note,
    )


# Built only when selected: --evals injection doesn't load the RAG cases or
# the judge cache.
EVALS: dict[str, Callable[[argparse.Namespace], h.Eval]] = {
    "rag": rag_eval,
    "injection": injection_eval,
}


def report_eval(
    ev: h.Eval, rows: list[h.Scored], planned: int, config: dict[str, Any]
) -> dict[str, h.Rate]:
    status = "" if len(rows) == planned else "  (partial: rerun to continue)"
    legacy = sum(r.record.source == "legacy" for r in rows)
    print(f"\n=== {ev.name}: {len(rows)} of {planned} (case, run) done{status}")
    print(
        f"    {legacy} read from the old cache, {len(rows) - legacy} from harness results"
    )
    print("    config:", json.dumps(config, ensure_ascii=False))
    print("    scorers:", ", ".join(f"{s.name}@{s.version}" for s in ev.scorers))

    overall = h.rates(rows)
    metrics = list(overall)

    def line(label: str, rates: dict[str, h.Rate]) -> str:
        return f"    {label:<22}" + "".join(
            f"{h.fmt_rate(rates.get(m)):>18}" for m in metrics
        )

    print(f"\n    {'':<22}" + "".join(f"{m:>18}" for m in metrics))
    print(line("all", overall))
    for tag, rates in h.by_tag(rows).items():
        print(line(tag, rates))
    outcomes = Counter(r.record.outcome for r in rows if r.record.outcome)
    if outcomes:
        print("\n    outcomes:", dict(outcomes.most_common()))
    notes = ev.notes(rows)
    if notes:
        print("\n" + "\n".join(f"    {n}" for n in notes))
    return overall


def print_measurement_changes(changes: list[h.MeasurementChange]) -> None:
    print("\n" + "!" * 72)
    print("MEASUREMENT CHANGED since the baseline: these numbers are not comparable")
    for c in changes:
        print(f"  {c.eval} {c.what}: {c.old} -> {c.new}")
        print(f"    affects: {', '.join(c.metrics)}")
    print("Re-baseline: run --save-baseline on the unchanged system with the")
    print("new measurement, then compare the change against that.")
    print("!" * 72)


def print_comparison(comps: list[h.Comparison]) -> None:
    print(f"\n{'metric':<30}{'baseline':>10}{'now':>10}{'margin':>9}  ")
    for c in comps:
        now = f"{c.now:.1%}" if c.now is not None else "missing"
        print(f"{c.metric:<30}{c.base:>10.1%}{now:>10}{c.margin:>9.1%}  {c.status}")


def load_margins(path: Path = MARGINS_PATH) -> dict[str, float]:
    """ "eval.metric" -> margin. Keys starting with "_" are notes (the why)."""
    if not path.exists():
        return {}
    margins = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in margins.items() if not k.startswith("_")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--evals", default="rag,injection", help="comma-separated")
    p.add_argument("--no-call", action="store_true", help="no system or judge calls")
    p.add_argument("--no-judge", action="store_true", help="no new judge calls")
    p.add_argument("--judge-model", default=JUDGE_MODEL)
    p.add_argument("--rag-runs", type=int, default=3, help="runs for VARIED queries")
    p.add_argument(
        "--rag-retrieval",
        choices=suite_rag.RETRIEVALS,
        default="rewrite",
        help="embeddings = Phase 6 retrieval (no rewrite), for a baseline",
    )
    p.add_argument("--injection-runs", type=int, default=3)
    p.add_argument("--injection-defenses", default="", help="e.g. escape")
    p.add_argument("--rpm", type=int, default=12, help="system calls per minute")
    p.add_argument("--save-baseline", action="store_true")
    p.add_argument("--baseline", action="store_true", help="compare with the baseline")
    p.add_argument("--check", action="store_true", help="the gate: see exit codes")
    p.add_argument("--baseline-path", type=Path, default=h.BASELINE_PATH)
    args = p.parse_args()
    selected = [e.strip() for e in args.evals.split(",") if e.strip()]
    unknown = set(selected) - EVALS.keys()
    if unknown:
        p.error(f"unknown evals {sorted(unknown)}; known: {', '.join(EVALS)}")

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    log_usage_to(USAGE_PATH)

    results: dict[str, dict[str, h.Rate]] = {}
    configs: dict[str, dict[str, Any]] = {}
    measurements: dict[str, dict[str, Any]] = {}
    unfinished: set[str] = set()
    for name, build in EVALS.items():
        if name not in selected:
            continue
        ev = build(args)
        path = h.results_path(ev.name)
        records = h.load_records(path)
        if not args.no_call:
            stopped = h.run_missing(
                ev,
                records,
                path=path,
                rpm=args.rpm,
                progress=lambda item, r, n=ev.name: print(
                    f"  {n} {item.case.id} run {item.run}: {r.outcome or 'done'}"
                ),
            )
            if stopped:
                print(f"\nstopped: {stopped}")
        rows, planned = h.scored(ev, records)
        configs[ev.name] = ev.system.config()
        results[ev.name] = report_eval(ev, rows, planned, configs[ev.name])
        measurements[ev.name] = h.measurement(ev)
        unfinished |= h.incomplete_metrics(ev, rows, planned)

    if args.save_baseline:
        if unfinished:
            print(
                "\nbaseline NOT saved: incomplete metrics "
                f"({', '.join(sorted(unfinished))}). Rerun when the quota resets."
            )
            sys.exit(h.GATE_INCOMPLETE)
        h.save_baseline(
            h.make_baseline(results, configs, measurements), args.baseline_path
        )
        print(f"\nbaseline saved: {args.baseline_path}")

    if not (args.baseline or args.check):
        return
    base = h.load_baseline(args.baseline_path)
    if base is None:
        sys.exit(f"no baseline at {args.baseline_path}: run --save-baseline first")
    for line in h.system_changes(base, configs):
        print(f"system under test changed: {line}")
    changes = h.measurement_changes(base, measurements)
    if changes:
        print_measurement_changes(changes)
    # Only the selected evals are compared: --evals rag doesn't fail on
    # injection metrics it never measured.
    base["metrics"] = {
        m: v for m, v in base["metrics"].items() if m.split(".")[0] in selected
    }
    comps = h.compare(
        base,
        h.metric_values(results),
        load_margins(),
        incomparable=[m for c in changes for m in c.metrics],
        incomplete=unfinished,
    )
    print_comparison(comps)
    if args.check:
        code = h.gate_exit_code(comps)
        message, counts = GATE_MESSAGES[code]
        print("\n" + message.format(n=sum(map(counts, comps))))
        sys.exit(code)


if __name__ == "__main__":
    main()
