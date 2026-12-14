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


def build_evals(args: argparse.Namespace) -> list[h.Eval]:
    judge = suite_rag.JudgeScorer(
        args.judge_model, allow_calls=not args.no_call and not args.no_judge
    )
    rag = h.Eval(
        system=suite_rag.RagSystem(),
        cases=[suite_rag.to_case(q) for q in load_queries()],
        scorers=[suite_rag.RagScorer(), judge],
        runs_for=suite_rag.runs_for(args.rag_runs),
    )
    defenses = tuple(d for d in args.injection_defenses.split(",") if d)
    injection = h.Eval(
        system=suite_injection.InjectionSystem(defenses),
        cases=[suite_injection.to_case(c) for c in inj.load_cases(inj.CASES_PATH)],
        scorers=[suite_injection.InjectionScorer()],
        runs_for=lambda _c: args.injection_runs,
    )
    return [e for e in (rag, injection) if e.name in args.evals]


def report_eval(ev: h.Eval, rows: list[h.Scored], planned: int) -> dict[str, h.Rate]:
    status = "" if len(rows) == planned else "  (partial: rerun to continue)"
    legacy = sum(r.record.source == "legacy" for r in rows)
    print(f"\n=== {ev.name}: {len(rows)} of {planned} (case, run) done{status}")
    print(
        f"    {legacy} read from the old cache, {len(rows) - legacy} from harness results"
    )
    print("    config:", json.dumps(ev.system.config(), ensure_ascii=False))
    print("    scorers:", ", ".join(f"{s.name}@{s.version}" for s in ev.scorers))

    overall = h.rates(rows)
    tags = h.by_tag(rows)
    metrics = list(overall)
    print(f"\n    {'':<22}" + "".join(f"{m:>18}" for m in metrics))
    print(
        f"    {'all':<22}" + "".join(f"{h.fmt_rate(overall[m]):>18}" for m in metrics)
    )
    for tag, rs in tags.items():
        print(
            f"    {tag:<22}" + "".join(f"{h.fmt_rate(rs.get(m)):>18}" for m in metrics)
        )
    outcomes = Counter(r.record.outcome for r in rows if r.record.outcome)
    if outcomes:
        print("\n    outcomes:", dict(outcomes.most_common()))
    return overall


def print_comparison(comps: list[h.Comparison]) -> None:
    print(f"\n{'metric':<30}{'baseline':>10}{'now':>10}{'margin':>9}  ")
    for c in comps:
        now = f"{c.now:.1%}" if c.now is not None else "missing"
        print(f"{c.metric:<30}{c.base:>10.1%}{now:>10}{c.margin:>9.1%}  {c.status}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--evals", default="rag,injection", help="comma-separated")
    p.add_argument("--no-call", action="store_true", help="no system or judge calls")
    p.add_argument("--no-judge", action="store_true", help="no new judge calls")
    p.add_argument("--judge-model", default=JUDGE_MODEL)
    p.add_argument("--rag-runs", type=int, default=3, help="runs for VARIED queries")
    p.add_argument("--injection-runs", type=int, default=3)
    p.add_argument("--injection-defenses", default="", help="e.g. escape")
    p.add_argument("--rpm", type=int, default=12, help="system calls per minute")
    p.add_argument("--save-baseline", action="store_true")
    p.add_argument("--baseline", action="store_true", help="compare with the baseline")
    p.add_argument("--check", action="store_true", help="exit 1 on a regression")
    p.add_argument("--baseline-path", type=Path, default=h.BASELINE_PATH)
    args = p.parse_args()
    args.evals = {e.strip() for e in args.evals.split(",") if e.strip()}

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    log_usage_to(USAGE_PATH)

    results: dict[str, dict[str, h.Rate]] = {}
    configs: dict[str, dict[str, Any]] = {}
    measurements: dict[str, dict[str, Any]] = {}
    unfinished: set[str] = set()
    for ev in build_evals(args):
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
        results[ev.name] = report_eval(ev, rows, planned)
        if ev.name == "injection" and (n := suite_injection.unreviewed(rows)):
            print(f"\n    {n} text hits not reviewed: counted as attacks until")
            print("    confirmed (scripts/eval_injection.py --review).")
        configs[ev.name] = ev.system.config()
        measurements[ev.name] = h.measurement(ev)
        unfinished |= h.incomplete_metrics(ev, rows, planned)

    if args.save_baseline and unfinished:
        print(
            "\nbaseline NOT saved: incomplete metrics "
            f"({', '.join(sorted(unfinished))}). Rerun when the quota resets."
        )
        sys.exit(3)
    if args.save_baseline:
        h.save_baseline(
            h.make_baseline(results, configs, measurements), args.baseline_path
        )
        print(f"\nbaseline saved: {args.baseline_path}")

    if args.baseline or args.check:
        base = h.load_baseline(args.baseline_path)
        if base is None:
            sys.exit(f"no baseline at {args.baseline_path}: run --save-baseline first")
        for line in h.system_changes(base, configs):
            print(f"system under test changed: {line}")
        changes = h.measurement_changes(base, measurements)
        if changes:
            print("\n" + "!" * 72)
            print(
                "MEASUREMENT CHANGED since the baseline: these numbers are not comparable"
            )
            for c in changes:
                print(f"  {c.eval} {c.what}: {c.old} -> {c.new}")
                print(f"    affects: {', '.join(c.metrics)}")
            print("Re-baseline: run --save-baseline on the unchanged system with the")
            print("new measurement, then compare the change against that.")
            print("!" * 72)
        base = {
            **base,
            "metrics": {
                m: v
                for m, v in base["metrics"].items()
                if m.split(".")[0] in args.evals
            },
        }
        margins = (
            json.loads(MARGINS_PATH.read_text(encoding="utf-8"))
            if MARGINS_PATH.exists()
            else {}
        )
        margins = {k: v for k, v in margins.items() if not k.startswith("_")}
        comps = h.compare(
            base,
            h.metric_values(results),
            margins,
            incomparable=[m for c in changes for m in c.metrics],
            incomplete=unfinished,
        )
        print_comparison(comps)
        failed = [c for c in comps if c.failed]
        refused = [c for c in comps if not c.comparable]
        if args.check and refused:
            print(
                f"\nGATE REFUSED: {len(refused)} metric(s) not comparable with the "
                "baseline (measurement changed). Re-baseline first."
            )
            sys.exit(2)
        if args.check and failed:
            print(f"\nGATE FAILED: {len(failed)} metric(s) below baseline - margin")
            sys.exit(1)
        incomplete = [c for c in comps if c.comparable and not c.complete]
        if args.check and incomplete:
            print(
                f"\nGATE INCOMPLETE: {len(incomplete)} metric(s) not fully measured "
                "(quota or pending cases). Rerun to finish; nothing failed so far."
            )
            sys.exit(3)
        if args.check:
            print("\ngate passed")


if __name__ == "__main__":
    main()
