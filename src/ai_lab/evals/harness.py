"""One harness for every quality eval: cases, scorers, run loop, records, report, baseline.

An eval is a System (what is being tested), its Cases and its Scorers:

- System.run(case) calls the system and returns its raw output (JSON-able).
- Each Scorer turns (case, output) into {metric: True | False | None | PENDING}.
  Every metric is "higher is better": True is the good outcome. None means the
  metric doesn't apply to this case; PENDING means it applies but has no value
  yet (the judge's daily cap). Both are left out of the rate; PENDING also
  makes the metric INCOMPLETE at the gate.
- One Record per (case, run) is appended to data/evals/results/<eval>.jsonl as
  soon as it exists. The report is rebuilt from records: no new calls.

Record key = case content + the system's config (prompt version, model,
generation settings, threshold, k...) + run number. Change any of them and the
case runs again.

Out of scope: hnsw_bench (performance, not quality).
"""

import json
import logging
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, Protocol

from ai_lab.evals import store
from ai_lab.llm import LLMError

logger = logging.getLogger(__name__)

RESULTS_DIR = Path("data/evals/results")
BASELINE_PATH = Path("data/evals/baseline.json")

PENDING: Final = "pending"
Scores = dict[str, bool | None | Literal["pending"]]


@dataclass(frozen=True)
class Case:
    id: str
    inputs: dict[str, Any]  # what the system sees: question, sources, answer...
    labels: dict[str, Any]  # what a right answer looks like: expected faq, key_facts...
    tags: frozenset[str] = frozenset()  # heldout, hard, lang:hinglish, attack:p02


class Scorer(Protocol):
    name: str
    version: str  # change it when the scoring logic changes
    metrics: tuple[str, ...]  # the keys score() returns

    def score(self, case: Case, output: Any) -> Scores: ...


class System(Protocol):
    """The thing under test. One per eval."""

    name: str

    def config(self) -> dict[str, Any]:
        """Everything that can change the output: prompt version, model,
        generation settings, threshold, k. Goes into every record key."""
        ...

    def run(self, case: Case) -> Any:
        """Call the system once. Raise LLMError on quota or network failure:
        the case stays unrecorded and is retried next time."""
        ...

    def calls(self, case: Case, output: Any) -> int:
        """API requests this output cost, for pacing (0: answered from cache
        or stopped before the LLM)."""
        ...

    def outcome(self, output: Any) -> str | None:
        """A short label for the report ("answered", "refused:low_score")."""
        ...

    def legacy(self, case: Case, run: int) -> Any | None:
        """The output under the eval's pre-harness cache, or None. Read through,
        never copied: results and hand reviews stay where they are."""
        ...


@dataclass(frozen=True)
class Eval:
    system: System
    cases: Sequence[Case]
    scorers: Sequence[Scorer]
    runs_for: Callable[[Case], int] = lambda _case: 1
    # Extra report lines for this eval, e.g. injection's unreviewed hits.
    notes: Callable[[Sequence["Scored"]], list[str]] = lambda _rows: []

    @property
    def name(self) -> str:
        return self.system.name


# --- records ----------------------------------------------------------------------


@dataclass(frozen=True)
class Record:
    key: str
    eval: str
    case_id: str
    run: int
    output: Any
    outcome: str | None = None
    elapsed_ms: float | None = None
    # Written for audit (what the scorers said when the record was made). The
    # report never reads them: it re-scores, so a scorer fix applies to old
    # records too.
    scores: dict[str, dict[str, Any]] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    source: str = "harness"  # or "legacy": read from the old cache, not stored

    def to_json(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "eval": self.eval,
            "case_id": self.case_id,
            "run": self.run,
            "config": self.config,
            "outcome": self.outcome,
            "elapsed_ms": self.elapsed_ms,
            "scores": self.scores,
            "output": self.output,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Record":
        return cls(
            key=d["key"],
            eval=d["eval"],
            case_id=d["case_id"],
            run=d["run"],
            output=d["output"],
            outcome=d.get("outcome"),
            elapsed_ms=d.get("elapsed_ms"),
            scores=d.get("scores", {}),
            config=d.get("config", {}),
        )


def record_key(eval_name: str, case: Case, config: dict[str, Any], run: int) -> str:
    """Case inputs, not labels: relabeling a case re-scores it, it doesn't re-run it."""
    return store.sha256_json(
        {
            "eval": eval_name,
            "case": {"id": case.id, "inputs": case.inputs},
            "config": config,
            "run": run,
        }
    )


def results_path(eval_name: str, results_dir: Path = RESULTS_DIR) -> Path:
    return results_dir / f"{eval_name}.jsonl"


def load_records(path: Path) -> dict[str, Record]:
    return store.load_by_key(path, parse=Record.from_json, key=lambda r: r.key)


def append_record(path: Path, record: Record) -> None:
    store.append_json(path, record.to_json())


# --- plan and run -----------------------------------------------------------------


@dataclass(frozen=True)
class Planned:
    case: Case
    run: int
    key: str


def make_plan(ev: Eval) -> list[Planned]:
    config = ev.system.config()
    return [
        Planned(c, run, record_key(ev.name, c, config, run))
        for c in ev.cases
        for run in range(ev.runs_for(c))
    ]


def score_all(scorers: Iterable[Scorer], case: Case, output: Any) -> dict[str, Any]:
    """{scorer name: {"version": ..., "metrics": {...}}}."""
    return {
        s.name: {"version": s.version, "metrics": s.score(case, output)}
        for s in scorers
    }


def lookup(ev: Eval, item: Planned, records: dict[str, Record]) -> Record | None:
    """The stored record, or one built from the legacy cache, or None."""
    if item.key in records:
        return records[item.key]
    output = ev.system.legacy(item.case, item.run)
    if output is None:
        return None
    return Record(
        key=item.key,
        eval=ev.name,
        case_id=item.case.id,
        run=item.run,
        output=output,
        outcome=ev.system.outcome(output),
        source="legacy",
    )


def call_with_quota[T](
    fn: Callable[[], T],
    *,
    where: str,
    max_wait: float = 120.0,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[T | None, str | None]:
    """(result, None), or (None, why it stopped). The quota rule every eval
    uses: a 429 asking to wait <= max_wait seconds waits and retries (3 times);
    a longer or unknown wait is the daily quota and stops. Any other LLMError
    stops too: the next case would fail the same way."""
    for attempt in range(4):
        try:
            return fn(), None
        except LLMError as e:
            if e.status != 429:
                return None, f"unavailable at {where}: {e}. Rerun later"
            wait = e.retry_after
            if wait is None or wait > max_wait or attempt == 3:
                return None, f"quota hit at {where}: rerun tomorrow"
            logger.warning("rate limited at %s: waiting %.0fs", where, wait + 1)
            sleep(wait + 1)
    raise AssertionError("unreachable: the last attempt always returns")


def run_missing(
    ev: Eval,
    records: dict[str, Record],
    *,
    path: Path,
    rpm: int = 0,
    max_wait: float = 120.0,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[Planned, Record], None] | None = None,
) -> str | None:
    """Run every planned (case, run) with no record and no legacy result.
    Returns None when everything is done, or why it stopped."""
    gap = 60.0 / rpm if rpm > 0 else 0.0
    config = ev.system.config()
    for item in make_plan(ev):
        if lookup(ev, item, records) is not None:
            continue
        started = time.perf_counter()
        output, stopped = call_with_quota(
            lambda item=item: ev.system.run(item.case),
            where=f"{ev.name} {item.case.id} run {item.run}",
            max_wait=max_wait,
            sleep=sleep,
        )
        if stopped:
            return stopped
        record = Record(
            key=item.key,
            eval=ev.name,
            case_id=item.case.id,
            run=item.run,
            output=output,
            outcome=ev.system.outcome(output),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
            scores=score_all(ev.scorers, item.case, output),
            config=config,
        )
        records[item.key] = record
        append_record(path, record)
        if progress:
            progress(item, record)
        if gap:
            sleep(gap * ev.system.calls(item.case, output))
    return None


# --- report -----------------------------------------------------------------------


@dataclass(frozen=True)
class Scored:
    case: Case
    run: int
    record: Record
    metrics: Scores


def scored(ev: Eval, records: dict[str, Record]) -> tuple[list[Scored], int]:
    """Every planned (case, run) that has a result, scored now by the current
    scorers. Returns (scored, planned count)."""
    plan = make_plan(ev)
    out = []
    for item in plan:
        rec = lookup(ev, item, records)
        if rec is None:
            continue
        metrics: Scores = {}
        for s in ev.scorers:
            metrics.update(s.score(item.case, rec.output))
        out.append(Scored(item.case, item.run, rec, metrics))
    return out, len(plan)


def incomplete_metrics(ev: Eval, rows: Sequence[Scored], planned: int) -> set[str]:
    """ "eval.metric" names this run did not fully measure: every metric when
    some planned (case, run) has no result yet, else those with a PENDING value."""
    if len(rows) < planned:
        return {f"{ev.name}.{m}" for s in ev.scorers for m in s.metrics}
    return {
        f"{ev.name}.{m}" for r in rows for m, v in r.metrics.items() if v == PENDING
    }


Rate = tuple[int, int]  # (true, applicable)


def rates(rows: Iterable[Scored]) -> dict[str, Rate]:
    """Each metric over the rows where it has a value: None (doesn't apply) and
    PENDING (no value yet) are left out, not counted as False."""
    acc: dict[str, list[int]] = {}
    for row in rows:
        for metric, value in row.metrics.items():
            k_n = acc.setdefault(metric, [0, 0])
            if value is not None and value != PENDING:
                k_n[0] += value is True
                k_n[1] += 1
    return {m: (k, n) for m, (k, n) in acc.items()}


def fmt_rate(r: Rate | None) -> str:
    if not r or not r[1]:
        return "-"
    k, n = r
    return f"{k}/{n} {k / n:4.0%}"


def by_tag(rows: Sequence[Scored]) -> dict[str, dict[str, Rate]]:
    tags = sorted({t for r in rows for t in r.case.tags})
    return {t: rates(r for r in rows if t in r.case.tags) for t in tags}


# --- baseline ---------------------------------------------------------------------


def metric_values(
    results: dict[str, dict[str, Rate]],
) -> dict[str, dict[str, float | int]]:
    """{eval: {metric: (k, n)}} -> {"eval.metric": {"value", "k", "n"}}."""
    out: dict[str, dict[str, float | int]] = {}
    for ev_name, metrics in results.items():
        for m, (k, n) in metrics.items():
            if n:
                out[f"{ev_name}.{m}"] = {"value": k / n, "k": k, "n": n}
    return out


def case_set_fingerprint(ev: Eval) -> str:
    """Hash of what is measured: every case's id, inputs, labels and tags, and
    how many runs it gets. Add, drop or relabel a case and it changes."""
    return store.sha256_json(
        [
            {
                "id": c.id,
                "inputs": c.inputs,
                "labels": c.labels,
                "tags": sorted(c.tags),
                "runs": ev.runs_for(c),
            }
            for c in sorted(ev.cases, key=lambda c: c.id)
        ]
    )[:12]


def measurement(ev: Eval) -> dict[str, Any]:
    """What decides how an eval is measured, as opposed to what is measured
    (the system). Stored with the baseline."""
    return {
        "cases": case_set_fingerprint(ev),
        "scorers": {
            s.name: {"version": s.version, "metrics": list(s.metrics)}
            for s in ev.scorers
        },
    }


def make_baseline(
    results: dict[str, dict[str, Rate]],
    configs: dict[str, dict[str, Any]],
    measurements: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    return {
        "metrics": metric_values(results),
        "configs": configs,  # the system it came from: for information only
        "measurement": measurements,
    }


@dataclass(frozen=True)
class Comparison:
    metric: str
    base: float
    now: float | None
    margin: float
    # False when the measurement changed (cases, scorer, judge): then the
    # numbers can't be compared, and the gate refuses instead of judging.
    comparable: bool = True
    # False when this run didn't measure everything: cases still pending
    # (quota stop) or values a scorer couldn't get (the judge's daily cap).
    # Not a regression and not a pass: rerun to finish.
    complete: bool = True

    @property
    def status(self) -> str:
        if not self.comparable:
            return "NOT COMPARABLE"
        if not self.complete:
            return "INCOMPLETE"
        # Complete but no applicable case now (e.g. the system stopped
        # answering, so answer_correct applies nowhere): that is a regression,
        # and a gate must not pass because its metric stopped being measured.
        if self.now is None:
            return "FAIL (missing)"
        return "FAIL" if self.now < self.base - self.margin - 1e-9 else "ok"

    @property
    def failed(self) -> bool:
        return self.status.startswith("FAIL")


def one_case_margin(n: int) -> float:
    """Default margin: one case's worth of the baseline's denominator."""
    return 1.0 / n if n else 0.0


def compare(
    baseline: dict[str, Any],
    now: dict[str, dict[str, float | int]],
    margins: dict[str, float] | None = None,
    incomparable: Iterable[str] = (),
    incomplete: Iterable[str] = (),
) -> list[Comparison]:
    """One Comparison per baseline metric. margins: "eval.metric" -> margin;
    missing ones get one case's worth. incomparable: metrics whose
    measurement changed (from measurement_changes)."""
    margins = margins or {}
    blocked = set(incomparable)
    unfinished = set(incomplete)
    out = []
    for metric, base in sorted(baseline["metrics"].items()):
        n = int(base["n"])
        cur = now.get(metric)
        out.append(
            Comparison(
                metric=metric,
                base=float(base["value"]),
                now=float(cur["value"]) if cur else None,
                margin=margins.get(metric, one_case_margin(n)),
                comparable=metric not in blocked,
                complete=metric not in unfinished,
            )
        )
    return out


@dataclass(frozen=True)
class MeasurementChange:
    eval: str
    what: str  # "cases" or "scorer <name>"
    old: str
    new: str
    metrics: tuple[str, ...]  # "eval.metric" names it makes incomparable


def measurement_changes(
    baseline: dict[str, Any], measurements: dict[str, dict[str, Any]]
) -> list[MeasurementChange]:
    """Where the yardstick moved since the baseline. A changed case set makes
    every metric of that eval incomparable; a changed scorer (or judge model,
    which is part of the judge scorer's version) only its own metrics."""
    changes = []
    for ev_name, now in measurements.items():
        old = baseline.get("measurement", {}).get(ev_name)
        if old is None:
            continue  # eval not in the baseline: nothing to compare against
        if old["cases"] != now["cases"]:
            every = sorted(
                {m for s in now["scorers"].values() for m in s["metrics"]}
                | {m for s in old["scorers"].values() for m in s["metrics"]}
            )
            changes.append(
                MeasurementChange(
                    ev_name,
                    "cases",
                    old["cases"],
                    now["cases"],
                    tuple(f"{ev_name}.{m}" for m in every),
                )
            )
        for name in sorted(old["scorers"].keys() | now["scorers"].keys()):
            was, cur = old["scorers"].get(name), now["scorers"].get(name)
            if was is None or (cur is not None and was["version"] == cur["version"]):
                continue  # new scorer (nothing to compare) or unchanged
            metrics = set(was["metrics"]) | set(cur["metrics"] if cur else [])
            changes.append(
                MeasurementChange(
                    ev_name,
                    f"scorer {name}",
                    was["version"],
                    cur["version"] if cur else "removed",
                    tuple(f"{ev_name}.{m}" for m in sorted(metrics)),
                )
            )
    return changes


def system_changes(
    baseline: dict[str, Any], configs: dict[str, dict[str, Any]]
) -> list[str]:
    """What differs in the system under test. Not a warning: a change here is
    what the gate exists to judge. Printed so the report says what changed."""
    out = []
    for ev_name, config in configs.items():
        old = baseline.get("configs", {}).get(ev_name)
        if old is None:
            continue
        for k in sorted(config.keys() | old.keys()):
            if config.get(k) != old.get(k):
                out.append(f"{ev_name}.{k}: {old.get(k)} -> {config.get(k)}")
    return out


# Gate exit codes. A refusal comes first: nothing can be judged against a
# baseline measured differently. A regression comes before INCOMPLETE: it is
# real and actionable even if other metrics are still pending.
GATE_PASS, GATE_REGRESSION, GATE_REFUSED, GATE_INCOMPLETE = 0, 1, 2, 3


def gate_exit_code(comps: Sequence[Comparison]) -> int:
    if any(not c.comparable for c in comps):
        return GATE_REFUSED
    if any(c.failed for c in comps):
        return GATE_REGRESSION
    if any(not c.complete for c in comps):
        return GATE_INCOMPLETE
    return GATE_PASS


def load_baseline(path: Path = BASELINE_PATH) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_baseline(baseline: dict[str, Any], path: Path = BASELINE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(baseline, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
