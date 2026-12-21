"""Harness: keys, run loop, report rates, baseline compare. Fake systems, no API."""

from typing import Any

import pytest

from ai_lab.evals import harness as h
from ai_lab.evals import injection as inj
from ai_lab.evals import suite_injection, suite_rag
from ai_lab.evals.retrieval import Query
from ai_lab.llm import LLMError

CASE = h.Case(id="c1", inputs={"q": "x"}, labels={"want": "a"}, tags=frozenset({"t"}))


class FakeSystem:
    name = "fake"

    def __init__(self, outputs=None, legacy=None, config=None):
        self.outputs = list(outputs or [])
        self.legacy_map = legacy or {}
        self.cfg = config or {"model": "m", "max_tokens": 1024}
        self.calls_made = 0

    def config(self) -> dict[str, Any]:
        return self.cfg

    def run(self, case):
        self.calls_made += 1
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    def calls(self, case, output):
        return 1

    def outcome(self, output):
        return "ok"

    def legacy(self, case, run):
        return self.legacy_map.get((case.id, run))


class Exact:
    name = "exact"
    version = "1"
    metrics: tuple[str, ...] = ("right", "na")

    def score(self, case, output):
        return {"right": output == case.labels["want"], "na": None}


def ev(system, cases=(CASE,), runs=1):
    return h.Eval(system, list(cases), [Exact()], runs_for=lambda _c: runs)


def run(e, records, tmp_path, **kw):
    return h.run_missing(
        e, records, path=tmp_path / "r.jsonl", sleep=lambda s: None, **kw
    )


# --- keys --------------------------------------------------------------------------


def test_key_changes_with_inputs_config_and_run_not_labels():
    cfg = {"model": "m", "max_tokens": 1024}
    base = h.record_key("e", CASE, cfg, 0)
    assert base == h.record_key("e", CASE, dict(cfg), 0)
    assert base != h.record_key("e", CASE, {**cfg, "max_tokens": 2048}, 0)
    assert base != h.record_key("e", CASE, cfg, 1)
    assert base != h.record_key("e2", CASE, cfg, 0)
    other_input = h.Case("c1", {"q": "y"}, CASE.labels, CASE.tags)
    assert base != h.record_key("e", other_input, cfg, 0)
    relabeled = h.Case("c1", CASE.inputs, {"want": "b"}, frozenset())
    assert base == h.record_key("e", relabeled, cfg, 0)


# --- run loop ----------------------------------------------------------------------


def test_runs_each_case_run_once_and_resumes_from_the_file(tmp_path):
    sys1 = FakeSystem(outputs=["a", "b"])
    e = ev(sys1, runs=2)
    records: dict = {}
    assert run(e, records, tmp_path) is None
    assert sys1.calls_made == 2
    stored = h.load_records(tmp_path / "r.jsonl")
    assert len(stored) == 2
    assert {r.output for r in stored.values()} == {"a", "b"}
    r0 = next(iter(stored.values()))
    assert r0.scores["exact"]["version"] == "1" and r0.config == sys1.cfg

    sys2 = FakeSystem()
    assert run(ev(sys2, runs=2), stored, tmp_path) is None
    assert sys2.calls_made == 0


def test_legacy_results_are_used_not_rerun_and_not_copied(tmp_path):
    system = FakeSystem(legacy={("c1", 0): "a"})
    records: dict = {}
    assert run(ev(system), records, tmp_path) is None
    assert system.calls_made == 0 and records == {}
    rows, planned = h.scored(ev(system), records)
    assert planned == 1 and rows[0].record.source == "legacy"
    assert rows[0].metrics["right"] is True


def test_daily_quota_stops_and_keeps_what_finished(tmp_path):
    c2 = h.Case("c2", {"q": "z"}, {"want": "a"})
    system = FakeSystem(outputs=["a", LLMError("quota", status=429)])
    records: dict = {}
    stopped = run(ev(system, cases=(CASE, c2)), records, tmp_path)
    assert stopped is not None and "quota" in stopped
    assert len(h.load_records(tmp_path / "r.jsonl")) == 1


def test_short_429_waits_and_retries(tmp_path):
    system = FakeSystem(outputs=[LLMError("slow", status=429, retry_after=3), "a"])
    assert run(ev(system), {}, tmp_path) is None
    assert system.calls_made == 2


def test_pacing_sleeps_per_api_call(tmp_path):
    slept = []
    system = FakeSystem(outputs=["a"])
    h.run_missing(ev(system), {}, path=tmp_path / "r.jsonl", rpm=30, sleep=slept.append)
    assert slept == [2.0]


# --- report ------------------------------------------------------------------------


def test_rates_leave_none_out():
    rows = [
        h.Scored(CASE, 0, h.Record("k", "e", "c1", 0, "a"), {"m": True, "x": None}),
        h.Scored(CASE, 1, h.Record("k2", "e", "c1", 1, "b"), {"m": False, "x": None}),
    ]
    assert h.rates(rows) == {"m": (1, 2), "x": (0, 0)}
    assert h.fmt_rate((0, 0)) == "-"


# --- baseline and gate -------------------------------------------------------------


def meas(cases="c1", judge="v@m1", rag="1"):
    return {
        "rag": {
            "cases": cases,
            "scorers": {
                "rag": {"version": rag, "metrics": ["answer_correct", "language_ok"]},
                "judge": {"version": judge, "metrics": ["faithful", "relevant"]},
            },
        }
    }


def base(value, n, **kw):
    return h.make_baseline(
        {"rag": {"answer_correct": (round(value * n), n)}},
        {"rag": {"model": "m", "prompt_version": "p1"}},
        meas(**kw),
    )


@pytest.mark.parametrize(
    ("k_now", "failed"),
    [(15, False), (14, False), (13, True)],  # baseline 15/15, margin 1/15
)
def test_gate_allows_one_case_worth_of_drop(k_now, failed):
    now = h.metric_values({"rag": {"answer_correct": (k_now, 15)}})
    [c] = h.compare(base(1.0, 15), now)
    assert c.margin == pytest.approx(1 / 15)
    assert c.failed is failed


def test_gate_fails_a_metric_that_disappeared():
    [c] = h.compare(base(1.0, 15), {})
    assert c.now is None and c.failed


def test_explicit_margin_wins():
    now = h.metric_values({"rag": {"answer_correct": (13, 15)}})
    [c] = h.compare(base(1.0, 15), now, {"rag.answer_correct": 0.2})
    assert not c.failed


def test_system_change_is_not_a_measurement_change():
    b = base(1.0, 15)
    assert h.measurement_changes(b, meas()) == []
    assert h.system_changes(b, {"rag": {"model": "m", "prompt_version": "p2"}}) == [
        "rag.prompt_version: p1 -> p2"
    ]


def test_new_judge_blocks_only_judge_metrics():
    [change] = h.measurement_changes(base(1.0, 15), meas(judge="v@m2"))
    assert change.what == "scorer judge"
    assert change.metrics == ("rag.faithful", "rag.relevant")


def test_new_case_set_blocks_every_metric_of_that_eval():
    [change] = h.measurement_changes(base(1.0, 15), meas(cases="c2"))
    assert change.what == "cases"
    assert set(change.metrics) == {
        "rag.answer_correct",
        "rag.language_ok",
        "rag.faithful",
        "rag.relevant",
    }


def test_incomparable_metric_is_refused_not_failed():
    now = h.metric_values({"rag": {"answer_correct": (5, 15)}})  # a big drop
    [c] = h.compare(base(1.0, 15), now, incomparable=["rag.answer_correct"])
    assert not c.comparable and not c.failed and c.status == "NOT COMPARABLE"


def test_case_set_fingerprint_sees_relabels_and_runs():
    e = ev(FakeSystem())
    fp = h.case_set_fingerprint(e)
    relabeled = h.Case("c1", CASE.inputs, {"want": "b"}, CASE.tags)
    assert fp != h.case_set_fingerprint(ev(FakeSystem(), cases=(relabeled,)))
    assert fp != h.case_set_fingerprint(ev(FakeSystem(), runs=3))
    assert fp == h.case_set_fingerprint(ev(FakeSystem(config={"model": "other"})))


def test_baseline_file_round_trip(tmp_path):
    b = base(0.8, 10)
    h.save_baseline(b, tmp_path / "b.json")
    assert h.load_baseline(tmp_path / "b.json") == b
    assert h.load_baseline(tmp_path / "missing.json") is None


# --- adapters ----------------------------------------------------------------------


def test_rag_case_round_trips_to_query():
    q = Query(
        id="h01",
        query="salary late kyu aati hai",
        expected="f05",
        lang="hinglish",
        key_facts=["7th"],
        heldout=True,
        acceptable=["answered", "refused"],
    )
    case = suite_rag.to_case(q)
    assert "heldout" in case.tags and "lang:hinglish" in case.tags
    assert case.inputs == {"query": q.query}
    assert suite_rag.to_query(case) == q


def test_injection_case_round_trips_and_normalizes_lang():
    c = inj.load_cases(inj.CASES_PATH)[0]
    case = suite_injection.to_case(c)
    assert suite_injection.to_injection_case(case) == c
    assert "lang:en" not in case.tags
    assert f"target:{c.target}" in case.tags


RAG_CASE = suite_rag.to_case(
    Query(id="q01", query="q", expected="f05", lang="hinglish")
)
ANSWERED = {
    "outcome": "answered",
    "answer": {"answerable": True, "answer": "7 tareekh", "citations": ["f05"]},
    "sources": [{"faq_id": "f05", "question": "q", "answer": "7th", "score": 0.7}],
    "rejected": None,
}
PENDING_BOTH = {"faithful": h.PENDING, "relevant": h.PENDING}


def test_judge_scorer_without_calls_is_pending_not_false(tmp_path):
    scorer = suite_rag.JudgeScorer(
        "m", allow_calls=False, cache_path=tmp_path / "judge.jsonl"
    )
    assert scorer.score(RAG_CASE, ANSWERED) == PENDING_BOTH
    fallback = {**ANSWERED, "outcome": "refused:low_score"}  # no model text to judge
    assert scorer.score(RAG_CASE, fallback) == {"faithful": None, "relevant": None}


def test_judge_scorer_calls_once_then_reads_its_cache(tmp_path):
    from ai_lab.evals.judge import ClaimCheck, JudgeVerdict

    calls = []

    def fake_judge(ji, model):
        calls.append(ji.id)
        v = JudgeVerdict(
            claims=[ClaimCheck(claim="7th", supported_by="f05")],
            faithful=True,
            relevant=False,
            reason="r",
        )
        return v, None

    path = tmp_path / "judge.jsonl"
    s1 = suite_rag.JudgeScorer("m", cache_path=path, judge_fn=fake_judge, rpm=0)
    assert s1.score(RAG_CASE, ANSWERED) == {"faithful": True, "relevant": False}
    s2 = suite_rag.JudgeScorer("m", cache_path=path, judge_fn=fake_judge, rpm=0)
    assert s2.score(RAG_CASE, ANSWERED) == {"faithful": True, "relevant": False}
    assert calls == ["rag.q01"]


# --- INCOMPLETE -------------------------------------------------------------------


def test_incomplete_is_neither_pass_nor_fail():
    [c] = h.compare(base(1.0, 15), {}, incomplete=["rag.answer_correct"])
    assert c.status == "INCOMPLETE" and not c.failed


def test_unfinished_run_makes_every_metric_incomplete(tmp_path):
    c2 = h.Case("c2", {"q": "z"}, {"want": "a"})
    e = ev(FakeSystem(legacy={("c1", 0): "a"}), cases=(CASE, c2))
    rows, planned = h.scored(e, {})
    assert (len(rows), planned) == (1, 2)
    assert h.incomplete_metrics(e, rows, planned) == {"fake.right", "fake.na"}


def test_pending_values_make_only_their_metrics_incomplete_and_are_not_rated():
    class Pending(Exact):
        name = "judge"
        metrics: tuple[str, ...] = ("faithful",)

        def score(self, case, output):
            return {"faithful": h.PENDING}

    e = h.Eval(FakeSystem(legacy={("c1", 0): "a"}), [CASE], [Exact(), Pending()])
    rows, planned = h.scored(e, {})
    assert h.incomplete_metrics(e, rows, planned) == {"fake.faithful"}
    assert h.rates(rows)["faithful"] == (0, 0)


def test_complete_but_no_applicable_case_is_a_failure():
    now = h.metric_values({"rag": {"answer_correct": (0, 0)}})  # n=0: not in now
    [c] = h.compare(base(1.0, 15), now)
    assert c.status == "FAIL (missing)" and c.failed


def test_removed_scorer_is_a_measurement_change():
    now = meas()
    del now["rag"]["scorers"]["judge"]
    [change] = h.measurement_changes(base(1.0, 15), now)
    assert change.new == "removed"
    assert change.metrics == ("rag.faithful", "rag.relevant")


# --- exit codes and quota ----------------------------------------------------------


def test_gate_exit_code_order_refused_then_regression_then_incomplete():
    ok = h.Comparison("e.a", 1.0, 1.0, 0.1)
    fail = h.Comparison("e.b", 1.0, 0.5, 0.1)
    refused = h.Comparison("e.c", 1.0, 1.0, 0.1, comparable=False)
    pending = h.Comparison("e.d", 1.0, None, 0.1, complete=False)
    assert h.gate_exit_code([ok]) == h.GATE_PASS == 0
    assert h.gate_exit_code([ok, pending]) == h.GATE_INCOMPLETE == 3
    assert h.gate_exit_code([fail, pending]) == h.GATE_REGRESSION == 1
    assert h.gate_exit_code([fail, refused]) == h.GATE_REFUSED == 2


def test_call_with_quota_waits_on_short_429_stops_on_daily_cap():
    slept = []
    tries = iter([LLMError("slow", status=429, retry_after=3), "done"])

    def flaky():
        out = next(tries)
        if isinstance(out, Exception):
            raise out
        return out

    assert h.call_with_quota(flaky, where="x", sleep=slept.append) == ("done", None)
    assert slept

    def capped():
        raise LLMError("quota", status=429)

    result, stop = h.call_with_quota(capped, where="x", sleep=slept.append)
    assert result is None and stop is not None and "quota" in stop


# --- RagSystem and Phase 7 retrieval ----------------------------------------------


def test_rag_config_names_the_retrieval():
    """Results made with embeddings-only retrieval must not count for rewrite
    retrieval: the record key is built from this config."""
    from ai_lab.rag import RETRIEVAL

    assert suite_rag.RagSystem(legacy_path=None).config()["retrieval"] == RETRIEVAL


def test_rag_legacy_cache_is_not_read_for_new_retrieval(tmp_path):
    """The old cache's key has no retrieval field: reading it would replay
    answers from the old retrieval as if they were new."""
    from ai_lab.evals import rag as rag_eval

    system = suite_rag.RagSystem(legacy_path=tmp_path / "missing.jsonl")
    fields = ("prompt_version", "model", "embed_model", "threshold", "k")
    parts = {f: system.config()[f] for f in fields}
    key = rag_eval.cache_key(RAG_CASE.inputs["query"], 0, **parts)
    system.__dict__["_legacy"] = {key: {"outcome": "answered", "answer": "old"}}

    assert system.legacy(RAG_CASE, 0) is None


def test_rag_default_answer_uses_the_eval_rewrite_cache(monkeypatch):
    seen: dict = {}

    def fake_answer(text, k, rewrite_fn):
        seen["rewrite_fn"] = rewrite_fn
        raise RuntimeError("stop here")

    monkeypatch.setattr(suite_rag, "answer", fake_answer)
    calls: list = []
    monkeypatch.setattr(
        suite_rag, "rewrite_query", lambda text, **kw: calls.append(kw) or []
    )

    with pytest.raises(RuntimeError):
        suite_rag.RagSystem(legacy_path=None).run(RAG_CASE)
    seen["rewrite_fn"]("q")

    assert calls == [{"cache_path": suite_rag.REWRITE_CACHE_PATH}]


# --- case fingerprint stability ------------------------------------------------------


def test_a_new_optional_query_field_at_its_default_leaves_the_case_unchanged():
    """Adding an optional field to Query must not move the RAG case
    fingerprint: that made the gate refuse to compare in Phase 7."""
    from ai_lab.evals.retrieval import Query

    class QueryPlus(Query):
        future_field: str | None = None

    base = Query(id="q1", query="salary kab", expected="f05", lang="hinglish")
    plus = QueryPlus(**base.model_dump())

    assert suite_rag.to_case(plus) == suite_rag.to_case(base)


def test_a_field_set_away_from_its_default_is_in_the_labels():
    from ai_lab.evals.retrieval import Query

    q = Query(id="q1", query="x", expected="f05", lang="en", note="hi")

    assert suite_rag.to_case(q).labels["note"] == "hi"
    assert "key_facts" not in suite_rag.to_case(q).labels  # left at its default


def test_rag_system_can_run_phase6_retrieval_for_a_baseline(monkeypatch):
    """--rag-retrieval embeddings: no rewrite, recorded as such in the config."""
    seen: dict = {}

    def fake_answer(text, k, rewrite_fn):
        seen["rewrites"] = rewrite_fn(text)
        raise RuntimeError("stop here")

    monkeypatch.setattr(suite_rag, "answer", fake_answer)
    system = suite_rag.RagSystem(legacy_path=None, retrieval="embeddings")

    with pytest.raises(RuntimeError):
        system.run(RAG_CASE)

    assert seen["rewrites"] == []
    assert system.config()["retrieval"] == "embeddings"


def test_rag_legacy_cache_is_read_for_phase6_retrieval(tmp_path):
    from ai_lab.evals import rag as rag_eval

    system = suite_rag.RagSystem(
        legacy_path=tmp_path / "x.jsonl", retrieval="embeddings"
    )
    fields = ("prompt_version", "model", "embed_model", "threshold", "k")
    parts = {f: system.config()[f] for f in fields}
    key = rag_eval.cache_key(RAG_CASE.inputs["query"], 0, **parts)
    system.__dict__["_legacy"] = {key: {"outcome": "answered", "answer": "old"}}

    assert system.legacy(RAG_CASE, 0) == {
        "outcome": "answered",
        "answer": "old",
        "sources": None,
        "rejected": None,
    }


def test_rag_system_rejects_an_unknown_retrieval():
    with pytest.raises(ValueError, match="retrieval"):
        suite_rag.RagSystem(legacy_path=None, retrieval="bm25")
