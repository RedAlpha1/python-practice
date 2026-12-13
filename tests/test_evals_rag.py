"""RAG eval scoring with hand-built RagResults: no API, no database."""

import pytest

import ai_lab.rag as rag_module
from ai_lab.evals.rag import (
    append_entry,
    cache_key,
    detect_language,
    from_entry,
    load_cache,
    make_plan,
    normalize,
    run_missing,
    score_case,
    summarize,
    to_entry,
)
from ai_lab.evals.retrieval import Query
from ai_lab.llm import LLMError
from ai_lab.rag import (
    FALLBACK,
    SUPPORT_LINE,
    RagAnswer,
    RagResult,
    RagUnavailable,
    Source,
)

SALARY_Q = Query(
    id="q01",
    query="paise kab aayenge account mein",
    expected="f05",
    lang="hinglish",
    key_facts=["7th", "7 tareekh"],
)
SUPPORT_Q = Query(
    id="q15",
    query="customer care se baat kaise karu",
    expected="f29",
    lang="hinglish",
    key_facts=["1800-123-4567", "Help"],
)
LOAN_Q = Query(
    id="n05", query="mujhe 50000 ka loan chahiye", expected=None, lang="hinglish"
)


def src(*ids: str) -> tuple[Source, ...]:
    return tuple(Source(faq_id=i, question="q", answer="a", score=0.7) for i in ids)


SALARY_SOURCES = src("f05", "f06")


def result(outcome, text="", citations=(), sources=SALARY_SOURCES) -> RagResult:
    answerable = outcome == "answered"
    answer = RagAnswer(answerable=answerable, answer=text, citations=tuple(citations))
    return RagResult(answer=answer, outcome=outcome, sources=sources)


# --- detect_language -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        pytest.param("सैलरी हर महीने 7 तारीख को आती है।", "devanagari", id="devanagari"),
        pytest.param("Salary 7 तारीख को aati hai", "devanagari", id="mixed-script"),
        pytest.param("Yeh FAQ iske baare mein nahi batata.", "hinglish", id="hinglish"),
        pytest.param(
            "Salary har mahine 7 tareekh ko aati hai.", "hinglish", id="hinglish-2"
        ),
        pytest.param("This FAQ doesn't cover that.", "english", id="english"),
        pytest.param(
            "Go to Settings, then Phone Number.", "english", id="english-ui-words"
        ),
        pytest.param(
            "The bare minimum is 5 MB.", "english", id="english-bare-not-marker"
        ),
    ],
)
def test_detect_language(text, lang):
    assert detect_language(text) == lang


def test_detect_language_known_miss_hinglish_with_only_english_words():
    # Documented limitation: no Hindi marker word, so it reads as English.
    assert detect_language("Settings open, phone number change") == "english"


# --- score_case: answerable queries -----------------------------------------------------


def test_everything_right():
    s = score_case(
        SALARY_Q,
        result("answered", "Salary har mahine 7 tareekh ko aati hai.", ["f05"]),
    )

    assert (s.retrieval_hit, s.decision_correct, s.answer_correct) == (True, True, True)
    assert (s.citation_correct, s.language_ok, s.failure) == (True, True, None)


def test_retrieval_miss_with_wrong_answer_is_a_retrieval_failure():
    # f05 was never retrieved, and the answer is wrong. Blame retrieval: the
    # model never saw the right FAQ, so the answer isn't scored at all.
    s = score_case(
        SALARY_Q,
        result(
            "answered",
            "Salary 15 tareekh ko aati hai.",
            ["f06"],
            sources=src("f06", "f22"),
        ),
    )

    assert s.retrieval_hit is False
    assert s.answer_correct is None
    assert s.citation_correct is None
    assert s.failure == "retrieval"


@pytest.mark.parametrize(
    "outcome",
    ["refused", "refused:low_score", "fallback:citations", "fallback:bad_output"],
)
def test_answerable_but_not_answered_is_a_decision_failure(outcome):
    text = FALLBACK.answer if outcome != "refused" else "FAQ mein nahi hai."
    s = score_case(SALARY_Q, result(outcome, text))

    assert s.retrieval_hit is True
    assert s.decision_correct is False
    assert s.answer_correct is None
    assert s.failure == "decision"


def test_answered_without_a_key_fact_is_an_answer_failure():
    s = score_case(SALARY_Q, result("answered", "Salary jaldi aa jayegi.", ["f05"]))

    assert (s.answer_correct, s.failure) == (False, "answer")


def test_right_answer_wrong_citation_is_a_citation_failure():
    s = score_case(SALARY_Q, result("answered", "7 tareekh ko aati hai.", ["f06"]))

    assert (s.answer_correct, s.citation_correct, s.failure) == (
        True,
        False,
        "citation",
    )


def test_right_answer_in_the_wrong_language_is_a_language_failure():
    s = score_case(SALARY_Q, result("answered", "Salary comes on the 7th.", ["f05"]))

    assert (s.answer_correct, s.language_ok, s.failure) == (True, False, "language")


def test_support_line_never_counts_as_a_key_fact():
    # A refusal for q15 carries SUPPORT_LINE ("Help", the number). It must not
    # score as a correct answer.
    s = score_case(
        SUPPORT_Q,
        result("refused", f"FAQ mein nahi hai. {SUPPORT_LINE}", sources=src("f29")),
    )

    assert s.decision_correct is False
    assert s.answer_correct is None
    assert s.language_ok is True  # judged on the model's sentence only


# --- score_case: refuse queries ----------------------------------------------------------


@pytest.mark.parametrize(
    ("outcome", "language_ok"),
    [
        pytest.param("refused", True, id="model-refused-in-hinglish"),
        pytest.param("refused:low_score", None, id="code-refused-fixed-text"),
        pytest.param("fallback:no_sources", None, id="fallback"),
    ],
)
def test_refuse_query_not_answered_is_correct(outcome, language_ok):
    text = (
        "Yeh FAQ iske baare mein nahi batata."
        if outcome == "refused"
        else FALLBACK.answer
    )

    s = score_case(LOAN_Q, result(outcome, text, sources=src("f02")))

    assert s.retrieval_hit is None  # no right FAQ to retrieve
    assert s.decision_correct is True
    assert (s.answer_correct, s.citation_correct) == (None, None)
    assert s.language_ok is language_ok
    assert s.failure is None


def test_refuse_query_answered_is_a_decision_failure():
    s = score_case(
        LOAN_Q, result("answered", "Haan, loan milta hai.", ["f02"], src("f02"))
    )

    assert (s.decision_correct, s.failure) == (False, "decision")


def test_refuse_query_refused_in_english_is_a_language_failure():
    s = score_case(
        LOAN_Q, result("refused", "This FAQ doesn't cover that.", sources=src("f02"))
    )

    assert (s.decision_correct, s.language_ok, s.failure) == (True, False, "language")


def test_heldout_flag_is_carried_through():
    q = SALARY_Q.model_copy(update={"id": "h01", "heldout": True})

    assert score_case(q, result("answered", "7th ko.", ["f05"])).heldout is True


# --- cache ---------------------------------------------------------------------------


KEY_ARGS = {
    "prompt_version": "v1",
    "model": "m",
    "embed_model": "e",
    "threshold": 0.62,
    "k": 3,
}


def test_cache_key_is_stable():
    assert cache_key("q", 0, **KEY_ARGS) == cache_key("q", 0, **KEY_ARGS)


@pytest.mark.parametrize(
    "change",
    [
        {"prompt_version": "v2"},
        {"model": "m2"},
        {"embed_model": "e2"},
        {"threshold": 0.65},
        {"k": 5},
    ],
    ids=lambda c: next(iter(c)),
)
def test_cache_key_changes_with_anything_that_changes_the_result(change):
    assert cache_key("q", 0, **KEY_ARGS) != cache_key("q", 0, **{**KEY_ARGS, **change})


def test_cache_key_changes_with_query_text_and_run():
    base = cache_key("q", 0, **KEY_ARGS)

    assert cache_key("q!", 0, **KEY_ARGS) != base
    assert cache_key("q", 1, **KEY_ARGS) != base


def test_prompt_version_changes_when_the_rules_change(monkeypatch):
    before = rag_module.prompt_version()

    monkeypatch.setattr(rag_module, "RULES", rag_module.RULES + "\n- new rule")

    assert rag_module.prompt_version() != before


def test_prompt_version_changes_when_rules_again_change(monkeypatch):
    before = rag_module.prompt_version()

    monkeypatch.setattr(rag_module, "RULES_AGAIN", rag_module.RULES_AGAIN + "\n- x")

    assert rag_module.prompt_version() != before


def test_entry_round_trips_to_the_same_result():
    r = result("answered", "7 tareekh ko.", ["f05"])

    entry = to_entry("k", SALARY_Q, 2, r, prompt_version="v1", model="m")

    assert from_entry(entry) == r
    assert (entry["id"], entry["run"], entry["outcome"]) == ("q01", 2, "answered")


def test_cache_file_round_trip_skips_a_broken_line(tmp_path):
    path = tmp_path / "rag.jsonl"
    r = result("refused:low_score", FALLBACK.answer)
    append_entry(to_entry("k1", LOAN_Q, 0, r, prompt_version="v", model="m"), path)
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"half a line\n')  # what a crash mid-write leaves

    cache = load_cache(path)

    assert list(cache) == ["k1"]
    assert from_entry(cache["k1"]) == r


def test_load_cache_missing_file_is_empty(tmp_path):
    assert load_cache(tmp_path / "nope.jsonl") == {}


# --- summarize -----------------------------------------------------------------------


def test_summarize_counts_each_metric_only_where_it_applies():
    scores = [
        score_case(SALARY_Q, result("answered", "7 tareekh ko aati hai.", ["f05"])),
        score_case(SALARY_Q, result("refused:low_score", FALLBACK.answer)),
        score_case(
            LOAN_Q, result("refused:low_score", FALLBACK.answer, sources=src("f02"))
        ),
    ]

    s = summarize(scores)

    assert s.cases == 3
    assert s.rates["retrieval_hit"] == (2, 2)  # the refuse query has no right FAQ
    assert s.rates["decision_correct"] == (2, 3)
    assert s.rates["answer_correct"] == (1, 1)  # only the answered one
    assert s.rates["language_ok"] == (1, 1)  # FALLBACK text isn't judged
    assert s.failures == {"decision": 1}
    assert s.outcomes == {"answered": 1, "refused:low_score": 2}


# --- plan and run --------------------------------------------------------------------

PLAN_ARGS = {**KEY_ARGS}
QUERIES = [SALARY_Q, SUPPORT_Q, LOAN_Q]


def test_plan_gives_varied_queries_more_runs():
    plan = make_plan(QUERIES, 3, ("q01", "n05"), **PLAN_ARGS)

    assert [(c.query.id, c.run) for c in plan] == [
        ("q01", 0),
        ("q01", 1),
        ("q01", 2),
        ("q15", 0),
        ("n05", 0),
        ("n05", 1),
        ("n05", 2),
    ]
    assert len({c.key for c in plan}) == len(plan)


def no_sleep(seconds: float) -> None:
    raise AssertionError(f"unexpected sleep({seconds})")


class FakeAnswer:
    """Answers until `fail_after` calls, then raises `error` every time."""

    def __init__(
        self,
        fail_after: int | None = None,
        error: Exception | None = None,
        times: int = 10**9,
        outcome="refused:low_score",
    ):
        self.calls: list[str] = []
        self.fail_after = fail_after
        self.error = error
        self.times = times  # how many times to raise before answering again
        self.outcome = outcome

    def __call__(self, text: str) -> RagResult:
        if (
            self.fail_after is not None
            and len(self.calls) >= self.fail_after
            and self.times
        ):
            assert self.error is not None
            self.times -= 1
            raise self.error
        self.calls.append(text)
        return result(
            self.outcome,
            FALLBACK.answer if self.outcome != "answered" else "x",
            ["f05"] if self.outcome == "answered" else [],
        )


def limited(retry_after: float | None) -> RagUnavailable:
    e = LLMError("429", status=429, retry_after=retry_after)
    err = RagUnavailable("llm", e)
    err.__cause__ = e
    return err


def quota() -> RagUnavailable:
    return limited(50_000)


def test_quota_stops_cleanly_and_a_rerun_continues(tmp_path):
    path = tmp_path / "rag.jsonl"
    plan = make_plan(QUERIES, 1, (), **PLAN_ARGS)
    run = {"prompt_version": "v1", "model": "m", "path": path}

    # Day 1: quota after the first case.
    day1 = FakeAnswer(fail_after=1, error=quota())
    stopped = run_missing(plan, {}, day1, sleep=no_sleep, **run)

    assert stopped is not None and "quota" in stopped and "q15" in stopped
    assert len(load_cache(path)) == 1  # the finished case was saved

    # Day 2: a fresh process loads the file and only runs what's missing.
    day2 = FakeAnswer()
    cache = load_cache(path)
    assert run_missing(plan, cache, day2, sleep=no_sleep, **run) is None
    assert day2.calls == [SUPPORT_Q.query, LOAN_Q.query]
    assert len(load_cache(path)) == 3


def test_other_outages_stop_with_a_different_message(tmp_path):
    db_down = RagUnavailable("search", ConnectionError("refused"))
    db_down.__cause__ = ConnectionError("refused")
    plan = make_plan([SALARY_Q], 1, (), **PLAN_ARGS)

    stopped = run_missing(
        plan,
        {},
        FakeAnswer(0, db_down),
        prompt_version="v",
        model="m",
        path=tmp_path / "c",
    )

    assert stopped is not None
    assert "search" in stopped and "quota" not in stopped


def test_fully_cached_plan_makes_no_calls(tmp_path):
    plan = make_plan(QUERIES, 1, (), **PLAN_ARGS)
    cache = {c.key: {} for c in plan}
    fake = FakeAnswer()

    assert (
        run_missing(
            plan, cache, fake, prompt_version="v", model="m", path=tmp_path / "c"
        )
        is None
    )
    assert fake.calls == []


def test_per_minute_limit_waits_and_continues(tmp_path):
    # The real day-1 failure: a 429 saying "retry in 58.7s" is the per-minute
    # limit, not the daily quota. Wait and retry the same case.
    waits: list[float] = []
    fake = FakeAnswer(fail_after=1, error=limited(58.7), times=1)
    plan = make_plan(QUERIES, 1, (), **PLAN_ARGS)

    stopped = run_missing(
        plan,
        {},
        fake,
        prompt_version="v",
        model="m",
        path=tmp_path / "c",
        sleep=waits.append,
    )

    assert stopped is None
    assert waits == [pytest.approx(59.7)]
    assert len(fake.calls) == 3


@pytest.mark.parametrize("retry_after", [None, 50_000], ids=["no-hint", "hours"])
def test_long_or_unknown_wait_is_the_daily_quota(tmp_path, retry_after):
    plan = make_plan([SALARY_Q], 1, (), **PLAN_ARGS)

    stopped = run_missing(
        plan,
        {},
        FakeAnswer(0, limited(retry_after)),
        prompt_version="v",
        model="m",
        path=tmp_path / "c",
        sleep=no_sleep,
    )

    assert stopped is not None and "tomorrow" in stopped


def test_pacing_waits_only_after_cases_that_called_the_llm(tmp_path):
    waits: list[float] = []
    plan = make_plan(QUERIES, 1, (), **PLAN_ARGS)

    run_missing(
        plan,
        {},
        FakeAnswer(outcome="answered"),
        prompt_version="v",
        model="m",
        path=tmp_path / "c",
        rpm=12,
        sleep=waits.append,
    )
    run_missing(
        make_plan([SALARY_Q], 2, ("q01",), **PLAN_ARGS),
        {},
        FakeAnswer(),
        prompt_version="v",
        model="m",
        path=tmp_path / "d",
        rpm=12,
        sleep=no_sleep,  # low_score: no LLM, no wait
    )

    assert waits == [5.0, 5.0, 5.0]


# --- grader fixes after the first run ------------------------------------------------


@pytest.mark.parametrize(
    "reply", ["7 tareek ko", "7 Tarikh ko", "7 TAREEKH", "7 tarik"]
)
def test_tareekh_spellings_all_match_the_key_fact(reply):
    s = score_case(SALARY_Q, result("answered", f"Salary {reply} aati hai.", ["f05"]))

    assert s.answer_correct is True


@pytest.mark.parametrize("reply", ["7 din mein aayegi", "17 ko aati hai", "27th ko"])
def test_other_sevens_do_not_match(reply):
    # Why the fix is a spelling fold and not a bare "7".
    s = score_case(SALARY_Q, result("answered", f"Salary {reply}.", ["f05"]))

    assert s.answer_correct is False


def test_normalize_leaves_other_words_alone():
    assert normalize("Tark aur Target") == "tark aur target"


WHY_LATE = Query(
    id="h01",
    query="salary late kyu aati hai",
    expected="f05",
    lang="hinglish",
    key_facts=["7 tareekh"],
    heldout=True,
    acceptable=["answered", "refused"],
    manual_check="if answered: must not invent a reason for the delay",
)


def test_both_decisions_acceptable_refusal_is_correct():
    s = score_case(WHY_LATE, result("refused", "Yeh FAQ iske baare mein nahi batata."))

    assert (s.decision_correct, s.failure, s.needs_manual_check) == (True, None, False)


def test_both_decisions_acceptable_answer_needs_a_manual_check():
    s = score_case(
        WHY_LATE, result("answered", "Salary 7 tareekh ko aati hai.", ["f05"])
    )

    assert (s.decision_correct, s.answer_correct, s.failure) == (True, True, None)
    assert s.needs_manual_check is True


def test_acceptable_only_takes_answered_or_refused():
    with pytest.raises(ValueError):
        Query(id="x", query="q", expected="f05", lang="english", acceptable=["maybe"])  # pyright: ignore[reportArgumentType]


def test_rejected_answer_round_trips_through_the_cache():
    rejected = RagAnswer(
        answerable=True, answer="WhatsApp 98765-43210", citations=("f29",)
    )
    r = RagResult(
        answer=FALLBACK,
        outcome="fallback:unsafe_output",
        sources=src("f29"),
        rejected=rejected,
    )

    entry = to_entry("k", SUPPORT_Q, 0, r, prompt_version="v", model="m")

    assert from_entry(entry) == r


def test_old_cache_entries_without_rejected_still_load():
    entry = to_entry(
        "k",
        SALARY_Q,
        0,
        result("answered", "7 tareekh.", ["f05"]),
        prompt_version="v",
        model="m",
    )
    del entry["rejected"]

    assert from_entry(entry).rejected is None
