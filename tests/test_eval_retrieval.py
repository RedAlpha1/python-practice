import pytest

from ai_lab.evals import retrieval as E
from ai_lab.faq import FAQ_PATH, Faq, load_faqs


def faq(id: str, q: str, a: str = "") -> Faq:
    return Faq(id=id, question=q, answer=a)


def query(expected: str) -> E.Query:
    return E.Query(id="q", query="x", expected=expected, lang="en")


def test_data_files_load_and_every_expected_id_exists():
    faqs = load_faqs(FAQ_PATH)
    queries = E.load_queries()
    ids = {f.id for f in faqs}

    answerable = [q for q in queries if q.expected is not None]

    assert len(faqs) == len(ids) == 30
    assert len(answerable) == 15
    assert len(queries) - len(answerable) >= 8  # no-answer cases
    assert {q.expected for q in answerable} <= ids
    assert len({q.id for q in queries}) == len(queries)


def test_keyword_rank_puts_most_shared_words_first():
    faqs = [faq("a", "salary date"), faq("b", "otp not coming"), faq("c", "otp")]

    assert E.keyword_rank("otp coming", faqs) == ["b", "c", "a"]


def test_keyword_rank_ignores_stopwords_and_case():
    faqs = [faq("a", "how is the weather"), faq("b", "Salary")]

    assert E.keyword_rank("how is the SALARY", faqs)[0] == "b"


def test_keyword_rank_ties_keep_faq_order():
    faqs = [faq("a", "x"), faq("b", "y")]

    assert E.keyword_rank("zzz", faqs) == ["a", "b"]


def test_score_recall_and_mrr():
    queries = [query("a"), query("b"), query("c")]
    rankings = [["a", "x", "y"], ["x", "x2", "b"], ["x", "y", "z", "c"]]

    s = E.score(queries, rankings)

    assert s["recall@1"] == pytest.approx(1 / 3)
    assert s["recall@3"] == pytest.approx(2 / 3)
    assert s["mrr"] == pytest.approx((1 + 1 / 3 + 1 / 4) / 3)


def test_margin_is_gap_to_best_wrong_answer():
    hits = [("a", 0.9), ("b", 0.7), ("c", 0.6)]

    assert E.margin("a", hits) == pytest.approx(0.2)
    assert E.margin("b", hits) == pytest.approx(-0.2)


def test_best_threshold_separates_clean_split():
    t, acc = E.best_threshold(answer_tops=[0.8, 0.75], refuse_tops=[0.6, 0.55])

    assert 0.6 < t <= 0.75
    assert acc == 1.0


def test_best_threshold_with_overlap_counts_mistakes():
    # 0.7 should refuse but sits above 0.65, which should answer.
    _, acc = E.best_threshold(answer_tops=[0.8, 0.65], refuse_tops=[0.7, 0.5])

    assert acc == pytest.approx(3 / 4)


def test_best_threshold_can_refuse_everything():
    t, acc = E.best_threshold(answer_tops=[0.5], refuse_tops=[0.9, 0.8])

    assert t > 0.9
    assert acc == pytest.approx(2 / 3)


def test_threshold_cost_counts_both_mistakes_and_saved_calls():
    tops = {
        "a1": (0.80, True),
        "a2": (0.66, True),  # below 0.67: blocked
        "r1": (0.55, False),
        "r2": (0.68, False),  # above 0.67: let through
    }

    c = E.threshold_cost(tops, 0.67)

    assert c.blocked == ["a2"]
    assert c.let_through == ["r2"]
    assert c.calls_saved == 2  # r1 and a2 never reach the LLM


def test_threshold_cost_score_equal_to_cut_is_not_blocked():
    c = E.threshold_cost({"a": (0.687, True), "r": (0.687, False)}, 0.687)

    assert c.blocked == []
    assert c.let_through == ["r"]
    assert c.calls_saved == 0
