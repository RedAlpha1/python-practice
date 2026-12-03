import pytest

from scripts import eval_retrieval as E


def faq(id: str, q: str, a: str = "") -> E.Faq:
    return E.Faq(id=id, question=q, answer=a)


def query(expected: str) -> E.Query:
    return E.Query(id="q", query="x", expected=expected, lang="en")


def test_data_files_load_and_every_expected_id_exists():
    faqs = E.load_jsonl(E.FAQ_PATH, E.Faq)
    queries = E.load_jsonl(E.QUERIES_PATH, E.Query)
    ids = {f.id for f in faqs}

    assert len(faqs) == len(ids) == 30
    assert len(queries) == 15
    assert {q.expected for q in queries} <= ids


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
