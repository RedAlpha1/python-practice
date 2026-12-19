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

    tuned = [q for q in queries if not q.heldout]
    answerable = [q for q in tuned if q.expected is not None]

    assert len(faqs) == len(ids) == 30
    assert len(answerable) == 15  # the Phase 3 set the threshold was chosen on
    assert len(tuned) - len(answerable) >= 8  # no-answer cases
    assert {q.expected for q in queries if q.expected} <= ids
    assert len({q.id for q in queries}) == len(queries)


def test_every_answerable_query_has_key_facts_and_no_answer_has_none():
    for q in E.load_queries():
        if q.expected is None:
            assert q.key_facts == [], q.id
        else:
            assert q.key_facts and all(f.strip() for f in q.key_facts), q.id


def test_heldout_queries_are_answerable_and_enough():
    heldout = [q for q in E.load_queries() if q.heldout]

    assert len(heldout) >= 5
    assert all(q.expected is not None for q in heldout)


def test_key_facts_come_from_the_faq_answer():
    # Guards "grade from the source, not from the model": every key fact must
    # appear in the expected FAQ's answer, except variants of one that does
    # (Hinglish/Devanagari spellings, number formats), listed here on purpose.
    variants = {
        "7 tareekh",
        "7 tarikh",
        "7 तारीख",
        "pichle mahine",
        "dhokha",
        "बेंगलुरु",
        "बेंगलुरू",
        "15000",
        "25000",
        "part time",
        "2,00,000",
        "200000",
        "2 लाख",
        "2 rupaye",
        "2 rupay",
        "₹2",
        "per km",
        "kone",
        "5MB",
    }
    answers = {f.id: f.answer.casefold() for f in load_faqs(FAQ_PATH)}
    for q in E.load_queries():
        if q.expected is None:
            continue  # no answer, no key facts (checked above)
        for fact in q.key_facts:
            if fact not in variants:
                assert fact.casefold() in answers[q.expected], (q.id, fact)


def test_keyword_rank_puts_most_shared_words_first():
    faqs = [faq("a", "salary date"), faq("b", "otp not coming"), faq("c", "otp")]

    assert E.keyword_rank("otp coming", faqs) == ["b", "c", "a"]


def test_keyword_rank_ignores_stopwords_and_case():
    faqs = [faq("a", "how is the weather"), faq("b", "Salary")]

    assert E.keyword_rank("how is the SALARY", faqs)[0] == "b"


def test_keyword_rank_ties_keep_faq_order():
    faqs = [faq("a", "x"), faq("b", "y")]

    assert E.keyword_rank("zzz", faqs) == ["a", "b"]


def test_rrf_sums_one_over_k_plus_rank():
    # a: 1/(60+1) + 1/(60+3); b: 1/(60+2) + 1/(60+1); c: 1/(60+3) + 1/(60+2)
    assert E.rrf([["a", "b", "c"], ["b", "c", "a"]]) == ["b", "a", "c"]


def test_rrf_agreement_beats_one_first_place():
    # x is 1st once and absent from the other; y is 2nd in both. 2/62 > 1/61.
    assert E.rrf([["x", "y"], ["z", "y"]])[0] == "y"


def test_rrf_id_missing_from_a_ranking_gets_nothing_from_it():
    assert E.rrf([["a", "b"], ["a"]]) == ["a", "b"]


def test_rrf_ties_keep_first_seen_order():
    # a and b swap places: equal scores, a was seen first.
    assert E.rrf([["a", "b"], ["b", "a"]]) == ["a", "b"]


def test_rrf_k_decides_one_first_place_vs_two_thirds():
    rankings = [["x", "a", "y"], ["z", "b", "y"]]
    # k=60: y 2/63 = 0.032 beats x 1/61 = 0.016. k=0: x 1/1 beats y 2/3.
    assert E.rrf(rankings)[0] == "y"
    assert E.rrf(rankings, k=0)[0] == "x"


def test_rrf_one_ranking_is_unchanged():
    assert E.rrf([["c", "a", "b"]]) == ["c", "a", "b"]


def test_rrf_empty():
    assert E.rrf([]) == []
    assert E.rrf([[], []]) == []


def test_rrf_rejects_negative_k_and_duplicate_ids():
    with pytest.raises(ValueError, match="k"):
        E.rrf([["a"]], k=-1)
    with pytest.raises(ValueError, match="twice"):
        E.rrf([["a", "a"]])


def test_rrf_top_n_ignores_ranks_past_n():
    # Uncut, c gets 1/61 + 1/63 and leads. Cut at 2, its rank-3 1/63 is gone:
    # c ties a at 1/61 and a, seen first, wins.
    rankings = [["a", "b", "c"], ["c", "d"]]
    assert E.rrf(rankings)[:2] == ["c", "a"]
    assert E.rrf(rankings, top_n=2) == ["a", "c", "b", "d"]


def test_rrf_top_n_drops_ids_only_seen_past_n():
    assert E.rrf([["a", "b", "c"]], top_n=2) == ["a", "b"]


def test_rrf_rejects_top_n_below_one():
    with pytest.raises(ValueError, match="top_n"):
        E.rrf([["a"]], top_n=0)


def test_keyword_matches_keeps_only_faqs_sharing_a_word():
    faqs = [faq("a", "salary date"), faq("b", "otp not coming"), faq("c", "otp")]

    assert E.keyword_matches("otp coming", faqs) == ["b", "c"]


def test_keyword_matches_empty_when_nothing_overlaps():
    faqs = [faq("a", "x"), faq("b", "y")]

    assert E.keyword_matches("zzz", faqs) == []
    assert E.keyword_matches("the", faqs) == []  # only stopwords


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


def test_old_queries_load_with_hard_set_defaults():
    for q in E.load_queries():
        assert q.kind is None and q.also == [] and q.split is None, q.id


def test_hard_set_loads_and_every_id_exists():
    ids = {f.id for f in load_faqs(FAQ_PATH)}
    hard = E.load_queries(E.HARD_QUERIES_PATH)

    assert hard
    assert len({q.id for q in hard}) == len(hard)
    for q in hard:
        assert q.kind is not None and q.split is not None, q.id
        assert (q.expected is None or q.expected in ids) and set(q.also) <= ids, q.id
        assert q.expected not in q.also, q.id


def test_also_only_on_two_topic_queries():
    def hard(kind: str, also: list[str] | None = None) -> E.Query:
        return E.Query.model_validate(
            {
                "id": "x",
                "query": "q",
                "expected": "f10",
                "lang": "hinglish",
                "split": "dev",
                "kind": kind,
                "also": also or [],
            }
        )

    hard("two_topic", ["f02"])  # ok
    with pytest.raises(ValueError):
        hard("two_topic")  # two-topic needs its second FAQ
    with pytest.raises(ValueError):
        hard("messy", ["f02"])  # also without two_topic
    with pytest.raises(ValueError):
        hard("typo")  # not a known failure type


def test_both_at_k_needs_expected_and_every_also_in_top_k():
    def two(expected: str, also: list[str]) -> E.Query:
        return E.Query(
            id="t", query="q", expected=expected, lang="en", kind="two_topic", also=also
        )

    qs = [two("f10", ["f02"]), two("f06", ["f05"]), two("f19", ["f18"])]
    rankings = [
        ["f10", "f11", "f02", "f05"],  # both in top 3
        ["f06", "f21", "f22", "f05"],  # expected at 1, also at 4: not solved
        ["f17", "f18", "f20", "f19"],  # also in, expected out
    ]
    assert E.both_at_k(qs, rankings) == pytest.approx(1 / 3)


def test_both_at_k_ignores_other_kinds_and_is_none_without_two_topic():
    q = E.Query(id="t", query="q", expected="f05", lang="en", kind="messy")
    assert E.both_at_k([q], [["f05"]]) is None


def test_score_counts_a_two_topic_hit_on_any_needed_faq():
    q = E.Query(
        id="t", query="q", expected="f10", lang="en", kind="two_topic", also=["f02"]
    )
    s = E.score([q], [["f02", "f10", "f11"]])  # `also` first, expected second

    assert s["recall@1"] == 1.0
    assert s["mrr"] == 1.0


def test_hard_set_has_enough_answerable_queries_per_kind_and_split():
    hard = [q for q in E.load_queries(E.HARD_QUERIES_PATH) if q.expected is not None]
    for kind in ("rare_term", "messy", "two_topic", "near_dup"):
        dev = [q for q in hard if q.kind == kind and q.split == "dev"]
        test = [q for q in hard if q.kind == kind and q.split == "test"]
        assert len(dev) >= 4, (kind, "dev")
        assert len(test) >= 2, (kind, "test")
