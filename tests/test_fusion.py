import pytest

from ai_lab.fusion import rrf


def test_rrf_sums_one_over_k_plus_rank():
    # a: 1/(60+1) + 1/(60+3); b: 1/(60+2) + 1/(60+1); c: 1/(60+3) + 1/(60+2)
    assert rrf([["a", "b", "c"], ["b", "c", "a"]]) == ["b", "a", "c"]


def test_rrf_agreement_beats_one_first_place():
    # x is 1st once and absent from the other; y is 2nd in both. 2/62 > 1/61.
    assert rrf([["x", "y"], ["z", "y"]])[0] == "y"


def test_rrf_id_missing_from_a_ranking_gets_nothing_from_it():
    assert rrf([["a", "b"], ["a"]]) == ["a", "b"]


def test_rrf_ties_keep_first_seen_order():
    # a and b swap places: equal scores, a was seen first.
    assert rrf([["a", "b"], ["b", "a"]]) == ["a", "b"]


def test_rrf_k_decides_one_first_place_vs_two_thirds():
    rankings = [["x", "a", "y"], ["z", "b", "y"]]
    # k=60: y 2/63 = 0.032 beats x 1/61 = 0.016. k=0: x 1/1 beats y 2/3.
    assert rrf(rankings)[0] == "y"
    assert rrf(rankings, k=0)[0] == "x"


def test_rrf_one_ranking_is_unchanged():
    assert rrf([["c", "a", "b"]]) == ["c", "a", "b"]


def test_rrf_empty():
    assert rrf([]) == []
    assert rrf([[], []]) == []


def test_rrf_rejects_negative_k_and_duplicate_ids():
    with pytest.raises(ValueError, match="k"):
        rrf([["a"]], k=-1)
    with pytest.raises(ValueError, match="twice"):
        rrf([["a", "a"]])


def test_rrf_top_n_ignores_ranks_past_n():
    # Uncut, c gets 1/61 + 1/63 and leads. Cut at 2, its rank-3 1/63 is gone:
    # c ties a at 1/61 and a, seen first, wins.
    rankings = [["a", "b", "c"], ["c", "d"]]
    assert rrf(rankings)[:2] == ["c", "a"]
    assert rrf(rankings, top_n=2) == ["a", "c", "b", "d"]


def test_rrf_top_n_drops_ids_only_seen_past_n():
    assert rrf([["a", "b", "c"]], top_n=2) == ["a", "b"]


def test_rrf_rejects_top_n_below_one():
    with pytest.raises(ValueError, match="top_n"):
        rrf([["a"]], top_n=0)


CASES = [
    [["a", "b", "c"], ["b", "c", "a"]],
    [["x", "a", "y"], ["z", "b", "y"]],
    [["a", "b", "c"], ["c", "d"]],
    [["c", "a", "b"]],
]


@pytest.mark.parametrize("rankings", CASES)
def test_rrf_weights_none_and_all_ones_match_unweighted(rankings):
    plain = rrf(rankings)

    assert rrf(rankings, weights=None) == plain
    assert rrf(rankings, weights=[1.0] * len(rankings)) == plain
    assert rrf(rankings, top_n=2, weights=None) == rrf(rankings, top_n=2)


def test_rrf_heavier_weight_flips_the_winner():
    rankings = [["a", "b"], ["b", "a"]]
    assert rrf(rankings)[0] == "a"  # tie, a seen first

    assert rrf(rankings, weights=[1.0, 2.0])[0] == "b"
    assert rrf(rankings, weights=[2.0, 1.0])[0] == "a"


def test_rrf_weight_zero_ranking_contributes_nothing():
    rankings = [["a", "b"], ["c", "b", "a"]]

    # Same as leaving the ranking out: c, seen only there, is not listed.
    assert rrf(rankings, weights=[1.0, 0.0]) == rrf([["a", "b"]]) == ["a", "b"]


def test_rrf_weights_must_match_rankings_and_be_non_negative():
    with pytest.raises(ValueError, match="weights"):
        rrf([["a"], ["b"]], weights=[1.0])
    with pytest.raises(ValueError, match="weights"):
        rrf([["a"], ["b"]], weights=[1.0, -0.1])
