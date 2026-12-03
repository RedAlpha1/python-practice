import math
import random

import numpy as np
import pytest

from ai_lab.vectors import cosine, cosine_np, search


def test_same_direction_is_one():
    assert cosine([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)


def test_opposite_direction_is_minus_one():
    assert cosine([1.0, 2.0], [-1.0, -2.0]) == pytest.approx(-1.0)


def test_perpendicular_is_zero():
    assert cosine([1.0, 0.0], [0.0, 5.0]) == pytest.approx(0.0)


def test_length_does_not_matter_only_direction():
    assert cosine([1.0, 2.0], [10.0, 20.0]) == pytest.approx(1.0)


def test_known_angle():
    # 45 degrees apart: cos(45) = 1/sqrt(2)
    assert cosine([1.0, 0.0], [1.0, 1.0]) == pytest.approx(1 / math.sqrt(2))


def test_symmetric():
    a, b = [0.3, -1.2, 4.0], [2.0, 0.5, -0.1]
    assert cosine(a, b) == cosine(b, a)


def test_never_leaves_minus_one_to_one():
    """Float rounding can give 1.0000000000000002 for a vector with itself."""
    v = [0.1] * 3072
    assert -1.0 <= cosine(v, v) <= 1.0


def test_different_lengths_raise():
    """Vectors from different models (or dimension settings) are not comparable."""
    with pytest.raises(ValueError, match="3 vs 2"):
        cosine([1.0, 2.0, 3.0], [1.0, 2.0])


def test_zero_vector_raises():
    """No direction, so no angle. Returning 0.0 would hide a broken embedding."""
    with pytest.raises(ValueError, match="zero"):
        cosine([0.0, 0.0], [1.0, 2.0])


def test_empty_raises():
    with pytest.raises(ValueError):
        cosine([], [])


# --- cosine_np: same answers as the plain version ---------------------------


def random_vector(rng: random.Random, n: int) -> list[float]:
    return [rng.uniform(-1, 1) for _ in range(n)]


def test_numpy_matches_plain_on_random_vectors():
    rng = random.Random(0)
    for n in (2, 3, 768, 3072):
        for _ in range(20):
            a, b = random_vector(rng, n), random_vector(rng, n)
            assert cosine_np(a, b) == pytest.approx(cosine(a, b), abs=1e-6)


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 1.0),
        ([1.0, 2.0], [-1.0, -2.0], -1.0),
        ([1.0, 0.0], [0.0, 5.0], 0.0),
        ([1.0, 0.0], [1.0, 1.0], 1 / math.sqrt(2)),
    ],
)
def test_numpy_known_values(a, b, expected):
    assert cosine_np(a, b) == pytest.approx(expected, abs=1e-6)


def test_numpy_raises_like_plain():
    with pytest.raises(ValueError, match="3 vs 2"):
        cosine_np([1.0, 2.0, 3.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="zero"):
        cosine_np([0.0, 0.0], [1.0, 2.0])


# --- search ------------------------------------------------------------------

DOCS = [
    [1.0, 0.0],  # 0: east
    [0.0, 1.0],  # 1: north
    [0.7, 0.7],  # 2: north-east
    [-1.0, 0.0],  # 3: west
]


def test_search_ranks_best_first_with_scores():
    hits = search([1.0, 0.1], DOCS, k=4)

    assert [i for i, _ in hits] == [0, 2, 1, 3]
    assert hits[0][1] == pytest.approx(cosine([1.0, 0.1], DOCS[0]), abs=1e-6)


def test_search_returns_only_k():
    assert [i for i, _ in search([0.0, 1.0], DOCS, k=2)] == [1, 2]


def test_search_scores_match_plain_cosine():
    rng = random.Random(1)
    docs = [random_vector(rng, 64) for _ in range(50)]
    q = random_vector(rng, 64)

    hits = search(q, docs, k=50)

    for i, score in hits:
        assert score == pytest.approx(cosine(q, docs[i]), abs=1e-6)
    assert [s for _, s in hits] == sorted((s for _, s in hits), reverse=True)


def test_search_does_not_care_about_document_length():
    """Normalization: a long vector must not win just for being long."""
    docs = [[100.0, 1.0], [0.0, 1.0]]
    assert search([0.0, 1.0], docs, k=1)[0][0] == 1


def test_search_k_bigger_than_corpus_returns_all():
    assert len(search([1.0, 0.0], DOCS, k=10)) == 4


def test_search_empty_corpus_returns_nothing():
    assert search([1.0, 0.0], [], k=3) == []


def test_search_rejects_bad_input():
    with pytest.raises(ValueError, match="k"):
        search([1.0, 0.0], DOCS, k=0)
    with pytest.raises(ValueError, match="zero"):
        search([0.0, 0.0], DOCS, k=1)
    with pytest.raises(ValueError, match="zero"):
        search([1.0, 0.0], [[1.0, 0.0], [0.0, 0.0]], k=1)
    with pytest.raises(ValueError, match="3 vs 2"):
        search([1.0, 0.0, 0.0], DOCS, k=1)


def test_search_accepts_a_stacked_array():
    """Stack once, search many times: no re-conversion per query."""
    as_list = search([1.0, 0.1], DOCS, k=4)
    assert search([1.0, 0.1], np.array(DOCS), k=4) == as_list
    assert search([1.0, 0.0], np.empty((0, 2)), k=1) == []
