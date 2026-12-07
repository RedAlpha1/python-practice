import numpy as np
import pytest

from ai_lab.evals import hnsw_bench as B


def test_sigma_for_cosine_gives_that_cosine():
    rng = np.random.default_rng(0)
    base = B.random_unit(1, rng)[0]
    sigma = B.sigma_for_cosine(0.95)

    variants = B.noisy_variants(base, 500, sigma, rng)

    assert variants @ base == pytest.approx(np.full(500, 0.95), abs=0.01)


def test_two_variants_are_cos_squared_apart():
    # Each is 0.95 from the base, in independent directions: 0.95^2 from each other.
    rng = np.random.default_rng(1)
    base = B.random_unit(1, rng)[0]
    a, b = B.noisy_variants(base, 2, B.sigma_for_cosine(0.95), rng)

    assert float(a @ b) == pytest.approx(0.95**2, abs=0.01)


def test_variants_and_random_vectors_are_unit_length():
    rng = np.random.default_rng(2)
    unnormalised_base = [3.0] * B.DIMS

    for m in (B.noisy_variants(unnormalised_base, 5, 0.01, rng), B.random_unit(5, rng)):
        assert m.shape == (5, B.DIMS)
        assert np.linalg.norm(m, axis=1) == pytest.approx(np.ones(5), abs=1e-5)


def test_random_vectors_are_nearly_orthogonal():
    # In 3072 dims, two random directions have cosine ~ N(0, 1/sqrt(3072) = 0.018).
    m = B.random_unit(200, np.random.default_rng(3))
    cos = (m @ m.T)[np.triu_indices(200, k=1)]

    assert abs(cos.mean()) < 0.005
    assert cos.std() == pytest.approx(1 / np.sqrt(B.DIMS), rel=0.05)


def test_sigma_for_cosine_rejects_out_of_range():
    for bad in (0, 1, 1.5, -0.2):
        with pytest.raises(ValueError):
            B.sigma_for_cosine(bad)


def test_recall_counts_overlap_and_missing_rows():
    truth = [[1, 2, 3, 4], [5, 6, 7, 8]]
    got = [[4, 3, 2, 1], [5, 9]]  # all found, out of order; 1 of 4 found

    assert B.recall_at_k(got, truth) == pytest.approx(5 / 8)
