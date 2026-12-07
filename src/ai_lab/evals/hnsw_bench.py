"""Synthetic vectors for the HNSW benchmark, and how to score it. NumPy only.

scripts/hnsw_bench.py loads these into Postgres and measures.
"""

import math
from collections.abc import Sequence

import numpy as np

DIMS = 3072


def sigma_for_cosine(cos: float, dims: int = DIMS) -> float:
    """Noise per number that leaves a variant at `cos` from its unit-length base.

    v + noise has squared length 1 + dims * sigma^2 (noise is independent of v),
    and its dot product with v stays 1, so cos = 1 / sqrt(1 + dims * sigma^2).
    """
    if not 0 < cos < 1:
        raise ValueError(f"cos must be between 0 and 1, got {cos}")
    return math.sqrt((1 / cos**2 - 1) / dims)


def unit_rows(m: np.ndarray) -> np.ndarray:
    """Each row scaled to length 1."""
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def noisy_variants(
    base: Sequence[float] | np.ndarray,
    n: int,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """n unit vectors near `base`: base + Gaussian noise, re-normalised. (n, dims)."""
    b = np.asarray(base, dtype=np.float32)
    b = b / np.linalg.norm(b)
    noise = rng.standard_normal((n, b.size), dtype=np.float32) * np.float32(sigma)
    return unit_rows(b + noise)


def random_unit(n: int, rng: np.random.Generator, dims: int = DIMS) -> np.ndarray:
    """n directions spread evenly over the sphere: the no-structure worst case."""
    return unit_rows(rng.standard_normal((n, dims), dtype=np.float32))


def recall_at_k(got: Sequence[Sequence[int]], truth: Sequence[Sequence[int]]) -> float:
    """Share of the true top-k ids that were found, over all queries.

    Order is ignored: relaxed_order iterative scans may return rows slightly out
    of order. Missing rows (fewer than k returned) count as misses.
    """
    found = sum(len(set(g) & set(t)) for g, t in zip(got, truth, strict=True))
    total = sum(len(t) for t in truth)
    return found / total if total else 1.0
