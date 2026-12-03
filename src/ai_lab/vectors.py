"""Vector math for embeddings.

cosine() is plain Python, to see the formula; cosine_np() is the same with NumPy,
and search() uses NumPy to score a whole corpus in one matrix multiply.
"""

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

Vector = npt.NDArray[np.float64]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """How alike two vectors point: 1 same direction, 0 unrelated, -1 opposite.

    Only direction counts, not length: dot(a, b) / (|a| * |b|).
    """
    if len(a) != len(b):
        raise ValueError(f"vectors differ in length: {len(a)} vs {len(b)}")
    norm_a, norm_b = math.hypot(*a), math.hypot(*b)
    if norm_a == 0 or norm_b == 0:
        raise ValueError("cosine is undefined for a zero (or empty) vector")
    similarity = math.sumprod(a, b) / (norm_a * norm_b)
    # Rounding can land just outside [-1, 1], e.g. 1.0000000000000002.
    return max(-1.0, min(1.0, similarity))


def _as_vector(v: Sequence[float]) -> Vector:
    return np.asarray(v, dtype=np.float64)


def cosine_np(a: Sequence[float], b: Sequence[float]) -> float:
    """cosine() with NumPy: same answer, the loop runs in C instead of Python."""
    va, vb = _as_vector(a), _as_vector(b)
    if va.shape != vb.shape:
        raise ValueError(f"vectors differ in length: {len(va)} vs {len(vb)}")
    norm_a, norm_b = np.linalg.norm(va), np.linalg.norm(vb)
    if norm_a == 0 or norm_b == 0:
        raise ValueError("cosine is undefined for a zero (or empty) vector")
    return float(np.clip(va @ vb / (norm_a * norm_b), -1.0, 1.0))


def search(
    query: Sequence[float], docs: Sequence[Sequence[float]] | Vector, k: int
) -> list[tuple[int, float]]:
    """The k documents most like the query: [(doc index, cosine score)], best first.

    `docs` may be a list of vectors or an already-stacked (n_docs, dims) array.
    For repeated searches pass the array: turning millions of Python floats into
    one costs far more than the search itself.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if len(docs) == 0:  # not `not docs`: that raises on a NumPy array
        return []

    # Stack: one row per document, shape (n_docs, dims).
    matrix = np.asarray(docs, dtype=np.float64)
    q = _as_vector(query)
    if matrix.ndim != 2 or matrix.shape[1] != q.shape[0]:
        raise ValueError(
            f"vectors differ in length: {q.shape[0]} vs {matrix.shape[-1]}"
        )

    # Normalize: every row and the query to length 1, so a dot product IS the
    # cosine and a long vector cannot win just by being long.
    row_norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    q_norm = np.linalg.norm(q)
    if q_norm == 0 or (row_norms == 0).any():
        raise ValueError("cosine is undefined for a zero (or empty) vector")
    matrix = matrix / row_norms
    q = q / q_norm

    # docs @ q: all n cosines in one matrix-vector multiply, shape (n_docs,).
    scores = np.clip(matrix @ q, -1.0, 1.0)

    # argsort: ascending, so sort the negated scores. Stable keeps ties in
    # document order.
    top = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), float(scores[i])) for i in top]
