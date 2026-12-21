"""Rank fusion: merge rankings from different retrievers into one.

Used by rag.answer() (original + rewrites), by the retrieval eval, and by the
hybrid search in pg_search (evaluated, not used).
"""

RRF_K = 60  # the constant from the RRF paper (Cormack et al. 2009)
RRF_TOP_N = 10  # ids each ranking hands to rrf(), like a retriever's top N


def rrf(
    rankings: list[list[str]],
    k: int = RRF_K,
    top_n: int | None = None,
    weights: list[float] | None = None,
) -> list[str]:
    """Reciprocal rank fusion: merge rankings by summing 1 / (k + rank) per id.

    Uses ranks only, never scores, so keyword overlap (0-1 share of words) and
    cosine (0.6-0.8 here) need no common scale. An id missing from a ranking
    gets nothing from it. Bigger k flattens the curve: agreement between rankings
    counts more than one first place. Ties keep first-seen order.

    top_n: use only each ranking's first top_n ids, as a production retriever
    returns only its top N. Deep ranks are mostly noise, and with k=60 rank 25
    still earns 1/85, nearly half of rank 1's 1/61.

    weights: one per ranking, default all 1.0. Score = sum(weight / (k + rank)).
    A weight of 0 is the same as leaving that ranking out, ids included.
    """
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    if top_n is not None and top_n < 1:
        raise ValueError(f"top_n must be at least 1, got {top_n}")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError(
            f"weights needs one per ranking: {len(weights)} for {len(rankings)}"
        )
    if any(w < 0 for w in weights):
        raise ValueError(f"weights must be >= 0, got {weights}")
    scores: dict[str, float] = {}  # dicts keep insertion order: first seen first
    for ranking, weight in zip(rankings, weights, strict=True):
        if len(set(ranking)) != len(ranking):
            raise ValueError(f"an id appears twice in one ranking: {ranking}")
        if weight == 0:
            continue
        for rank, id_ in enumerate(ranking[:top_n], start=1):
            scores[id_] = scores.get(id_, 0.0) + weight / (k + rank)
    return sorted(scores, key=lambda i: -scores[i])  # stable: ties keep order
