"""Retrieval eval: the query set and the scoring math. No I/O beyond reading data.

Scripts (eval_retrieval, parity_pg, hnsw_experiment) import from here, never
from each other.
"""

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, model_validator

from ai_lab.faq import Faq, load_jsonl

QUERIES_PATH = Path("data/evals/retrieval.jsonl")
# Phase 7 hard set. Separate file so the old set stays comparable across phases.
HARD_QUERIES_PATH = Path("data/evals/retrieval_hard.jsonl")
K = 3

# Words that match everywhere and say nothing about the topic.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "i",
        "my",
        "me",
        "is",
        "are",
        "am",
        "do",
        "does",
        "did",
        "to",
        "of",
        "in",
        "on",
        "for",
        "and",
        "or",
        "it",
        "is",
        "be",
        "can",
        "how",
        "what",
        "when",
        "which",
        "who",
        "will",
        "just",
        "if",
        "they",
        "you",
        "your",
        "with",
        "from",
        "this",
        "that",
        "hai",
        "hain",
        "ka",
        "ki",
        "ke",
        "ko",
        "se",
        "mein",
        "me",
        "mujhe",
        "mera",
        "mere",
        "kya",
        "kaise",
        "koi",
        "toh",
        "nahi",
        "raha",
        "rahi",
        "karna",
        "karte",
        "kar",
    ]
)


class Query(BaseModel):
    id: str
    query: str
    expected: str | None  # None: the FAQ has no answer, the bot should refuse
    lang: str
    note: str = ""
    # Any one of these in an answered reply counts as correct (case-insensitive
    # substring). Written from the FAQ answer, never from model output.
    key_facts: list[str] = []
    # Written after the RAG threshold was chosen: not used to tune anything.
    heldout: bool = False
    # Decisions that count as correct, when both are defensible (h01: "why is
    # salary late" can be refused, or answered with the date). None: answered
    # if `expected` is set, not answered otherwise.
    acceptable: list[Literal["answered", "refused"]] | None = None
    # What a string check can't verify; a human (later an LLM judge) reads it.
    manual_check: str = ""
    # Hard set only (None/[] on the old set). kind: the failure type the query
    # targets. also: the second FAQ a two-topic query needs. split: dev is
    # tuned on, test is looked at only at the end of the phase.
    kind: Literal["rare_term", "messy", "two_topic", "near_dup"] | None = None
    also: list[str] = []
    split: Literal["dev", "test"] | None = None

    @model_validator(mode="after")
    def _also_iff_two_topic(self) -> "Query":
        if bool(self.also) != (self.kind == "two_topic"):
            raise ValueError(f"{self.id}: `also` is set exactly when kind is two_topic")
        return self


def load_queries(path: Path = QUERIES_PATH) -> list[Query]:
    """All eval queries: answerable ones and no-answer ones (expected None)."""
    return load_jsonl(path, Query)


def tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS}


def keyword_rank(query: str, faqs: list[Faq]) -> list[str]:
    """All FAQ ids, most shared words first. sorted() is stable: ties keep FAQ order."""
    q = tokens(query)
    if not q:
        return [f.id for f in faqs]
    scores = [len(q & tokens(f.text)) / len(q) for f in faqs]
    order = sorted(range(len(faqs)), key=lambda i: -scores[i])
    return [faqs[i].id for i in order]


RRF_K = 60  # the constant from the RRF paper (Cormack et al. 2009)
RRF_TOP_N = 10  # ids each ranking hands to rrf(), like a retriever's top N


def rrf(
    rankings: list[list[str]], k: int = RRF_K, top_n: int | None = None
) -> list[str]:
    """Reciprocal rank fusion: merge rankings by summing 1 / (k + rank) per id.

    Uses ranks only, never scores, so keyword overlap (0-1 share of words) and
    cosine (0.6-0.8 here) need no common scale. An id missing from a ranking
    gets nothing from it. Bigger k flattens the curve: agreement between rankings
    counts more than one first place. Ties keep first-seen order.

    top_n: use only each ranking's first top_n ids, as a production retriever
    returns only its top N. Deep ranks are mostly noise, and with k=60 rank 25
    still earns 1/85, nearly half of rank 1's 1/61.
    """
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    if top_n is not None and top_n < 1:
        raise ValueError(f"top_n must be at least 1, got {top_n}")
    scores: dict[str, float] = {}  # dicts keep insertion order: first seen first
    for ranking in rankings:
        if len(set(ranking)) != len(ranking):
            raise ValueError(f"an id appears twice in one ranking: {ranking}")
        for rank, id_ in enumerate(ranking[:top_n], start=1):
            scores[id_] = scores.get(id_, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda i: -scores[i])  # stable: ties keep order


def keyword_matches(query: str, faqs: list[Faq]) -> list[str]:
    """keyword_rank() without the FAQs that share no word with the query.

    keyword_rank() returns every FAQ, so zero-overlap ones sit in file order:
    a position that means nothing. Fusion reads every position as signal, so
    give rrf() this instead.
    """
    q = tokens(query)
    hits = [f for f in faqs if q & tokens(f.text)]
    return keyword_rank(query, hits)


def rank_of(expected: str, ranking: list[str]) -> int | None:
    """1-based position of the expected id, None if absent."""
    return ranking.index(expected) + 1 if expected in ranking else None


def best_rank(ids: list[str], ranking: list[str]) -> int | None:
    """Best 1-based position among ids, None if none is ranked."""
    ranks = [r for r in (rank_of(i, ranking) for i in ids) if r is not None]
    return min(ranks, default=None)


def margin(expected: str, hits: list[tuple[str, float]]) -> float:
    """Expected FAQ's score minus the best wrong one's. Negative = it lost.

    Finer than rank: with every query at rank 1, margin still shows how close
    the wrong answer came.
    """
    right = next(s for i, s in hits if i == expected)
    wrong = max(s for i, s in hits if i != expected)
    return right - wrong


def best_threshold(
    answer_tops: list[float], refuse_tops: list[float]
) -> tuple[float, float]:
    """The top-score cutoff that best splits answer from refuse: (threshold, accuracy).

    Rule: answer when top score >= threshold. Tries every observed score, plus one
    just above the highest (refuse everything). Ties: the lowest threshold wins.
    """
    everything = answer_tops + refuse_tops
    candidates = sorted(everything) + [math.nextafter(max(everything), math.inf)]
    total = len(everything)

    def accuracy(t: float) -> float:
        right = sum(s >= t for s in answer_tops) + sum(s < t for s in refuse_tops)
        return right / total

    best = max(candidates, key=lambda t: (accuracy(t), -t))
    return best, accuracy(best)


def score(queries: list[Query], rankings: list[list[str]]) -> dict[str, float]:
    """Ranking quality over answerable queries only.

    A query's rank is its best-placed needed FAQ: expected or any `also` id. For
    two-topic queries which FAQ went in `expected` is arbitrary; both@3 checks
    that all of them made it.
    """
    ranks = [
        best_rank([q.expected, *q.also], r)
        for q, r in zip(queries, rankings, strict=True)
        if q.expected is not None
    ]
    n = len(ranks)
    return {
        "recall@1": sum(r == 1 for r in ranks) / n,
        f"recall@{K}": sum(r is not None and r <= K for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r is not None) / n,
    }


def both_at_k(queries: list[Query], rankings: list[list[str]]) -> float | None:
    """Share of two-topic queries with expected AND every `also` id in the top K.

    score() checks only `expected`, so it counts a two-topic query as solved when
    half the needed context is missing. None when there are no two-topic queries.
    """
    hits = [
        {q.expected, *q.also} <= set(r[:K])
        for q, r in zip(queries, rankings, strict=True)
        if q.kind == "two_topic"
    ]
    return sum(hits) / len(hits) if hits else None


@dataclass(frozen=True)
class ThresholdCost:
    """What one retrieval cut costs. Rule: refuse when top score < cut."""

    cut: float
    blocked: list[str]  # answerable queries refused: silent, the model never sees them
    let_through: list[str]  # refuse queries sent on to the LLM (layer 2 must refuse)
    calls_saved: int  # queries refused before the LLM, right or wrong


def threshold_cost(tops: dict[str, tuple[float, bool]], cut: float) -> ThresholdCost:
    """tops: query id -> (top score, answerable?). Ids in each list, lowest score first."""
    by_score = sorted(tops.items(), key=lambda kv: kv[1][0])
    blocked = [q for q, (s, a) in by_score if a and s < cut]
    through = [q for q, (s, a) in by_score if not a and s >= cut]
    saved = sum(s < cut for s, _ in tops.values())
    return ThresholdCost(cut, blocked, through, saved)
