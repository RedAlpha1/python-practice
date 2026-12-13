"""Retrieval eval: the query set and the scoring math. No I/O beyond reading data.

Scripts (eval_retrieval, parity_pg, hnsw_experiment) import from here, never
from each other.
"""

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ai_lab.faq import Faq, load_jsonl

QUERIES_PATH = Path("data/evals/retrieval.jsonl")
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


def rank_of(expected: str, ranking: list[str]) -> int | None:
    """1-based position of the expected id, None if absent."""
    return ranking.index(expected) + 1 if expected in ranking else None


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
    """Ranking quality over answerable queries only."""
    ranks = [
        rank_of(q.expected, r)
        for q, r in zip(queries, rankings, strict=True)
        if q.expected is not None
    ]
    n = len(ranks)
    return {
        "recall@1": sum(r == 1 for r in ranks) / n,
        f"recall@{K}": sum(r is not None and r <= K for r in ranks) / n,
        "mrr": sum(1 / r for r in ranks if r is not None) / n,
    }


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
