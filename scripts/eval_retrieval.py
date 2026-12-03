"""Task 3/4: does search() find the right FAQ, and does it beat word overlap?

    uv run python scripts/eval_retrieval.py                 # with prefixes
    uv run python scripts/eval_retrieval.py --no-prefixes   # Task 4

Embeddings come from embed(), so they are cached: a rerun makes no API calls.
"""

import argparse
import math
import re
from pathlib import Path

from pydantic import BaseModel

from ai_lab.llm import embed
from ai_lab.vectors import search

FAQ_PATH = Path("data/faq.jsonl")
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


class Faq(BaseModel):
    id: str
    question: str
    answer: str

    @property
    def text(self) -> str:
        return f"{self.question}\n{self.answer}"


class Query(BaseModel):
    id: str
    query: str
    expected: str | None  # None: the FAQ has no answer, the bot should refuse
    lang: str
    note: str = ""


def load_jsonl[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    with open(path, encoding="utf-8") as f:
        return [model.model_validate_json(line) for line in f if line.strip()]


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-prefixes", action="store_true")
    args = parser.parse_args()
    prefixed = not args.no_prefixes

    faqs = load_jsonl(FAQ_PATH, Faq)
    everything = load_jsonl(QUERIES_PATH, Query)
    queries = [q for q in everything if q.expected is not None]
    no_answer = [q for q in everything if q.expected is None]
    ids = [f.id for f in faqs]

    doc_vecs = embed([f.text for f in faqs], kind="document", prefixed=prefixed)
    query_vecs = embed([q.query for q in queries], kind="query", prefixed=prefixed)

    emb_hits = [
        [(ids[i], s) for i, s in search(v, doc_vecs, k=len(faqs))] for v in query_vecs
    ]
    emb_rankings = [[i for i, _ in hits] for hits in emb_hits]
    margins = [
        margin(q.expected, h)
        for q, h in zip(queries, emb_hits, strict=True)
        if q.expected is not None
    ]
    kw_rankings = [keyword_rank(q.query, faqs) for q in queries]

    label = "embeddings" + ("" if prefixed else " (no prefixes)")
    print(f"{'method':<26}{'recall@1':>9}{'recall@3':>9}{'mrr':>7}")
    for name, rankings in (("keywords", kw_rankings), (label, emb_rankings)):
        s = score(queries, rankings)
        print(f"{name:<26}{s['recall@1']:9.2f}{s['recall@3']:9.2f}{s['mrr']:7.2f}")

    print(
        f"embedding margin: mean {sum(margins) / len(margins):+.3f}  "
        f"min {min(margins):+.3f}"
    )

    print(
        f"\n{'id':<4} {'lang':<10} {'exp':<4} {'kw':>3} {'emb':>3} {'margin':>7}"
        "  emb top 3"
    )
    for q, kw, emb, m in zip(queries, kw_rankings, emb_rankings, margins, strict=True):
        assert q.expected is not None
        flag = "" if rank_of(q.expected, emb) == 1 else "  <-"
        print(
            f"{q.id:<4} {q.lang:<10} {q.expected:<4} {rank_of(q.expected, kw):>3} "
            f"{rank_of(q.expected, emb):>3} {m:+7.3f}  {' '.join(emb[:K])}{flag}"
        )

    report_no_answer(queries, emb_hits, no_answer, faqs, prefixed)


def report_no_answer(
    queries: list[Query],
    emb_hits: list[list[tuple[str, float]]],
    no_answer: list[Query],
    faqs: list[Faq],
    prefixed: bool,
) -> None:
    """Can the top score tell 'has an answer' from 'has none'?"""
    if not no_answer:
        return
    ids = [f.id for f in faqs]
    doc_vecs = embed([f.text for f in faqs], kind="document", prefixed=prefixed)
    vecs = embed([q.query for q in no_answer], kind="query", prefixed=prefixed)
    none_hits = [[(ids[i], s) for i, s in search(v, doc_vecs, k=1)] for v in vecs]

    answer_tops = [h[0][1] for h in emb_hits]
    refuse_tops = [h[0][1] for h in none_hits]
    t, acc = best_threshold(answer_tops, refuse_tops)

    print(f"\nno-answer: {len(no_answer)} queries")
    print(f"answerable top score: {min(answer_tops):.3f} - {max(answer_tops):.3f}")
    print(f"no-answer  top score: {min(refuse_tops):.3f} - {max(refuse_tops):.3f}")
    print(f"best threshold {t:.3f}: accuracy {acc:.2f}")

    print("\nall queries by top score (A = should answer, R = should refuse)")
    rows = [
        (s, "A", q.id, h[0][0], q.query)
        for q, h, s in zip(queries, emb_hits, answer_tops, strict=True)
    ]
    rows += [
        (s, "R", q.id, h[0][0], f"{q.query}  [{q.note}]")
        for q, h, s in zip(no_answer, none_hits, refuse_tops, strict=True)
    ]
    for s, want, qid, top, text in sorted(rows, reverse=True):
        got = "A" if s >= t else "R"
        flag = "" if got == want else "  <- wrong"
        print(f"{s:.3f} {want} {qid:<4} {top:<4} {text}{flag}")


if __name__ == "__main__":
    main()
