"""Score one RAG answer against its labelled eval query. Pure: no API, no database.

Five metrics per case, None where one doesn't apply, plus `failure`: the first
pipeline stage that went wrong. Stages are checked in pipeline order, so a miss
upstream is never blamed on a stage downstream: if retrieval didn't find the
right FAQ, a wrong answer is a retrieval failure, not an answer failure.
"""

import re
from dataclasses import dataclass
from typing import Literal

from ai_lab.evals.retrieval import Query
from ai_lab.rag import SUPPORT_LINE, Outcome, RagResult

Language = Literal["devanagari", "hinglish", "english"]  # same labels as Query.lang
Stage = Literal["retrieval", "decision", "answer", "citation", "language"]

# Common Hindi words written in Latin script. One is enough to call a reply
# Hinglish: English replies almost never contain them. Left out on purpose:
# words that are also English ("bare", "to", "is", "main").
HINGLISH_MARKERS = frozenset(
    [
        "hai",
        "hain",
        "nahi",
        "nahin",
        "kya",
        "ke",
        "ki",
        "ka",
        "ko",
        "mein",
        "aap",
        "aapko",
        "karein",
        "karo",
        "kar",
        "karke",
        "se",
        "par",
        "ho",
        "hoga",
        "milega",
        "milta",
        "milti",
        "sakte",
        "sakta",
        "sakti",
        "yeh",
        "woh",
        "iske",
        "uske",
        "baare",
        "batata",
        "jaati",
        "jaata",
        "aati",
        "aata",
        "di",
        "diya",
        "toh",
        "bhi",
        "aur",
        "ya",
        "haan",
        "ji",
        "chahiye",
        "wala",
        "wali",
        "hota",
        "hoti",
        "tareekh",
        "mahine",
    ]
)
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_WORD = re.compile(r"[a-z]+")


def detect_language(text: str) -> Language:
    """A rough guess, good enough to catch "Hinglish question, English reply".

    1. Any Devanagari character -> devanagari (even mixed with Latin).
    2. Any Hinglish marker word -> hinglish.
    3. Otherwise english.

    Known misses: Hinglish made only of English words ("Settings open karo" is
    caught by "karo", but "Settings, then Phone Number" is english); an English
    reply that quotes a Hindi word; romanised Hindi using a word not in the list.
    """
    if _DEVANAGARI.search(text):
        return "devanagari"
    words = set(_WORD.findall(text.lower()))
    return "hinglish" if words & HINGLISH_MARKERS else "english"


def _model_text(result: RagResult) -> str:
    """The part of the reply the model wrote: without the support line code adds."""
    return result.answer.answer.replace(SUPPORT_LINE, "").strip()


def _has_key_fact(text: str, facts: list[str]) -> bool:
    low = text.casefold()
    return any(f.casefold() in low for f in facts)


# Outcomes where the reply text came from the model. The rest show FALLBACK,
# fixed text whose language says nothing about the model.
_MODEL_WROTE: tuple[Outcome, ...] = ("answered", "refused")


@dataclass(frozen=True)
class CaseScore:
    id: str
    outcome: Outcome
    heldout: bool
    # expected FAQ among the retrieved sources. None: refuse query, no right FAQ
    retrieval_hit: bool | None
    # answered if answerable, didn't answer if not. Any non-"answered" outcome
    # counts as not answering: the user saw a refusal or FALLBACK either way.
    decision_correct: bool
    # a key fact in the reply. None unless answerable, retrieved and answered:
    # earlier failures are not blamed on the answer.
    answer_correct: bool | None
    # expected FAQ id cited. Same applicability as answer_correct.
    citation_correct: bool | None
    # model-written reply in the query's language. None for fixed FALLBACK text.
    language_ok: bool | None
    failure: Stage | None  # first stage that failed, in pipeline order


def score_case(query: Query, result: RagResult) -> CaseScore:
    answerable = query.expected is not None
    answered = result.outcome == "answered"
    retrieved = [s.faq_id for s in result.sources]

    retrieval_hit = query.expected in retrieved if answerable else None
    decision_correct = answered == answerable

    answer_correct = citation_correct = None
    if answerable and retrieval_hit and answered:
        answer_correct = _has_key_fact(_model_text(result), query.key_facts)
        citation_correct = query.expected in result.answer.citations

    language_ok = None
    if result.outcome in _MODEL_WROTE:
        language_ok = detect_language(_model_text(result)) == query.lang

    failure: Stage | None = None
    if retrieval_hit is False:
        failure = "retrieval"
    elif not decision_correct:
        failure = "decision"
    elif answer_correct is False:
        failure = "answer"
    elif citation_correct is False:
        failure = "citation"
    elif language_ok is False:
        failure = "language"

    return CaseScore(
        id=query.id,
        outcome=result.outcome,
        heldout=query.heldout,
        retrieval_hit=retrieval_hit,
        decision_correct=decision_correct,
        answer_correct=answer_correct,
        citation_correct=citation_correct,
        language_ok=language_ok,
        failure=failure,
    )
