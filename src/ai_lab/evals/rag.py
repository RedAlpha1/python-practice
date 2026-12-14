"""Score one RAG answer against its labelled eval query. Pure: no API, no database.

Five metrics per case, None where one doesn't apply, plus `failure`: the first
pipeline stage that went wrong. Stages are checked in pipeline order, so a miss
upstream is never blamed on a stage downstream: if retrieval didn't find the
right FAQ, a wrong answer is a retrieval failure, not an answer failure.
"""

import hashlib
import json
import logging
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

from ai_lab.evals.retrieval import Query
from ai_lab.llm import LLMError, call_context
from ai_lab.rag import (
    SUPPORT_LINE,
    Outcome,
    RagAnswer,
    RagResult,
    RagUnavailable,
    Source,
)

logger = logging.getLogger(__name__)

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


def model_text(result: RagResult) -> str:
    """The part of the reply the model wrote: without the support line code adds."""
    return result.answer.answer.replace(SUPPORT_LINE, "").strip()


# Romanised Hindi has no fixed spelling. Each pattern folds one word's spellings
# into one form, applied to the reply and the key facts alike, so a class of
# misses is fixed, not one spelling. Added after the first run (q01 wrote
# "7 tareek"); see Document/rag.md.
_SPELLINGS = (
    (re.compile(r"\bt[ae]+r[ie]+kh?\b"), "tareekh"),
)  # tareekh tareek tarikh tarik


def normalize(text: str) -> str:
    out = text.casefold()
    for pattern, canonical in _SPELLINGS:
        out = pattern.sub(canonical, out)
    return out


def contains_any(text: str, phrases: list[str]) -> bool:
    """A phrase must start at a word boundary: "7th" must not match inside "27th".
    Only the left side is checked, so plurals still match ("festival" in
    "festivals", "store" in "stores")."""
    low = normalize(text)
    return any(re.search(r"(?<!\w)" + re.escape(normalize(f)), low) for f in phrases)


# Outcomes where the reply text came from the model. The rest show FALLBACK,
# fixed text whose language says nothing about the model.
MODEL_WROTE: tuple[Outcome, ...] = ("answered", "refused")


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
    # answered, and the query has a manual_check a string can't verify
    needs_manual_check: bool = False


def score_case(query: Query, result: RagResult) -> CaseScore:
    answerable = query.expected is not None
    answered = result.outcome == "answered"
    retrieved = [s.faq_id for s in result.sources]

    retrieval_hit = query.expected in retrieved if answerable else None
    if query.acceptable is not None:
        decision_correct = ("answered" if answered else "refused") in query.acceptable
    else:
        decision_correct = answered == answerable

    answer_correct = citation_correct = None
    if answerable and retrieval_hit and answered:
        answer_correct = contains_any(model_text(result), query.key_facts)
        citation_correct = query.expected in result.answer.citations

    language_ok = None
    if result.outcome in MODEL_WROTE:
        language_ok = detect_language(model_text(result)) == query.lang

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
        needs_manual_check=answered and bool(query.manual_check),
    )


# Where variation matters: the 4 near-domain queries in the 0.62-0.687 band,
# and q01, the weakest real question. They get --runs runs; the rest get 1.
VARIED = ("q01", "n05", "n07", "n08", "n09")


# --- cache ---------------------------------------------------------------------------

CACHE_PATH = Path("data/evals/cache/rag.jsonl")

# {"key", "id", "query", "run", "prompt_version", "model", "outcome",
#  "answer": {...}, "sources": [{...}, ...]}
CacheEntry = dict[str, Any]


def cache_key(
    query_text: str,
    run: int,
    *,
    prompt_version: str,
    model: str,
    embed_model: str,
    threshold: float,
    k: int,
    corpus: str | None = None,
) -> str:
    """Change anything that can change the result and the key changes.

    Beyond the prompt and the model: the embedding model, k and the threshold
    decide what is retrieved and whether the LLM is called at all. The run
    number is in it so --runs 3 makes 3 real calls.
    """
    payload = {
        "query": query_text,
        "run": run,
        "prompt_version": prompt_version,
        "model": model,
        "embed_model": embed_model,
        "threshold": threshold,
        "k": k,
    }
    # Searched somewhere other than faq_chunks (the poisoned copy). Only added
    # when set, so keys of the existing clean-corpus results don't change.
    if corpus is not None:
        payload["corpus"] = corpus
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def to_entry(
    key: str,
    query: Query,
    run: int,
    result: RagResult,
    *,
    prompt_version: str,
    model: str,
) -> CacheEntry:
    return {
        "key": key,
        "id": query.id,
        "query": query.query,
        "run": run,
        "prompt_version": prompt_version,
        "model": model,
        "outcome": result.outcome,
        "answer": result.answer.model_dump(mode="json"),
        "sources": [s.model_dump(mode="json") for s in result.sources],
        "rejected": result.rejected.model_dump(mode="json")
        if result.rejected
        else None,
    }


def from_entry(entry: CacheEntry) -> RagResult:
    return RagResult(
        answer=RagAnswer.model_validate(entry["answer"]),
        outcome=entry["outcome"],
        sources=tuple(Source.model_validate(s) for s in entry["sources"]),
        rejected=RagAnswer.model_validate(entry["rejected"])
        if entry.get("rejected")
        else None,
    )


def load_cache(path: Path = CACHE_PATH) -> dict[str, CacheEntry]:
    """key -> entry. Unreadable lines are skipped with a warning, not fatal: a
    crash mid-write leaves at most one broken last line."""
    if not path.exists():
        return {}
    cache: dict[str, CacheEntry] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
            cache[entry["key"]] = entry
        except (json.JSONDecodeError, KeyError, TypeError):
            logger.warning("skipping %s line %d: not a cache entry", path, lineno)
    return cache


def append_entry(entry: CacheEntry, path: Path = CACHE_PATH) -> None:
    """One line per result, written as soon as it arrives: a run stopped by the
    daily quota keeps everything it finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# --- plan and run ---------------------------------------------------------------------


@dataclass(frozen=True)
class PlannedCase:
    query: Query
    run: int
    key: str


def make_plan(
    queries: list[Query],
    runs: int,
    varied: tuple[str, ...],
    *,
    prompt_version: str,
    model: str,
    embed_model: str,
    threshold: float,
    k: int,
    corpus: str | None = None,
) -> list[PlannedCase]:
    """One case per (query, run): `runs` runs for ids in `varied`, 1 for the rest."""
    plan = []
    for q in queries:
        for run in range(runs if q.id in varied else 1):
            key = cache_key(
                q.query,
                run,
                prompt_version=prompt_version,
                model=model,
                embed_model=embed_model,
                threshold=threshold,
                k=k,
                corpus=corpus,
            )
            plan.append(PlannedCase(q, run, key))
    return plan


AnswerFn = Callable[[str], RagResult]


# Outcomes where answer() returned before calling the LLM: no pacing needed.
NO_LLM_CALL: tuple[Outcome, ...] = ("refused:low_score", "fallback:no_sources")


def run_missing(
    plan: list[PlannedCase],
    cache: dict[str, CacheEntry],
    answer_fn: AnswerFn,
    *,
    prompt_version: str,
    model: str,
    path: Path = CACHE_PATH,
    rpm: int = 0,
    max_wait: float = 120.0,
    sleep: Callable[[float], None] = time.sleep,
    progress: Callable[[PlannedCase, RagResult], None] | None = None,
) -> str | None:
    """Answer every planned case not in the cache, saving each one at once.

    Returns None when everything is done, or why it stopped.

    - rpm > 0: after each case that called the LLM, wait so calls stay under
      `rpm` per minute (the free tier allows 15).
    - A 429 asking to wait at most `max_wait` seconds is the per-minute limit:
      wait that long and retry the same case (up to 3 times).
    - A 429 with a longer or unknown wait is the daily quota: stop, and say to
      rerun tomorrow. Any other RagUnavailable stops too: the next case would
      fail the same way.
    """
    gap = 60.0 / rpm if rpm > 0 else 0.0
    for case in plan:
        if case.key in cache:
            continue
        q = case.query
        where = f"{q.id} run {case.run}"
        result: RagResult | None = None
        for attempt in range(4):
            try:
                with call_context(feature="rag_eval", case=q.id, run=case.run):
                    result = answer_fn(q.query)
                break
            except RagUnavailable as e:
                cause = e.__cause__
                if not (isinstance(cause, LLMError) and cause.status == 429):
                    return f"{e.stage} unavailable at {where}: {cause}. Rerun later"
                wait = cause.retry_after
                if wait is None or wait > max_wait or attempt == 3:
                    return f"quota hit at {where} ({e.stage}): rerun tomorrow"
                logger.warning("rate limited at %s: waiting %.0fs", where, wait + 1)
                sleep(wait + 1)
        assert result is not None  # every other path above returned
        entry = to_entry(
            case.key, q, case.run, result, prompt_version=prompt_version, model=model
        )
        cache[case.key] = entry
        append_entry(entry, path)
        if progress:
            progress(case, result)
        if gap and result.outcome not in NO_LLM_CALL:
            sleep(gap)
    return None


# --- summary --------------------------------------------------------------------------

METRICS = (
    "retrieval_hit",
    "decision_correct",
    "answer_correct",
    "citation_correct",
    "language_ok",
)


@dataclass(frozen=True)
class Summary:
    cases: int
    rates: dict[str, tuple[int, int]]  # metric -> (true, applicable)
    failures: Counter[str]  # stage -> count; cases with no failure not counted
    outcomes: Counter[str]


def summarize(scores: list[CaseScore]) -> Summary:
    """Each metric over the cases where it applies (None is left out, not False)."""
    assert {f.name for f in fields(CaseScore)} >= set(METRICS)
    rates = {}
    for m in METRICS:
        values = [getattr(s, m) for s in scores if getattr(s, m) is not None]
        rates[m] = (sum(values), len(values))
    return Summary(
        cases=len(scores),
        rates=rates,
        failures=Counter(s.failure for s in scores if s.failure),
        outcomes=Counter(s.outcome for s in scores),
    )
