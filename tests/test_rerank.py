"""Rerankers: FAQ candidates in, FAQ ids out, best first. Never an error."""

import json
from pathlib import Path

import pytest

from ai_lab import rerank as R
from ai_lab.faq import Faq
from ai_lab.llm import LLMError, LLMResponse, StructuredOutputError

FAQS = [
    Faq(id="f01", question="How do I apply?", answer="Tap Apply."),
    Faq(id="f05", question="When is salary paid?", answer="On the 7th."),
    Faq(id="f09", question="Which cities?", answer="Pune and Mumbai."),
    Faq(id="f24", question="Change bank details?", answer="Go to Profile."),
]
IDS = [f.id for f in FAQS]


# --- cross-encoder -------------------------------------------------------------


class FakeScorer:
    """Stands in for the model: a fixed score per FAQ text, records each batch."""

    def __init__(self, scores: dict[str, float]):
        self.scores = scores
        self.batches: list[list[tuple[str, str]]] = []

    def __call__(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.batches.append(pairs)
        return [self.scores[text.split("\n")[0]] for _, text in pairs]


def test_cross_encoder_orders_by_score_in_one_batch():
    scorer = FakeScorer(
        {
            "How do I apply?": 0.1,
            "When is salary paid?": 3.0,
            "Which cities?": -2.0,
            "Change bank details?": 1.5,
        }
    )
    ce = R.CrossEncoderReranker(score_fn=scorer)

    assert ce.rerank("paise kab", FAQS) == ["f05", "f24", "f01", "f09"]
    assert len(scorer.batches) == 1  # all pairs at once
    assert scorer.batches[0][0] == ("paise kab", FAQS[0].text)


def test_cross_encoder_ties_keep_input_order():
    scorer = FakeScorer({f.question: 1.0 for f in FAQS})

    assert R.CrossEncoderReranker(score_fn=scorer).rerank("q", FAQS) == IDS


def test_cross_encoder_no_candidates_no_call():
    scorer = FakeScorer({})

    assert R.CrossEncoderReranker(score_fn=scorer).rerank("q", []) == []
    assert scorer.batches == []


def test_cross_encoder_scorer_error_returns_input_order():
    def broken(pairs):
        raise RuntimeError("oom")

    assert R.CrossEncoderReranker(score_fn=broken).rerank("q", FAQS) == IDS


# --- LLM -----------------------------------------------------------------------


def usage() -> LLMResponse:
    return LLMResponse(
        text="",
        input_tokens=1,
        output_tokens=1,
        thinking_tokens=0,
        finish_reason="stop",
        model="m",
        latency_ms=300,
        first_token_ms=None,
    )


class FakeAsk:
    def __init__(self, ids: list[str] | None = None, error: Exception | None = None):
        self.ids = ids or []
        self.error = error
        self.calls: list[dict] = []

    def __call__(self, prompt, schema, system=None, **kw):
        self.calls.append({"prompt": prompt, "system": system, **kw})
        if self.error:
            raise self.error
        return schema(ids=self.ids), usage()


@pytest.fixture(autouse=True)
def fresh_cache():
    R.clear_memo()
    yield
    R.clear_memo()


def llm(ask: FakeAsk, **kw) -> R.LlmReranker:
    return R.LlmReranker(ask_fn=ask, **kw)


def prompt_order(prompt: str) -> list[str]:
    return [
        line.split('"')[1]
        for line in prompt.splitlines()
        if line.startswith("<faq id=")
    ]


def test_llm_returns_the_model_order():
    ask = FakeAsk(["f05", "f24", "f01", "f09"])

    assert llm(ask).rerank("paise kab", FAQS) == ["f05", "f24", "f01", "f09"]


def test_llm_calls_at_temperature_zero_with_every_candidate_once():
    ask = FakeAsk(IDS)

    llm(ask, model="m1").rerank("paise kab", FAQS)

    call = ask.calls[0]
    assert call["temperature"] == 0.0 and call["model"] == "m1"
    assert sorted(prompt_order(call["prompt"])) == sorted(IDS)
    assert "<message>\npaise kab\n</message>" in call["prompt"]
    assert "When is salary paid?" in call["prompt"]


def test_llm_shuffle_does_not_depend_on_the_input_order():
    """Same candidate set, any retrieval order: same prompt. Position bias can't
    follow retrieval rank, and A2/B2 share cache entries."""
    a, b = FakeAsk(IDS), FakeAsk(IDS)

    llm(a).rerank("paise kab", FAQS)
    R.clear_memo()
    llm(b).rerank("paise kab", list(reversed(FAQS)))

    assert a.calls[0]["prompt"] == b.calls[0]["prompt"]


def test_llm_shuffle_is_fixed_per_query_and_differs_across_queries():
    orders = set()
    for q in ("q1", "q2", "q3", "q4", "q5"):
        ask = FakeAsk(IDS)
        llm(ask).rerank(q, FAQS)
        orders.add(tuple(prompt_order(ask.calls[0]["prompt"])))
        R.clear_memo()
        again = FakeAsk(IDS)
        llm(again).rerank(q, FAQS)
        assert prompt_order(again.calls[0]["prompt"]) == prompt_order(
            ask.calls[0]["prompt"]
        )
    assert len(orders) > 1


def test_llm_missing_ids_go_last_in_input_order():
    ask = FakeAsk(["f09"])

    assert llm(ask).rerank("q", FAQS) == ["f09", "f01", "f05", "f24"]


@pytest.mark.parametrize(
    "bad",
    [["f05", "f99"], ["f05", "f05", "f01"]],
    ids=["unknown id", "repeated id"],
)
def test_llm_invalid_ids_return_input_order(bad):
    result = llm(FakeAsk(bad)).rerank_detailed("q", FAQS)

    assert result.ids == IDS
    assert result.error is not None


@pytest.mark.parametrize(
    "error",
    [
        LLMError("quota", status=429),
        StructuredOutputError("x", raw="{"),
        RuntimeError(),
    ],
)
def test_llm_any_error_returns_input_order_and_is_not_cached(error):
    ask = FakeAsk(error=error)

    assert llm(ask).rerank("q", FAQS) == IDS
    assert llm(ask).rerank("q", FAQS) == IDS
    assert len(ask.calls) == 2


def test_llm_no_candidates_no_call():
    ask = FakeAsk(IDS)

    assert llm(ask).rerank("q", []) == []
    assert ask.calls == []


def test_llm_second_call_is_cached_in_memory():
    ask = FakeAsk(["f05", "f24", "f01", "f09"])

    first = llm(ask).rerank_detailed("q", FAQS)
    second = llm(ask).rerank_detailed("q", FAQS)

    assert len(ask.calls) == 1
    assert second.cached and not first.cached
    assert second.ids == first.ids and second.call_ms == first.call_ms == 300


def test_llm_disk_cache_and_key(tmp_path: Path):
    path = tmp_path / "rerank.jsonl"
    llm(FakeAsk(["f05", "f24", "f01", "f09"]), cache_path=path).rerank("q", FAQS)
    R.clear_memo()
    ask = FakeAsk(IDS)

    assert llm(ask, cache_path=path).rerank("q", FAQS)[0] == "f05"
    assert ask.calls == []
    # Different candidates (or FAQ text) = different key.
    edited = [*FAQS[:3], Faq(id="f24", question="Changed?", answer="x")]
    llm(ask, cache_path=path).rerank("q", edited)
    assert len(ask.calls) == 1

    entry = json.loads(path.read_text().splitlines()[0])
    assert entry["query"] == "q" and entry["ids"] == ["f05", "f24", "f01", "f09"]
    assert entry["prompt_version"] == R.PROMPT_VERSION


def test_rerankers_share_one_signature():
    for reranker in (
        R.CrossEncoderReranker(score_fn=FakeScorer({f.question: 0.0 for f in FAQS})),
        llm(FakeAsk(IDS)),
    ):
        assert reranker.rerank("q", FAQS) == IDS
