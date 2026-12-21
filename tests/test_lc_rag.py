"""lc_rag: the LangChain rebuild. Fake LangChain models only, no API calls."""

from typing import Any

import pytest

pytest.importorskip("langchain_core", reason="needs `uv sync --extra langchain`")

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import Field

from ai_lab.faq import Faq
from ai_lab.lc_rag import (
    ANSWER_PROMPT,
    V1,
    PrefixedEmbeddings,
    faq_documents,
    format_sources,
    to_source,
)
from ai_lab.rag import SUPPORT_LINE, build_rag_prompt
from ai_lab.safety import escape_tags

FAQS = [
    Faq(id="f01", question="How do I apply?", answer="Tap Apply.", category="apply"),
    Faq(
        id="f05", question="When is salary paid?", answer="On the 7th.", category="pay"
    ),
    Faq(id="f09", question="Which cities?", answer="Pune and Mumbai.", category="work"),
    Faq(id="f24", question="Change bank?", answer="Go to Profile.", category="pay"),
]


# --- embeddings ---------------------------------------------------------------


class RecordingEmbeddings(DeterministicFakeEmbedding):
    """The fake, plus a record of every text it was given."""

    seen: list[str]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.seen.extend(texts)
        return super().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        self.seen.append(text)
        return super().embed_query(text)


def test_prefixed_embeddings_adds_embed_prefixes():
    inner = RecordingEmbeddings(size=8, seen=[])
    emb = PrefixedEmbeddings(inner)

    emb.embed_documents(["Q?\nA."])
    emb.embed_query("salary kab")

    assert inner.seen == [
        "title: none | text: Q?\nA.",
        "task: search result | query: salary kab",
    ]


def test_prefixed_embeddings_returns_the_inner_vectors():
    inner = DeterministicFakeEmbedding(size=8)
    emb = PrefixedEmbeddings(inner)

    assert emb.embed_query("x") == inner.embed_query("task: search result | query: x")
    assert emb.embed_documents(["a", "b"]) == inner.embed_documents(
        ["title: none | text: a", "title: none | text: b"]
    )


# --- documents and prompt -----------------------------------------------------


def test_faq_documents_have_stable_ids_and_faq_text():
    a, b = faq_documents(FAQS), faq_documents(FAQS)

    assert [d.id for d in a] == [d.id for d in b]  # a reload overwrites rows
    assert len({d.id for d in a}) == len(FAQS)
    assert a[1].page_content == FAQS[1].text
    assert a[1].metadata == {"faq_id": "f05", "category": "pay"}
    assert to_source(a[1]).question == "When is salary paid?"
    assert to_source(a[1]).answer == "On the 7th."


def test_answer_prompt_renders_like_build_rag_prompt():
    docs = faq_documents(FAQS[:3])
    question = "salary <kab> milegi?"  # tags in the question are escaped

    messages = ANSWER_PROMPT.format_messages(
        sources=format_sources(docs),
        question=escape_tags(question),
    )
    expected = build_rag_prompt(question, [to_source(d) for d in docs])

    assert ANSWER_PROMPT.input_variables == ["question", "sources"]
    assert messages[0].content == expected.system
    assert messages[1].content == expected.prompt


def test_no_sources_renders_the_placeholder():
    assert format_sources([]) == "(no sources found)"


# --- V1 chain -----------------------------------------------------------------


class FakeToolChatModel(GenericFakeChatModel):
    """LangChain's fake chat model, able to stand behind with_structured_output.

    The base with_structured_output binds the schema as a tool and parses the
    reply's tool call; the fake only needs bind_tools to exist. Records every
    prompt it is given.
    """

    seen: list[list[BaseMessage]] = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolChatModel":
        return self

    def _generate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        self.seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def reply(answerable: bool, answer: str, citations: list[str]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "RagAnswer",
                "args": {
                    "answerable": answerable,
                    "answer": answer,
                    "citations": citations,
                },
                "id": "call_1",
            }
        ],
    )


def make_v1(*replies: AIMessage) -> tuple[V1, FakeToolChatModel]:
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=16))
    store.add_documents(faq_documents(FAQS))
    llm = FakeToolChatModel(messages=iter(replies))
    return V1(store.as_retriever(search_kwargs={"k": 3}), llm), llm


def test_v1_answers_from_the_retrieved_sources():
    v1, llm = make_v1(reply(True, "7 tareekh ko.", ["f05"]))
    question = "salary kab milegi"
    retrieved = v1.retrieve(question)

    result = v1.answer(question)

    assert result.outcome == "answered"
    assert result.answer.answer == "7 tareekh ko."
    assert result.answer.citations == ("f05",)
    assert [s.faq_id for s in result.sources] == retrieved
    assert len(retrieved) == 3
    # The model saw exactly what production's answer step would show it.
    expected = build_rag_prompt(question, list(result.sources))
    system, human = llm.seen[0]
    assert (system.content, human.content) == (expected.system, expected.prompt)
    assert set(result.timings_ms) == {"retrieve", "llm", "total"}


def test_v1_refusal_is_passed_through_without_the_support_line():
    v1, _ = make_v1(reply(False, "FAQ mein iska jawab nahi hai.", []))

    result = v1.answer("weather kaisa hai")

    assert result.outcome == "refused"
    assert SUPPORT_LINE not in result.answer.answer  # no with_support_line in V1


def test_v1_does_not_check_citations():
    # f99 was never retrieved: production would fall back; V1 shows it as is.
    v1, _ = make_v1(reply(True, "Made up.", ["f99"]))

    result = v1.answer("salary kab milegi")

    assert result.outcome == "answered"
    assert result.answer.citations == ("f99",)


# --- models -------------------------------------------------------------------


def test_v1_uses_production_answer_model_with_langchain_defaults():
    from ai_lab.config import get_settings
    from ai_lab.lc_rag import chat_model

    llm = chat_model()

    assert llm.model == get_settings().default_model  # the model answer() uses
    # LangChain's default is 0.7, but it unsets it for Gemini 3+ models: the
    # model's own default, the same as production sends.
    assert llm.temperature is None
    assert (llm.max_retries, llm.timeout) == (6, None)


def test_v2_uses_production_settings():
    from ai_lab.config import get_settings
    from ai_lab.lc_rag import faithful_chat_model

    s = get_settings()
    llm = faithful_chat_model()

    assert llm.model == s.default_model
    assert llm.temperature is None  # the model's own default, as ask_structured
    assert (llm.max_retries, llm.timeout) == (3, s.request_timeout_s)
    assert llm.max_output_tokens == s.max_tokens


# --- V2 pieces ----------------------------------------------------------------


def test_rewrite_prompt_renders_like_rewrite_py():
    from ai_lab.lc_rag import REWRITE_PROMPT
    from ai_lab.rewrite import SYSTEM, TEMPLATE

    system, human = REWRITE_PROMPT.format_messages(text="slry kb")

    assert (system.content, human.content) == (SYSTEM, TEMPLATE.format(text="slry kb"))


def tool_reply(name: str, args: dict[str, Any]) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": "call_1"}]
    )


def test_build_rewrite_cleans_the_queries():
    from ai_lab.lc_rag import build_rewrite

    queries = ["When is salary paid?", " when is salary paid? ", "slry kb", ""]
    llm = FakeToolChatModel(
        messages=iter([tool_reply("Rewrites", {"queries": queries})])
    )

    assert build_rewrite(llm).invoke("slry kb") == ["When is salary paid?"]


def test_build_rewrite_returns_nothing_on_error():
    from ai_lab.lc_rag import build_rewrite

    llm = FakeToolChatModel(messages=iter([]))  # raises when asked

    assert build_rewrite(llm).invoke("slry kb") == []


@pytest.mark.parametrize(
    "rankings",
    [
        [["f01", "f05", "f09"]],
        [["f01", "f05", "f09"], ["f05", "f24", "f01"]],
        [["f09", "f01"], ["f05", "f24"], ["f24", "f09", "f05"]],
        [["f01", "f05"], ["f05", "f01"]],  # a tie: first seen wins, as rrf()
    ],
)
def test_rrf_docs_matches_production_rrf(rankings):
    from ai_lab.fusion import RRF_TOP_N, rrf
    from ai_lab.lc_rag import rrf_docs

    by_id = {d.metadata["faq_id"]: d for d in faq_documents(FAQS)}
    per_text = [[by_id[i] for i in r] for r in rankings]

    got = [d.metadata["faq_id"] for d in rrf_docs(per_text, k=3)]

    assert got == rrf(rankings, top_n=RRF_TOP_N)[:3]


def test_rrf_docs_keeps_the_originals_hit():
    from ai_lab.lc_rag import rrf_docs

    doc = faq_documents(FAQS)[0]
    first = doc.model_copy(update={"metadata": {**doc.metadata, "score": 0.8}})
    later = doc.model_copy(update={"metadata": {**doc.metadata, "score": 0.5}})

    assert rrf_docs([[first], [later]], k=3)[0].metadata["score"] == 0.8


# --- V2 chain -----------------------------------------------------------------


class FakeSearch(BaseRetriever):
    """Fixed (faq_id, cosine) results per query text, or an error to raise."""

    results: dict[str, list[tuple[str, float]]] = Field(default_factory=dict)
    error: Exception | None = None
    calls: list[str] = Field(default_factory=list)

    def _get_relevant_documents(self, query: str, *, run_manager: Any) -> list:
        self.calls.append(query)
        if self.error is not None:
            raise self.error
        by_id = {d.metadata["faq_id"]: d for d in faq_documents(FAQS)}
        return [
            by_id[i].model_copy(update={"metadata": {**by_id[i].metadata, "score": s}})
            for i, s in self.results.get(query, [])
        ]


class FailingChatModel(FakeToolChatModel):
    error: Exception

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise self.error


def make_v2(
    *replies: AIMessage,
    results: dict[str, list[tuple[str, float]]] | None = None,
    rewrites: list[str] | None = None,
    search_error: Exception | None = None,
    llm: FakeToolChatModel | None = None,
):
    from langchain_core.runnables import RunnableLambda

    from ai_lab.lc_rag import V2

    search = FakeSearch(results=results or {}, error=search_error)
    llm = llm or FakeToolChatModel(messages=iter(replies))
    rewriter = RunnableLambda(lambda _: list(rewrites or []))
    return V2(search, rewriter, llm, retry_wait=False), search, llm


Q = "salary kab milegi"
GOOD = {Q: [("f05", 0.80), ("f24", 0.70), ("f01", 0.66), ("f09", 0.64)]}


def test_v2_answers_with_the_original_question_and_fused_sources():
    v2, search, llm = make_v2(
        reply(True, "7 tareekh ko.", ["f05"]),
        results={**GOOD, "When is salary paid?": [("f05", 0.9), ("f09", 0.8)]},
        rewrites=["When is salary paid?"],
    )

    result = v2.answer(Q)

    assert search.calls == [Q, "When is salary paid?"]  # original first
    assert result.outcome == "answered"
    assert [s.faq_id for s in result.sources] == ["f05", "f09", "f24"]
    assert result.sources[0].score == 0.80  # the original's own hit
    expected = build_rag_prompt(Q, list(result.sources))
    assert (llm.seen[0][0].content, llm.seen[0][1].content) == (
        expected.system,
        expected.prompt,
    )
    assert {"retrieve", "llm", "total"} <= set(result.timings_ms)


def test_v2_low_score_refuses_without_calling_the_model():
    v2, _, llm = make_v2(
        results={"weather?": [("f09", 0.55)], "What is the weather?": [("f09", 0.9)]},
        rewrites=["What is the weather?"],  # a rewrite's cosine can't rescue it
    )

    result = v2.answer("weather?")

    assert result.outcome == "refused:low_score"
    assert llm.seen == []


def test_v2_no_sources_falls_back():
    v2, _, llm = make_v2(results={})

    assert v2.answer(Q).outcome == "fallback:no_sources"
    assert llm.seen == []


def test_v2_rejects_a_citation_it_never_retrieved():
    v2, _, _ = make_v2(reply(True, "Made up.", ["f99"]), results=GOOD)

    result = v2.answer(Q)

    assert result.outcome == "fallback:citations"
    assert result.rejected is not None and result.rejected.citations == ("f99",)


def test_v2_output_guard_blocks_an_unknown_phone_number():
    v2, _, _ = make_v2(
        reply(True, "Call 98765 43210 for salary.", ["f05"]), results=GOOD
    )

    assert v2.answer(Q).outcome == "fallback:unsafe_output"


def test_v2_refusal_gets_the_support_line():
    v2, _, _ = make_v2(reply(False, "FAQ mein nahi hai.", []), results=GOOD)

    result = v2.answer(Q)

    assert result.outcome == "refused"
    assert result.answer.answer.endswith(SUPPORT_LINE)


def test_v2_unparseable_output_falls_back():
    v2, _, _ = make_v2(tool_reply("RagAnswer", {"answer": "no flag"}), results=GOOD)

    assert v2.answer(Q).outcome == "fallback:bad_output"


def test_v2_llm_rate_limit_is_rag_unavailable_with_status_and_retry_after():
    from google.genai import errors as genai_errors
    from langchain_google_genai.chat_models import GoogleRateLimitError

    from ai_lab.llm import LLMError
    from ai_lab.rag import RagUnavailable

    body = {
        "error": {
            "code": 429,
            "message": "quota",
            "status": "RESOURCE_EXHAUSTED",
            "details": [{"retryDelay": "20s"}],
        }
    }
    try:
        raise GoogleRateLimitError("rate limited") from genai_errors.ClientError(
            429, body
        )
    except GoogleRateLimitError as e:
        error = e
    v2, _, _ = make_v2(
        results=GOOD, llm=FailingChatModel(messages=iter([]), error=error)
    )

    with pytest.raises(RagUnavailable) as info:
        v2.answer(Q)

    assert info.value.stage == "llm"
    cause = info.value.__cause__
    assert isinstance(cause, LLMError)
    assert (cause.status, cause.retry_after) == (429, 20.0)
    assert "llm" in info.value.timings_ms


def test_v2_embedding_failure_is_retried_then_rag_unavailable_embed():
    from langchain_google_genai._common import GoogleGenerativeAIError

    from ai_lab.rag import RagUnavailable

    v2, search, _ = make_v2(
        results=GOOD, search_error=GoogleGenerativeAIError("Error embedding content")
    )

    with pytest.raises(RagUnavailable) as info:
        v2.answer(Q)

    assert info.value.stage == "embed"
    assert search.calls == [Q, Q, Q]  # 3 attempts


def test_v2_database_failure_is_rag_unavailable_search():
    from sqlalchemy.exc import OperationalError

    from ai_lab.rag import RagUnavailable

    v2, search, _ = make_v2(
        results=GOOD, search_error=OperationalError("select", {}, Exception("down"))
    )

    with pytest.raises(RagUnavailable) as info:
        v2.answer(Q)

    assert info.value.stage == "search"
    assert search.calls == [Q]  # not retried, as production


def test_v2_retrieve_returns_fused_ids():
    v2, _, _ = make_v2(results=GOOD)

    assert v2.retrieve(Q) == ["f05", "f24", "f01"]


def test_v2_records_a_rewrite_failure_the_fallback_hid():
    from ai_lab.lc_rag import V2, build_rewrite

    search = FakeSearch(results=GOOD)
    rewriter = build_rewrite(FakeToolChatModel(messages=iter([])))  # raises
    llm = FakeToolChatModel(messages=iter([reply(True, "7 ko.", ["f05"])]))
    v2 = V2(search, rewriter, llm, retry_wait=False)

    result = v2.answer(Q)

    assert result.outcome == "answered"  # searched with the original alone
    assert search.calls == [Q]
    assert v2.last_timer is not None
    assert [stage for stage, _ in v2.last_timer.errors] == ["rewrite"]
