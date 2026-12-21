"""lc_rag: the LangChain rebuild. Fake LangChain models only, no API calls."""

from typing import Any

import pytest

pytest.importorskip("langchain_core", reason="needs `uv sync --extra langchain`")

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatResult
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
