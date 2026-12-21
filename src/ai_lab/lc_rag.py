"""Phase 7 experiment: the FAQ RAG rebuilt in LangChain, to compare with rag.answer().

Not on the production path: nothing in api.py or rag.py imports this module.
Needs the optional group: `uv sync --extra langchain`.

V1, "LangChain idiomatic": what the framework gives by default. A PGVectorStore
table loaded through LangChain, its retriever (k=3), our RULES/RULES_AGAIN in a
ChatPromptTemplate, the chat model's with_structured_output(RagAnswer). No
rewrite, no threshold, no citation check, no output guard, no support line.
"""

import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableParallel, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_postgres import PGEngine, PGVectorStore

from ai_lab.config import get_settings
from ai_lab.faq import Faq
from ai_lab.llm.gemini import _EMBED_PREFIX  # pyright: ignore[reportPrivateUsage]
from ai_lab.rag import (
    RULES,
    RULES_AGAIN,
    RagAnswer,
    RagResult,
    Source,
    _source_block,  # pyright: ignore[reportPrivateUsage]
)
from ai_lab.safety import escape_tags

# --- Embeddings -------------------------------------------------------------


class PrefixedEmbeddings(Embeddings):
    """Adds embed()'s task prefixes, then hands the text to another Embeddings.

    gemini-embedding-2 reads the task from a text prefix. LangChain's Google
    embeddings send a taskType field instead (RETRIEVAL_DOCUMENT/QUERY, and a
    falsy task_type falls back to those, so it cannot be left out); the model
    ignores it. Without the prefixes, cosine to embed() is 0.94 for documents and
    0.83-0.88 for queries; with them, the vectors match (scripts/lc_embed_check.py).
    """

    def __init__(self, inner: Embeddings):
        self.inner = inner

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents(
            [_EMBED_PREFIX["document"] + t for t in texts]
        )

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(_EMBED_PREFIX["query"] + text)


def google_embeddings() -> GoogleGenerativeAIEmbeddings:
    """LangChain's Google embeddings on embed()'s model, nothing else changed."""
    s = get_settings()
    return GoogleGenerativeAIEmbeddings(model=s.embed_model, api_key=s.gemini_api_key)


def matched_embeddings() -> Embeddings:
    """LangChain embeddings that give embed()'s vectors."""
    return PrefixedEmbeddings(google_embeddings())


# --- Vector store -----------------------------------------------------------

# One LangChain table per embedding setting: the vectors differ, so they can't
# share one. Separate from faq_chunks; production never reads these.
TABLES = {"default": "lc_faq_default", "matched": "lc_faq_matched"}
EMBEDDINGS = {"default": google_embeddings, "matched": matched_embeddings}
VECTOR_SIZE = 3072  # gemini-embedding-2's default output size

# Fixed namespace: the same FAQ id always gets the same row id, so a reload
# overwrites rows instead of adding copies.
_ID_NAMESPACE = uuid.UUID("5b1f3a52-6f0e-4d7c-9a51-0c3c2b7e8f10")


def faq_documents(faqs: Sequence[Faq]) -> list[Document]:
    """FAQs as LangChain Documents. page_content is Faq.text, as in faq_chunks."""
    return [
        Document(
            id=str(uuid.uuid5(_ID_NAMESPACE, f.id)),
            page_content=f.text,
            metadata={"faq_id": f.id, "category": f.category},
        )
        for f in faqs
    ]


def pg_engine() -> PGEngine:
    """LangChain's engine on our database. SQLAlchemy wants the driver in the URL."""
    url = get_settings().database_url.get_secret_value()
    return PGEngine.from_connection_string(
        url=url.replace("postgresql://", "postgresql+psycopg://", 1)
    )


def load_store(
    engine: PGEngine, table: str, embeddings: Embeddings, faqs: Sequence[Faq]
) -> PGVectorStore:
    """(Re)create `table` and load every FAQ through LangChain: one embed call."""
    engine.init_vectorstore_table(
        table_name=table, vector_size=VECTOR_SIZE, overwrite_existing=True
    )
    store = open_store(engine, table, embeddings)
    store.add_documents(faq_documents(faqs))
    return store


def open_store(engine: PGEngine, table: str, embeddings: Embeddings) -> PGVectorStore:
    return PGVectorStore.create_sync(
        engine=engine, table_name=table, embedding_service=embeddings
    )


# --- Answering --------------------------------------------------------------

# Renders exactly what build_rag_prompt() does (tests/test_lc_rag.py checks).
# f-string template: RULES and RULES_AGAIN contain no braces, so they stay literal.
ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RULES),
        (
            "human",
            "[SOURCES]\n{sources}\n\n"
            "[QUESTION]\n<question>{question}</question>\n\n" + RULES_AGAIN + "\n",
        ),
    ]
)


def to_source(doc: Document) -> Source:
    """A retrieved Document as a rag.Source. The retriever gives no score: 0.0."""
    question, _, answer = doc.page_content.partition("\n")
    return Source(
        faq_id=doc.metadata["faq_id"], question=question, answer=answer, score=0.0
    )


def format_sources(docs: Sequence[Document]) -> str:
    return "\n".join(_source_block(to_source(d)) for d in docs) or "(no sources found)"


def chat_model() -> ChatGoogleGenerativeAI:
    """Production's answer model, every other setting LangChain's default."""
    s = get_settings()
    return ChatGoogleGenerativeAI(model=s.default_model, api_key=s.gemini_api_key)


def build_v1(retriever: BaseRetriever, llm: BaseChatModel) -> Runnable[str, dict]:
    """question -> {"question", "docs", "answer": RagAnswer}."""
    answer = (
        {
            "sources": lambda x: format_sources(x["docs"]),
            "question": lambda x: escape_tags(x["question"]),
        }
        | ANSWER_PROMPT
        | llm.with_structured_output(RagAnswer)
    )
    return RunnableParallel(docs=retriever, question=RunnablePassthrough()).assign(
        answer=answer
    )


class StageTimer(BaseCallbackHandler):
    """Milliseconds per stage, from LangChain's callbacks: "retrieve" (embed the
    query + search, which LangChain reports as one run) and "llm"."""

    def __init__(self) -> None:
        self.ms: dict[str, float] = {}
        self._started: dict[UUID, tuple[str, float]] = {}

    def _start(self, stage: str, run_id: UUID) -> None:
        self._started[run_id] = (stage, time.perf_counter())

    def _end(self, run_id: UUID) -> None:
        stage, t = self._started.pop(run_id)
        elapsed = round((time.perf_counter() - t) * 1000, 1)
        self.ms[stage] = round(self.ms.get(stage, 0.0) + elapsed, 1)

    def on_retriever_start(self, serialized, query, *, run_id, **kwargs: Any) -> None:
        self._start("retrieve", run_id)

    def on_retriever_end(self, documents, *, run_id, **kwargs: Any) -> None:
        self._end(run_id)

    def on_retriever_error(self, error, *, run_id, **kwargs: Any) -> None:
        self._end(run_id)

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs) -> None:
        self._start("llm", run_id)

    def on_llm_end(self, response, *, run_id, **kwargs: Any) -> None:
        self._end(run_id)

    def on_llm_error(self, error, *, run_id, **kwargs: Any) -> None:
        self._end(run_id)


@dataclass
class V1:
    """LangChain idiomatic. answer() returns a RagResult so our eval harness can
    score it; errors are LangChain's own (no RagUnavailable)."""

    retriever: BaseRetriever
    llm: BaseChatModel
    chain: Runnable[str, dict] = field(init=False)

    def __post_init__(self) -> None:
        self.chain = build_v1(self.retriever, self.llm)

    def retrieve(self, question: str) -> list[str]:
        """FAQ ids, best first: for the hard-set retrieval eval."""
        return [d.metadata["faq_id"] for d in self.retriever.invoke(question)]

    def answer(self, question: str) -> RagResult:
        timer = StageTimer()
        t = time.perf_counter()
        out = self.chain.invoke(question, config={"callbacks": [timer]})
        total = round((time.perf_counter() - t) * 1000, 1)
        result: RagAnswer = out["answer"]
        return RagResult(
            answer=result,
            outcome="answered" if result.answerable else "refused",
            sources=tuple(to_source(d) for d in out["docs"]),
            timings_ms={**timer.ms, "total": total},
        )


def v1_live(embedding: str = "default", k: int = 3) -> V1:
    """V1 on the LangChain table for `embedding` ("default" or "matched")."""
    store = open_store(pg_engine(), TABLES[embedding], EMBEDDINGS[embedding]())
    return V1(store.as_retriever(search_kwargs={"k": k}), chat_model())
