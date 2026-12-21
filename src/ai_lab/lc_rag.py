"""Phase 7 experiment: the FAQ RAG rebuilt in LangChain, to compare with rag.answer().

Not on the production path: nothing in api.py or rag.py imports this module.
Needs the optional group: `uv sync --extra langchain`.

V1, "LangChain idiomatic": what the framework gives by default. A PGVectorStore
table loaded through LangChain, its retriever (k=3), our RULES/RULES_AGAIN in a
ChatPromptTemplate, the chat model's with_structured_output(RagAnswer). No
rewrite, no threshold, no citation check, no output guard, no support line.

V2, "LangChain faithful": production answer() as closely as LangChain allows.
Rewrite with our prompt, search the original and each rewrite, RRF, top 3,
threshold on the original's best cosine, citation check, output guard, support
line, outages as RagUnavailable. LangChain classes where they fit; custom
steps where they can't express the behaviour (each says why).

prod_table_store(): a LangChain store over production's own faq_chunks, for the
"integration mistake" row (default LangChain query embeddings, prefixed rows).
"""

import dataclasses
import logging
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import itemgetter
from typing import Any
from uuid import UUID

import httpx
from google.genai import errors as genai_errors
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.callbacks import (
    BaseCallbackHandler,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import (
    Runnable,
    RunnableConfig,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_core.vectorstores import VectorStore
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from langchain_postgres import PGEngine, PGVectorStore
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from ai_lab.config import get_settings
from ai_lab.faq import Faq
from ai_lab.fusion import RRF_K, RRF_TOP_N
from ai_lab.llm import LLMError
from ai_lab.llm.gemini import (
    _EMBED_PREFIX,  # pyright: ignore[reportPrivateUsage]
    _retry_after,  # pyright: ignore[reportPrivateUsage]
)
from ai_lab.rag import (
    FALLBACK,
    RULES,
    RULES_AGAIN,
    SCORE_THRESHOLD,
    Outcome,
    RagAnswer,
    RagResult,
    RagUnavailable,
    Source,
    Stage,
    _check,  # pyright: ignore[reportPrivateUsage]
    _source_block,  # pyright: ignore[reportPrivateUsage]
)
from ai_lab.rewrite import REWRITE_MODEL, Rewrites, clean
from ai_lab.rewrite import SYSTEM as REWRITE_SYSTEM
from ai_lab.rewrite import TEMPLATE as REWRITE_TEMPLATE
from ai_lab.safety import escape_tags

logger = logging.getLogger(__name__)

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
    """A retrieved Document as a rag.Source. V1's retriever gives no score: 0.0."""
    question, _, answer = doc.page_content.partition("\n")
    return Source(
        faq_id=doc.metadata["faq_id"],
        question=question,
        answer=answer,
        score=doc.metadata.get("score", 0.0),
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
    query + search, which LangChain reports as one run; summed over searches),
    "rewrite" (a chat model run tagged "rewrite") and "llm" (any other)."""

    def __init__(self) -> None:
        self.ms: dict[str, float] = {}
        # (stage, error) for every failed run, including ones a fallback or
        # retry then hid: V2's rewrite falls back to [] without a trace.
        self.errors: list[tuple[str, str]] = []
        self._started: dict[UUID, tuple[str, float]] = {}

    def _start(self, stage: str, run_id: UUID) -> None:
        self._started[run_id] = (stage, time.perf_counter())

    def _end(self, run_id: UUID, error: BaseException | None = None) -> None:
        stage, t = self._started.pop(run_id)
        if error is not None:
            self.errors.append((stage, f"{type(error).__name__}: {error}"))
        elapsed = round((time.perf_counter() - t) * 1000, 1)
        self.ms[stage] = round(self.ms.get(stage, 0.0) + elapsed, 1)

    def on_retriever_start(self, serialized, query, *, run_id, **kwargs: Any) -> None:
        self._start("retrieve", run_id)

    def on_retriever_end(self, documents, *, run_id, **kwargs: Any) -> None:
        self._end(run_id)

    def on_retriever_error(self, error, *, run_id, **kwargs: Any) -> None:
        self._end(run_id, error)

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs) -> None:
        tags = kwargs.get("tags") or []
        self._start("rewrite" if "rewrite" in tags else "llm", run_id)

    def on_llm_end(self, response, *, run_id, **kwargs: Any) -> None:
        self._end(run_id)

    def on_llm_error(self, error, *, run_id, **kwargs: Any) -> None:
        self._end(run_id, error)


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


# --- Extra 2: LangChain over production's table -----------------------------


def prod_table_store(embeddings: Embeddings) -> PGVectorStore:
    """A LangChain store over production's faq_chunks (read-only use).

    The rows hold embed()'s prefixed document vectors. With google_embeddings()
    the queries go out unprefixed: the mistake of adding LangChain on top of an
    existing table. Nothing errors; only retrieval quality shows it.
    """
    return PGVectorStore.create_sync(
        engine=pg_engine(),
        table_name="faq_chunks",
        embedding_service=embeddings,
        id_column="id",
        content_column="content",
        embedding_column="embedding",
        metadata_columns=["faq_id", "category"],
    )


# --- V2: LangChain faithful ---------------------------------------------------

# rewrite.py's prompt, as a template. Renders exactly what rewrite() sends
# (tests/test_lc_rag.py checks); SYSTEM contains no braces.
REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [("system", REWRITE_SYSTEM), ("human", REWRITE_TEMPLATE)]
)


def faithful_chat_model(
    model: str | None = None, temperature: float | None = None
) -> ChatGoogleGenerativeAI:
    """Chat model with production's settings, not LangChain's defaults.

    temperature None = the model's own default, as ask_structured() sends it
    (LangChain already unsets its 0.7 default for Gemini 3+). Timeout as the Settings; 3 attempts as
    retry_llm() (LangChain's default is 6 and no timeout). Note these retries
    are the google-genai SDK's own HttpRetryOptions, not our llm_retry_delay.
    """
    s = get_settings()
    return ChatGoogleGenerativeAI(
        model=model or s.default_model,
        api_key=s.gemini_api_key,
        temperature=temperature,
        max_tokens=s.max_tokens,
        timeout=s.request_timeout_s,
        max_retries=3,
    )


def build_rewrite(llm: BaseChatModel) -> Runnable[str, list[str]]:
    """question -> clean()ed English queries, or [] on any error (as rewrite_query).

    Not MultiQueryRetriever: it returns the unique union of every query's docs,
    with the original appended last, so the per-query rankings RRF needs are gone.
    Its query-writing half is just prompt | llm | parser, which this is.
    """
    generate = (
        {"text": RunnablePassthrough()}
        | REWRITE_PROMPT
        | llm.with_structured_output(Rewrites)
    )

    def _clean(x: dict[str, Any]) -> list[str]:
        return clean(x["out"].queries, x["text"])

    cleaned = RunnableParallel(text=RunnablePassthrough(), out=generate) | (
        RunnableLambda(_clean)
    )
    # with_fallbacks: an extra LLM call must not break retrieval.
    return cleaned.with_fallbacks([RunnableLambda(lambda _: [])]).with_config(
        tags=["rewrite"]
    )


class ScoredRetriever(BaseRetriever):
    """Top k with the cosine in metadata["score"].

    Custom because VectorStoreRetriever drops scores, and the threshold needs
    the original query's best cosine.
    """

    store: VectorStore
    k: int

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        pairs = self.store.similarity_search_with_relevance_scores(query, k=self.k)
        return [
            Document(
                id=d.id,
                page_content=d.page_content,
                metadata={**d.metadata, "score": s},
            )
            for d, s in pairs
        ]


def rrf_docs(per_text: list[list[Document]], k: int) -> list[Document]:
    """Fuse each text's ranking with LangChain's RRF; top k. Same maths as
    rag._fuse: weight / (60 + rank), top RRF_TOP_N per ranking, first hit kept.

    Uses EnsembleRetriever.weighted_reciprocal_rank only: EnsembleRetriever
    itself sends the SAME query to each of its retrievers, and we need one
    retriever with several queries. Built per call because its weights must
    match the number of rankings, and it zips them with strict=False: a stale
    weights list would silently drop rankings.
    """
    if not per_text:
        return []
    n = len(per_text)
    unused = RunnableLambda(lambda _: [])  # never invoked; the class requires some
    ensemble = EnsembleRetriever(
        retrievers=[unused] * n, weights=[1.0] * n, c=RRF_K, id_key="faq_id"
    )
    return ensemble.weighted_reciprocal_rank([d[:RRF_TOP_N] for d in per_text])[:k]


def to_llm_error(e: BaseException) -> LLMError:
    """LangChain's exception as our LLMError: status and retry_after recovered
    from the google-genai error LangChain chains as __cause__ (if it did)."""
    cur: BaseException | None = e
    while cur is not None:
        if isinstance(cur, genai_errors.APIError):
            err = LLMError(
                cur.message or str(cur),
                status=cur.code,
                retry_after=_retry_after(cur.details),
            )
            break
        if isinstance(cur, httpx.TransportError):
            err = LLMError(f"network error: {cur!r}")
            break
        cur = cur.__cause__
    else:
        err = LLMError(str(e))
    err.__cause__ = e
    return err


def stage_of(e: BaseException) -> Stage | None:
    """Which dependency failed, from the exception type alone; None: not an outage.

    LangChain's embeddings wrap every error as a bare GoogleGenerativeAIError;
    the chat model raises ChatGoogleGenerativeAIError subclasses (4xx),
    GoogleAPIError (a google-genai ServerError, 5xx) or raw httpx errors
    (timeouts). Database errors come out of SQLAlchemy.
    """
    if isinstance(e, SQLAlchemyError):
        return "search"
    if type(e) is GoogleGenerativeAIError:
        return "embed"
    if isinstance(e, (GoogleGenerativeAIError, genai_errors.APIError, httpx.HTTPError)):
        return "llm"
    return None


@dataclass
class V2:
    search: BaseRetriever  # ScoredRetriever, k = max(k, RRF_TOP_N)
    rewriter: Runnable[str, list[str]]
    llm: BaseChatModel
    k: int = 3
    # Embedding retries (LangChain's embeddings have none): retry the search on
    # any GoogleGenerativeAIError, since LangChain hides the status that says
    # whether a retry can help. wait=False for tests.
    search_attempts: int = 3
    retry_wait: bool = True
    chain: Runnable[dict, RagResult] = field(init=False)
    # The StageTimer of the last answer() call: its .errors shows failures the
    # chain recovered from (a rewrite that fell back to []).
    last_timer: "StageTimer | None" = field(init=False, default=None)

    def __post_init__(self) -> None:
        self._search = self.search.with_retry(
            retry_if_exception_type=(GoogleGenerativeAIError,),
            stop_after_attempt=self.search_attempts,
            wait_exponential_jitter=self.retry_wait,
        )
        self._answer = ANSWER_PROMPT | self.llm.with_structured_output(RagAnswer)
        self.chain = (
            RunnablePassthrough.assign(rewrites=itemgetter("question") | self.rewriter)
            | RunnablePassthrough.assign(per_text=RunnableLambda(self._search_all))
            | RunnablePassthrough.assign(
                docs=RunnableLambda(lambda x: rrf_docs(x["per_text"], self.k))
            )
            | RunnableLambda(self._decide)
        )

    def _search_all(self, x: dict, config: RunnableConfig) -> list[list[Document]]:
        """Original first, then each rewrite: one search (and one embed call) each.
        Production embeds all of them in one call."""
        texts = [x["question"], *x["rewrites"]]
        return [self._search.invoke(t, config) for t in texts]

    def _decide(self, x: dict, config: RunnableConfig) -> RagResult:
        """Threshold, answer, then production's own checks. Custom: LangChain has
        no gate on a score and no check of what the model says."""
        docs: list[Document] = x["docs"]
        sources = tuple(to_source(d) for d in docs)

        def done(answer: RagAnswer, outcome: Outcome, rejected=None) -> RagResult:
            return RagResult(answer, outcome, sources, rejected)

        if not sources:
            return done(FALLBACK, "fallback:no_sources")
        # On the original's own search, not the fused list: as answer().
        top = max((d.metadata["score"] for d in x["per_text"][0]), default=-1.0)
        if top < SCORE_THRESHOLD:
            return done(FALLBACK, "refused:low_score")
        try:
            result = self._answer.invoke(
                {
                    "sources": format_sources(docs),
                    "question": escape_tags(x["question"]),
                },
                config,
            )
        # Which one depends on the structured-output method: json_schema's
        # PydanticOutputParser raises OutputParserException, the tool-calling
        # parser lets pydantic's ValidationError through.
        except (OutputParserException, ValidationError) as e:
            logger.warning("lc v2 bad output: %s", e)
            return done(FALLBACK, "fallback:bad_output")
        assert isinstance(result, RagAnswer)
        outcome, shown, rejected = _check(result, [s.faq_id for s in sources], sources)
        return done(shown, outcome, rejected)

    def retrieve(
        self, question: str, config: RunnableConfig | None = None
    ) -> list[str]:
        """Fused FAQ ids, best first: for the hard-set retrieval eval."""
        config = config or {}
        rewrites = self.rewriter.invoke(question, config)
        per_text = self._search_all(
            {"question": question, "rewrites": rewrites}, config
        )
        return [d.metadata["faq_id"] for d in rrf_docs(per_text, self.k)]

    def answer(self, question: str) -> RagResult:
        timer = self.last_timer = StageTimer()
        t = time.perf_counter()

        def ms() -> dict[str, float]:
            return {**timer.ms, "total": round((time.perf_counter() - t) * 1000, 1)}

        try:
            result = self.chain.invoke(
                {"question": question}, config={"callbacks": [timer]}
            )
        except Exception as e:
            stage = stage_of(e)
            if stage is None:
                raise
            err = e if stage == "search" else to_llm_error(e)
            logger.warning("lc v2 unavailable stage=%s: %r", stage, e)
            raise RagUnavailable(stage, err, ms()) from err
        return dataclasses.replace(result, timings_ms=ms())


def v2_live(k: int = 3) -> V2:
    """V2 on the matched LangChain table, production's models and settings."""
    store = open_store(pg_engine(), TABLES["matched"], matched_embeddings())
    return V2(
        search=ScoredRetriever(store=store, k=max(k, RRF_TOP_N)),
        rewriter=build_rewrite(faithful_chat_model(REWRITE_MODEL, temperature=0.0)),
        llm=faithful_chat_model(),
        k=k,
    )
