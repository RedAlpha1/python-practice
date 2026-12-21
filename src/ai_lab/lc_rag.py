"""Phase 7 experiment: the FAQ RAG rebuilt in LangChain, to compare with rag.answer().

Not on the production path: nothing in api.py or rag.py imports this module.
Needs the optional group: `uv sync --extra langchain`.
"""

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from ai_lab.config import get_settings
from ai_lab.llm.gemini import _EMBED_PREFIX  # pyright: ignore[reportPrivateUsage]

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
