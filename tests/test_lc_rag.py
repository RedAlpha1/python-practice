"""lc_rag: the LangChain rebuild. Fake LangChain models only, no API calls."""

import pytest

pytest.importorskip("langchain_core", reason="needs `uv sync --extra langchain`")

from langchain_core.embeddings import DeterministicFakeEmbedding

from ai_lab.lc_rag import PrefixedEmbeddings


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
