"""embed(): prefixes, batching and the disk cache, with a fake Gemini client."""

import json

import pytest
from google.genai import errors as genai_errors
from google.genai import types

from ai_lab.config import get_settings
from ai_lab.llm import LLMError, embed, gemini
from tests.llm.fakes import EmbeddingModels, error_body

QUERY = "task: search result | query: "
DOC = "title: none | text: "


@pytest.fixture
def models(install_models, monkeypatch, tmp_path) -> EmbeddingModels:
    """A fake client and a fresh, empty cache file for every test."""
    monkeypatch.setenv("EMBED_CACHE_PATH", str(tmp_path / "embeddings.jsonl"))
    get_settings.cache_clear()
    gemini._embed_cache.clear()
    fake = EmbeddingModels()
    install_models(fake)
    return fake


def test_query_and_document_prefixes_are_added(models):
    embed(["refund policy"], kind="query")
    embed(["refund policy"], kind="document")

    assert models.texts(0) == [QUERY + "refund policy"]
    assert models.texts(1) == [DOC + "refund policy"]


def test_one_content_per_text_so_each_gets_its_own_vector(models):
    """A plain list[str] makes the SDK pack all texts into ONE Content, and
    gemini-embedding-2 then returns one vector for the whole list."""
    vectors = embed(["a", "bb", "ccc"], kind="document")

    contents = models.calls[0]["contents"]
    assert all(
        isinstance(c, types.Content) and len(c.parts or []) == 1 for c in contents
    )
    assert len(vectors) == 3


def test_many_texts_go_in_one_call_in_order(models):
    vectors = embed(["a", "bb", "ccc"], kind="document")

    assert len(models.calls) == 1
    assert [v[0] for v in vectors] == [len(DOC) + 1, len(DOC) + 2, len(DOC) + 3]


def test_batches_are_split_at_the_api_limit(models, monkeypatch):
    monkeypatch.setattr(gemini, "EMBED_BATCH_SIZE", 2)

    vectors = embed(["a", "b", "c", "d", "e"], kind="query")

    assert [len(c["contents"]) for c in models.calls] == [2, 2, 1]
    assert len(vectors) == 5


def test_same_text_is_never_sent_twice(models):
    first = embed(["a", "b"], kind="query")
    second = embed(["b", "a"], kind="query")

    assert len(models.calls) == 1
    assert second == [first[1], first[0]]


def test_only_missing_texts_are_sent(models):
    embed(["a"], kind="query")
    embed(["a", "new"], kind="query")

    assert models.texts(1) == [QUERY + "new"]


def test_duplicates_within_one_call_are_sent_once(models):
    vectors = embed(["a", "a", "a"], kind="query")

    assert models.texts(0) == [QUERY + "a"]
    assert vectors[0] == vectors[1] == vectors[2]


def test_kind_is_part_of_the_key(models):
    q = embed(["a"], kind="query")
    d = embed(["a"], kind="document")

    assert len(models.calls) == 2
    assert q != d


def test_model_is_part_of_the_key(models, monkeypatch):
    embed(["a"], kind="query")
    monkeypatch.setenv("EMBED_MODEL", "other-embedding-model")
    get_settings.cache_clear()
    embed(["a"], kind="query")

    assert [c["model"] for c in models.calls] == [
        "gemini-embedding-2",
        "other-embedding-model",
    ]


def test_cache_survives_a_restart(models):
    """Same file, empty memory (a new process): still no second call."""
    first = embed(["a"], kind="query")
    gemini._embed_cache.clear()

    assert embed(["a"], kind="query") == first
    assert len(models.calls) == 1


def test_cache_file_holds_hash_not_text(models):
    embed(["secret text"], kind="query")

    line = json.loads(get_settings().embed_cache_path.read_text().splitlines()[0])
    assert set(line) == {"key", "model", "kind", "vector"}
    assert "secret text" not in json.dumps(line)


def test_half_written_last_line_is_skipped(models):
    path = get_settings().embed_cache_path
    embed(["a"], kind="query")
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"key": "trunc')  # crash mid-write
    gemini._embed_cache.clear()

    embed(["a", "b"], kind="query")

    assert models.texts(1) == [QUERY + "b"]


def test_finished_batches_are_cached_even_if_a_later_one_fails(models, monkeypatch):
    monkeypatch.setattr(gemini, "EMBED_BATCH_SIZE", 1)
    calls = {"n": 0}
    real = models.embed_content

    def fail_second(**kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise genai_errors.ClientError(400, error_body(400, "INVALID_ARGUMENT"))
        return real(**kwargs)

    monkeypatch.setattr(models, "embed_content", fail_second)

    with pytest.raises(LLMError):
        embed(["a", "b"], kind="query")
    embed(["a"], kind="query")

    assert len(models.calls) == 1  # "a" came from the cache


def test_transient_error_is_retried(install_models, models):
    flaky = EmbeddingModels(
        genai_errors.ServerError(503, error_body(503, "UNAVAILABLE"))
    )
    install_models(flaky)

    assert len(embed(["a"], kind="query")) == 1
    assert len(flaky.calls) == 1


def test_wrong_number_of_vectors_is_an_error(models, monkeypatch):
    monkeypatch.setattr(
        models,
        "embed_content",
        lambda **_kw: types.EmbedContentResponse(embeddings=[]),
    )

    with pytest.raises(LLMError, match="0 vectors for 1 texts"):
        embed(["a"], kind="query")


def test_empty_list_makes_no_call(models):
    assert embed([], kind="query") == []
    assert models.calls == []


def test_prefixes_can_be_turned_off(models):
    embed(["a"], kind="query", prefixed=False)

    assert models.texts(0) == ["a"]


def test_unprefixed_vectors_are_cached_apart_from_prefixed(models):
    """Same text, different input to the model: one must never answer for the other."""
    embed(["a"], kind="query")
    embed(["a"], kind="query", prefixed=False)
    embed(["a"], kind="query", prefixed=False)

    assert len(models.calls) == 2


def test_without_prefixes_query_and_document_are_the_same_input(models):
    """No prefix means the model sees identical text, so one call serves both."""
    q = embed(["a"], kind="query", prefixed=False)
    d = embed(["a"], kind="document", prefixed=False)

    assert len(models.calls) == 1
    assert q == d
