"""rewrite_query(): user message -> English search queries, never an error."""

import json
from pathlib import Path

import pytest

from ai_lab import rewrite as R
from ai_lab.llm import LLMError, LLMResponse, StructuredOutputError


def usage(latency_ms: int = 400) -> LLMResponse:
    return LLMResponse(
        text="",
        input_tokens=1,
        output_tokens=1,
        thinking_tokens=0,
        finish_reason="stop",
        model="m",
        latency_ms=latency_ms,
        first_token_ms=None,
    )


class FakeAsk:
    """Stands in for ask_structured: returns `queries`, or raises `error`."""

    def __init__(
        self, queries: list[str] | None = None, error: Exception | None = None
    ):
        self.queries = queries or []
        self.error = error
        self.calls: list[dict] = []

    def __call__(self, prompt, schema, system=None, **kw):
        self.calls.append({"prompt": prompt, "system": system, **kw})
        if self.error:
            raise self.error
        return schema(queries=self.queries), usage()


@pytest.fixture(autouse=True)
def fresh_memo():
    R.clear_memo()
    yield
    R.clear_memo()


def test_returns_the_model_queries():
    ask = FakeAsk(["When is the salary paid?"])

    assert R.rewrite_query("slry kab", ask_fn=ask) == ["When is the salary paid?"]


def test_calls_the_model_at_temperature_zero_with_the_message_as_data():
    ask = FakeAsk(["q"])

    R.rewrite_query("helmet ka paisa", ask_fn=ask, model="m1")

    call = ask.calls[0]
    assert call["temperature"] == 0.0
    assert call["model"] == "m1"
    assert "<message>\nhelmet ka paisa\n</message>" in call["prompt"]
    assert "Do not answer" in call["system"]


def test_cleans_the_queries():
    ask = FakeAsk(["  Is canteen food free?  ", "", "is CANTEEN food free?", "x" * 500])

    out = R.rewrite_query("canteen khana", ask_fn=ask)

    assert out == ["Is canteen food free?", "x" * R.MAX_QUERY_CHARS]


def test_keeps_at_most_three():
    ask = FakeAsk(["a", "b", "c", "d"])

    assert R.rewrite_query("msg", ask_fn=ask) == ["a", "b", "c"]


def test_drops_a_query_equal_to_the_message():
    """Already-clean English: searching it twice adds nothing."""
    ask = FakeAsk(["When is the salary paid?"])

    assert R.rewrite_query("when is the salary paid?", ask_fn=ask) == []


def test_blank_message_makes_no_call():
    ask = FakeAsk(["q"])

    assert R.rewrite_query("   ", ask_fn=ask) == []
    assert ask.calls == []


@pytest.mark.parametrize(
    "error",
    [
        LLMError("quota", status=429),
        StructuredOutputError("bad json", raw="{"),
        RuntimeError("anything else"),
    ],
)
def test_any_error_gives_empty_list_and_is_not_cached(error):
    ask = FakeAsk(error=error)

    assert R.rewrite_query("msg", ask_fn=ask) == []
    assert R.rewrite_query("msg", ask_fn=ask) == []
    assert len(ask.calls) == 2  # a failure is retried next time, not remembered


def test_failure_is_reported_by_rewrite():
    result = R.rewrite("msg", ask_fn=FakeAsk(error=LLMError("down")))

    assert result.queries == [] and result.error == "LLMError: down"
    assert not result.cached


def test_second_call_comes_from_memory():
    ask = FakeAsk(["q"])

    first = R.rewrite("msg", ask_fn=ask)
    second = R.rewrite("msg", ask_fn=ask)

    assert len(ask.calls) == 1
    assert not first.cached and second.cached
    assert second.queries == ["q"]
    assert second.latency_ms == first.latency_ms  # the original call's, for reports
    assert first.call_ms == second.call_ms == 400  # the API's own time


def test_disk_cache_survives_a_new_process(tmp_path: Path):
    path = tmp_path / "rewrites.jsonl"
    R.rewrite_query("msg", ask_fn=FakeAsk(["q"]), cache_path=path)
    R.clear_memo()  # as if the process restarted
    ask = FakeAsk(["different"])

    assert R.rewrite_query("msg", ask_fn=ask, cache_path=path) == ["q"]
    assert ask.calls == []


def test_no_cache_path_writes_no_file(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    R.rewrite_query("msg", ask_fn=FakeAsk(["q"]))

    assert list(tmp_path.iterdir()) == []


def test_cache_key_includes_model_and_prompt_version(tmp_path: Path, monkeypatch):
    path = tmp_path / "rewrites.jsonl"
    R.rewrite_query("msg", ask_fn=FakeAsk(["q"]), model="m1", cache_path=path)

    ask = FakeAsk(["q2"])
    assert R.rewrite_query("msg", ask_fn=ask, model="m2", cache_path=path) == ["q2"]

    monkeypatch.setattr(R, "PROMPT_VERSION", "changed")
    R.clear_memo()
    R.rewrite_query("msg", ask_fn=ask, model="m1", cache_path=path)
    assert len(ask.calls) == 2


def test_disk_entry_records_what_was_asked_and_how_long(tmp_path: Path):
    path = tmp_path / "rewrites.jsonl"
    R.rewrite_query("msg", ask_fn=FakeAsk(["q"]), model="m1", cache_path=path)

    [entry] = [json.loads(line) for line in path.read_text().splitlines()]

    assert entry["text"] == "msg" and entry["model"] == "m1"
    assert entry["queries"] == ["q"]
    assert entry["prompt_version"] == R.PROMPT_VERSION
    assert isinstance(entry["latency_ms"], int)
    assert entry["call_ms"] == 400


def test_a_broken_cache_line_is_skipped(tmp_path: Path):
    path = tmp_path / "rewrites.jsonl"
    path.write_text("{not json\n")
    ask = FakeAsk(["q"])

    assert R.rewrite_query("msg", ask_fn=ask, cache_path=path) == ["q"]


def test_prompt_version_is_a_short_stable_hash():
    assert R.PROMPT_VERSION == R.prompt_version()
    assert len(R.PROMPT_VERSION) == 12
