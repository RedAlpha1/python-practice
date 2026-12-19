"""OpenAI-compatible backend (DeepSeek, OpenRouter) with a fake client: no network."""

from types import SimpleNamespace

import httpx2
import openai
import pytest
from pydantic import BaseModel

from ai_lab.llm import LLMError, StructuredOutputError, openai_compat


class Verdict(BaseModel):
    ok: bool


def completion(content, finish="stop", prompt=10, out=5, reasoning=None):
    details = SimpleNamespace(reasoning_tokens=reasoning) if reasoning else None
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content), finish_reason=finish
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=out,
            completion_tokens_details=details,
        ),
    )


class FakeClient:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture
def fake(monkeypatch):
    def install(*results):
        client = FakeClient(*results)
        monkeypatch.setattr(openai_compat, "_client", lambda provider: client)
        monkeypatch.setattr("ai_lab.llm.retry._sleep", lambda s: None)
        return client

    return install


def status_error(code, retry_after=None):
    headers = {"retry-after": retry_after} if retry_after else {}
    req = httpx2.Request("POST", "https://api.deepseek.com/chat/completions")
    resp = httpx2.Response(code, headers=headers, request=req)
    return openai.APIStatusError("nope", response=resp, body=None)


def test_returns_validated_object_and_usage(fake):
    client = fake(completion('{"ok": true}', prompt=100, out=30, reasoning=20))
    v, r = openai_compat.ask_structured(
        "q", Verdict, system="rubric", model="deepseek-x"
    )
    assert v == Verdict(ok=True)
    assert (r.input_tokens, r.output_tokens, r.thinking_tokens) == (100, 10, 20)
    assert r.model == "deepseek-x" and r.finish_reason == "stop"
    call = client.calls[0]
    assert call["response_format"] == {"type": "json_object"}
    system = call["messages"][0]["content"]
    assert system.startswith("rubric") and "JSON schema" in system and '"ok"' in system
    assert call["messages"][1] == {"role": "user", "content": "q"}


def test_json_that_does_not_match_the_schema_raises(fake):
    fake(completion('{"ok": "maybe"}'))
    with pytest.raises(StructuredOutputError) as e:
        openai_compat.ask_structured("q", Verdict, model="deepseek-chat")
    assert e.value.raw == '{"ok": "maybe"}' and e.value.response is not None


def test_cut_off_reply_raises(fake):
    fake(completion('{"ok": tr', finish="length"))
    with pytest.raises(StructuredOutputError, match="max_tokens"):
        openai_compat.ask_structured("q", Verdict, model="deepseek-chat")


def test_429_with_retry_after_becomes_llm_error_and_is_retried(fake):
    client = fake(status_error(429, "2"), completion('{"ok": false}'))
    v, _ = openai_compat.ask_structured("q", Verdict, model="deepseek-chat")
    assert v.ok is False and len(client.calls) == 2


def test_401_is_not_retried(fake):
    client = fake(status_error(401))
    with pytest.raises(LLMError) as e:
        openai_compat.ask_structured("q", Verdict, model="deepseek-chat")
    assert e.value.status == 401 and len(client.calls) == 1


def test_timeout_becomes_llm_error_without_status(fake):
    req = httpx2.Request("POST", "https://api.deepseek.com")
    fake(*[openai.APITimeoutError(request=req)] * 3)
    with pytest.raises(LLMError) as e:
        openai_compat.ask_structured("q", Verdict, model="deepseek-chat")
    assert e.value.status is None


NEMOTRON = "nvidia/nemotron-3.5-super-vl:free"


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("deepseek-chat", "deepseek"),
        (NEMOTRON, "openrouter"),
        ("gemini-3.8-flash", None),
    ],
)
def test_provider_comes_from_the_model_id(model, provider):
    assert openai_compat.provider_for(model) == provider


def test_deepseek_gets_json_mode(fake):
    client = fake(completion('{"ok": true}'))
    openai_compat.ask_structured("q", Verdict, model="deepseek-chat")
    assert client.calls[0]["response_format"] == {"type": "json_object"}


def test_openrouter_gets_the_json_schema(fake):
    client = fake(completion('{"ok": true}'))
    openai_compat.ask_structured("q", Verdict, model=NEMOTRON)
    fmt = client.calls[0]["response_format"]
    assert fmt["type"] == "json_schema"
    assert fmt["json_schema"]["name"] == "Verdict"
    assert fmt["json_schema"]["schema"] == Verdict.model_json_schema()
    assert client.calls[0]["model"] == NEMOTRON


def test_a_gemini_model_id_is_refused():
    with pytest.raises(ValueError, match="not an OpenAI-compatible"):
        openai_compat.ask_structured("q", Verdict, model="gemini-3.8-flash")


def test_temperature_is_sent_only_when_given(fake):
    client = fake(completion('{"ok": true}'), completion('{"ok": true}'))

    openai_compat.ask_structured("q", Verdict, model="deepseek-x", temperature=0.0)
    openai_compat.ask_structured("q", Verdict, model="deepseek-x")

    assert client.calls[0]["temperature"] == 0.0
    # omit is the SDK's "leave it out of the request" marker.
    assert client.calls[1]["temperature"] is openai.omit
