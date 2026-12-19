"""Backend for providers that speak the OpenAI API: DeepSeek and OpenRouter.

Only ask_structured for now: the judge is its one user. It returns the same
types as the Gemini backend (LLMResponse, LLMError, StructuredOutputError), so
callers don't care which provider answered. Call it through
ai_lab.llm.ask_structured, which routes by model id:
"deepseek-chat" -> DeepSeek, "vendor/model" (has a slash) -> OpenRouter.

Structured output differs by provider. DeepSeek's JSON mode guarantees valid
JSON, not a schema. OpenRouter passes a JSON schema to models that support it.
Either way the schema is also in the system instruction, and Pydantic does
the real check.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from typing import Any, Literal

import openai
from openai import omit
from openai.types.chat.completion_create_params import ResponseFormat
from pydantic import BaseModel, SecretStr

from ai_lab.config import get_settings
from ai_lab.llm.retry import retry_llm
from ai_lab.llm.schemas import FinishReason, LLMError, LLMResponse, parse_structured
from ai_lab.llm.usage import record
from ai_lab.resilience import Timer

Provider = Literal["deepseek", "openrouter"]

# Send the JSON schema itself (OpenRouter), or only ask for JSON (DeepSeek).
# The provider's key and base URL are the settings <provider>_api_key and
# <provider>_base_url.
_SCHEMA_MODE: dict[Provider, bool] = {"deepseek": False, "openrouter": True}

_FINISH_MAP: dict[str, FinishReason] = {
    "stop": "stop",
    "length": "max_tokens",
    "content_filter": "safety",
}


def provider_for(model: str) -> Provider | None:
    """Which provider serves this model id, or None (not ours: Gemini)."""
    if model.startswith("deepseek-"):
        return "deepseek"
    if "/" in model:  # OpenRouter ids are "vendor/model", e.g. nvidia/...:free
        return "openrouter"
    return None


@cache
def _client(provider: Provider) -> openai.OpenAI:
    settings = get_settings()
    key: SecretStr | None = getattr(settings, f"{provider}_api_key")
    if key is None:
        raise LLMError(f"{provider.upper()}_API_KEY is not set in .env")
    return openai.OpenAI(
        api_key=key.get_secret_value(),
        base_url=getattr(settings, f"{provider}_base_url"),
        timeout=settings.request_timeout_s,
        max_retries=0,  # retry_llm decides, same as for Gemini
    )


def _response_format(schema: type[BaseModel], provider: Provider) -> ResponseFormat:
    if not _SCHEMA_MODE[provider]:
        return {"type": "json_object"}
    # strict=False: strict mode demands additionalProperties=false everywhere,
    # which Pydantic schemas don't set. Pydantic checks the reply anyway.
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "strict": False,
            "schema": schema.model_json_schema(),
        },
    }


def _retry_after(headers: object) -> float | None:
    """Seconds from a Retry-After header. Runs in an except block: never raises."""
    try:
        value = headers.get("retry-after")  # type: ignore[attr-defined]
        seconds = float(value) if value is not None else None
    except (AttributeError, TypeError, ValueError):
        return None
    return seconds if seconds is not None and seconds >= 0 else None


@contextmanager
def _translate_errors() -> Iterator[None]:
    """Turn SDK and network exceptions into LLMError."""
    try:
        yield
    except openai.APIStatusError as e:
        raise LLMError(
            str(e.message),
            status=e.status_code,
            retry_after=_retry_after(e.response.headers),
        ) from e
    except openai.APIConnectionError as e:  # includes timeouts: no HTTP response
        raise LLMError(f"network error: {e!r}") from e


def schema_instruction(schema: type[BaseModel]) -> str:
    # JSON mode (DeepSeek) needs the word "json" in the prompt, and works better
    # with the exact shape spelled out.
    return (
        "Reply with a single JSON object only, no other text. It must match "
        f"this JSON schema:\n{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
    )


def _token_counts(usage: Any) -> tuple[int, int, int]:
    """(input, output, thinking). Gemini counts thinking apart from output;
    OpenAI-style usage includes it in completion_tokens, so split it out."""
    if usage is None:
        return 0, 0, 0
    details = getattr(usage, "completion_tokens_details", None)
    thinking = getattr(details, "reasoning_tokens", None) or 0
    completion = usage.completion_tokens or 0
    return usage.prompt_tokens or 0, max(completion - thinking, 0), thinking


@retry_llm()
def ask_structured[T: BaseModel](
    prompt: str,
    schema: type[T],
    system: str | None = None,
    *,
    model: str,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> tuple[T, LLMResponse]:
    """Ask for JSON that matches `schema`; return the validated object and the usage."""
    provider = provider_for(model)
    if provider is None:
        raise ValueError(f"not an OpenAI-compatible model id: {model!r}")
    system_text = "\n\n".join(filter(None, [system, schema_instruction(schema)]))

    with Timer("openai_compat.ask_structured") as t, _translate_errors():
        resp = _client(provider).chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_text},
                {"role": "user", "content": prompt},
            ],
            response_format=_response_format(schema, provider),
            max_tokens=get_settings().max_tokens if max_tokens is None else max_tokens,
            # omit: not sent at all. Some providers reject it for some models.
            temperature=omit if temperature is None else temperature,
        )

    choice = resp.choices[0] if resp.choices else None
    text = (choice.message.content if choice else None) or ""
    finish: FinishReason = "other"
    if choice and choice.finish_reason:
        finish = _FINISH_MAP.get(choice.finish_reason, "other")
    input_tokens, output_tokens, thinking = _token_counts(resp.usage)
    response = LLMResponse(
        text=text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        thinking_tokens=thinking,
        finish_reason=finish,
        model=model,
        latency_ms=round(t.elapsed * 1000),
        first_token_ms=None,
    )
    record(response)
    return parse_structured(text, schema, response), response
