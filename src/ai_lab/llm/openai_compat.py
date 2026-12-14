"""Backend for providers that speak the OpenAI API: DeepSeek and OpenRouter.

Only ask_structured for now: the judge is its one user. It returns the same
types as the Gemini backend (LLMResponse, LLMError, StructuredOutputError), so
callers don't care which provider answered.

The provider comes from the model id: "deepseek-chat" -> DeepSeek,
"vendor/model" (has a slash) -> OpenRouter.

Structured output differs by provider. DeepSeek's JSON mode guarantees valid
JSON, not a schema. OpenRouter passes a JSON schema to models that support it.
Either way the schema is also in the system instruction, and Pydantic does
the real check.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from typing import Literal

import openai
from openai.types.chat.completion_create_params import ResponseFormat
from pydantic import BaseModel, ValidationError

from ai_lab.config import get_settings
from ai_lab.llm.retry import retry_llm
from ai_lab.llm.schemas import (
    FinishReason,
    LLMError,
    LLMResponse,
    StructuredOutputError,
)
from ai_lab.llm.usage import record
from ai_lab.resilience import Timer

_FINISH_MAP: dict[str, FinishReason] = {
    "stop": "stop",
    "length": "max_tokens",
    "content_filter": "safety",
}


Provider = Literal["deepseek", "openrouter"]


@dataclass(frozen=True)
class _ProviderConfig:
    key_name: str  # the .env variable, for the error message
    schema_mode: bool  # send the JSON schema, not just "JSON please"


_PROVIDERS: dict[Provider, _ProviderConfig] = {
    "deepseek": _ProviderConfig("DEEPSEEK_API_KEY", schema_mode=False),
    "openrouter": _ProviderConfig("OPENROUTER_API_KEY", schema_mode=True),
}


def provider_for(model: str) -> Provider | None:
    """Which provider serves this model id, or None (not ours: Gemini)."""
    if model.startswith("deepseek-"):
        return "deepseek"
    if "/" in model:  # OpenRouter ids are "vendor/model", e.g. nvidia/...:free
        return "openrouter"
    return None


def handles(model: str) -> bool:
    return provider_for(model) is not None


@cache
def _client(provider: Provider) -> openai.OpenAI:
    settings = get_settings()
    key, base_url = {
        "deepseek": (settings.deepseek_api_key, settings.deepseek_base_url),
        "openrouter": (settings.openrouter_api_key, settings.openrouter_base_url),
    }[provider]
    if key is None:
        raise LLMError(f"{_PROVIDERS[provider].key_name} is not set in .env")
    return openai.OpenAI(
        api_key=key.get_secret_value(),
        base_url=base_url,
        timeout=settings.request_timeout_s,
        max_retries=0,  # retry_llm decides, same as for Gemini
    )


def _response_format(schema: type[BaseModel], schema_mode: bool) -> ResponseFormat:
    if not schema_mode:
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


@retry_llm()
def ask_structured[T: BaseModel](
    prompt: str,
    schema: type[T],
    system: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    thinking_budget: int | None = None,  # Gemini-only; kept for the same signature
) -> tuple[T, LLMResponse]:
    """Ask for JSON that matches `schema`; return the validated object and the usage."""
    settings = get_settings()
    name = model or settings.deepseek_model
    provider = provider_for(name)
    if provider is None:
        raise ValueError(f"not an OpenAI-compatible model id: {name!r}")
    system_text = "\n\n".join(filter(None, [system, schema_instruction(schema)]))

    with Timer("openai_compat.ask_structured") as t, _translate_errors():
        resp = _client(provider).chat.completions.create(
            model=name,
            messages=[
                {"role": "system", "content": system_text},
                {"role": "user", "content": prompt},
            ],
            response_format=_response_format(schema, _PROVIDERS[provider].schema_mode),
            max_tokens=settings.max_tokens if max_tokens is None else max_tokens,
        )

    choice = resp.choices[0] if resp.choices else None
    text = (choice.message.content if choice else None) or ""
    usage = resp.usage
    details = getattr(usage, "completion_tokens_details", None) if usage else None
    thinking = (getattr(details, "reasoning_tokens", None) or 0) if details else 0
    completion = (usage.completion_tokens or 0) if usage else 0
    response = LLMResponse(
        text=text,
        input_tokens=(usage.prompt_tokens or 0) if usage else 0,
        # Gemini counts thinking apart from output; match that here.
        output_tokens=max(completion - thinking, 0),
        thinking_tokens=thinking,
        finish_reason=_FINISH_MAP.get(choice.finish_reason, "other")
        if choice and choice.finish_reason
        else "other",
        model=name,
        latency_ms=round(t.elapsed * 1000),
        first_token_ms=None,
    )
    record(response)

    if response.finish_reason != "stop":
        raise StructuredOutputError(
            f"reply is not a finished answer (finish_reason={response.finish_reason})",
            raw=text,
            response=response,
        )
    try:
        return schema.model_validate_json(text), response
    except ValidationError as e:
        raise StructuredOutputError(
            f"model output does not match {schema.__name__}: {e}",
            raw=text,
            response=response,
        ) from e
