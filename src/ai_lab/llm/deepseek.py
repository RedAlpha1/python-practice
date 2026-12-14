"""DeepSeek backend, through the OpenAI SDK (DeepSeek speaks the OpenAI API).

Only ask_structured for now: the judge is its one user. It returns the same
types as the Gemini backend (LLMResponse, LLMError, StructuredOutputError), so
callers don't care which provider answered.

DeepSeek's JSON mode guarantees valid JSON, not a schema: there is no
response_json_schema. So the schema goes in the system instruction and
Pydantic does the real check.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache

import openai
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


@cache
def _client() -> openai.OpenAI:
    settings = get_settings()
    if settings.deepseek_api_key is None:
        raise LLMError("DEEPSEEK_API_KEY is not set in .env")
    return openai.OpenAI(
        api_key=settings.deepseek_api_key.get_secret_value(),
        base_url=settings.deepseek_base_url,
        timeout=settings.request_timeout_s,
        max_retries=0,  # retry_llm decides, same as for Gemini
    )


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
    # DeepSeek's JSON mode needs the word "json" in the prompt, and works better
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
    system_text = "\n\n".join(filter(None, [system, schema_instruction(schema)]))

    with Timer("deepseek.ask_structured") as t, _translate_errors():
        resp = _client().chat.completions.create(
            model=name,
            messages=[
                {"role": "system", "content": system_text},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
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
