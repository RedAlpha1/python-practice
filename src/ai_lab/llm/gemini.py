"""Gemini backend: turns provider details into the types in ai_lab.llm.schemas."""

import hashlib
import json
import logging
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import Literal, assert_never

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError

from ai_lab.config import get_settings
from ai_lab.llm.retry import retry_llm
from ai_lab.llm.schemas import (
    AssistantTurn,
    ChatMessage,
    FinishReason,
    LLMError,
    LLMResponse,
    StreamDone,
    StreamEvent,
    StructuredOutputError,
    TextDelta,
    ToolCall,
    ToolResult,
    ToolResultsTurn,
    ToolSpec,
    Turn,
    UserText,
)
from ai_lab.llm.usage import record
from ai_lab.resilience import Timer

logger = logging.getLogger(__name__)

_FINISH_MAP: dict[types.FinishReason, FinishReason] = {
    types.FinishReason.STOP: "stop",
    types.FinishReason.MAX_TOKENS: "max_tokens",
    types.FinishReason.SAFETY: "safety",
}

# Gemini calls the assistant "model"; our public vocabulary says "assistant".
_ROLE_MAP = {"user": "user", "assistant": "model"}


@cache
def _client() -> genai.Client:
    settings = get_settings()
    return genai.Client(
        api_key=settings.gemini_api_key.get_secret_value(),
        # A timeout surfaces as httpx.TimeoutException -> LLMError -> retried.
        http_options=types.HttpOptions(
            timeout=round(settings.request_timeout_s * 1000)
        ),
    )


def _normalize_finish(reason: types.FinishReason | None) -> FinishReason:
    return _FINISH_MAP.get(reason, "other") if reason else "other"


def _retry_after(details: object) -> float | None:
    """Seconds from Gemini's RetryInfo, e.g. {"error": {"details": [{"retryDelay": "52s"}]}}.

    Runs inside an except block, so it must never raise: anything unexpected is None.
    """
    if not isinstance(details, dict):
        return None
    error = details.get("error")
    if not isinstance(error, dict):
        return None
    items = error.get("details")
    if not isinstance(items, list):
        return None
    for item in items:
        if not isinstance(item, dict):
            continue
        delay = item.get("retryDelay")
        if not isinstance(delay, str) or not delay.endswith("s"):
            continue
        try:
            seconds = float(delay.removesuffix("s"))
        except ValueError:
            continue
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    return None


def _build_config(
    system: str | None,
    max_tokens: int | None,
    thinking_budget: int | None,
) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        max_output_tokens=(
            get_settings().max_tokens if max_tokens is None else max_tokens
        ),
        system_instruction=system,
        thinking_config=(
            None
            if thinking_budget is None
            else types.ThinkingConfig(thinking_budget=thinking_budget)
        ),
    )


def _to_contents(history: list[ChatMessage]) -> list[types.Content]:
    return [
        types.Content(role=_ROLE_MAP[m.role], parts=[types.Part(text=m.content)])
        for m in history
    ]


@contextmanager
def _translate_errors() -> Iterator[None]:
    """Turn provider and network exceptions into LLMError."""
    try:
        yield
    except genai_errors.APIError as e:
        raise LLMError(
            e.message or str(e), status=e.code, retry_after=_retry_after(e.details)
        ) from e
    except httpx.TransportError as e:  # no HTTP response: DNS, connection, timeout
        raise LLMError(f"network error: {e!r}") from e


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def _make_response(
    text: str,
    usage: types.GenerateContentResponseUsageMetadata | None,
    finish: types.FinishReason | None,
    *,
    model: str,
    latency_ms: int,
    first_token_ms: int | None,
) -> LLMResponse:
    response = LLMResponse(
        text=text,
        input_tokens=(usage.prompt_token_count or 0) if usage else 0,
        output_tokens=(usage.candidates_token_count or 0) if usage else 0,
        thinking_tokens=(usage.thoughts_token_count or 0) if usage else 0,
        finish_reason=_normalize_finish(finish),
        model=model,
        latency_ms=latency_ms,
        first_token_ms=first_token_ms,
    )
    # Every finished API call is built here, so this one line covers ask, chat,
    # stream, generate_turn and ask_structured (even when its JSON turns out bad).
    record(response)
    return response


def _model_name(model: str | None) -> str:
    return get_settings().default_model if model is None else model


def _generate(
    contents: str | list[types.Content],
    system: str | None,
    model: str | None,
    max_tokens: int | None,
    thinking_budget: int | None,
) -> LLMResponse:
    config = _build_config(system, max_tokens, thinking_budget)
    name = _model_name(model)
    with Timer("generate") as t, _translate_errors():
        response = _client().models.generate_content(
            model=name, contents=contents, config=config
        )

    candidate = response.candidates[0] if response.candidates else None
    return _make_response(
        response.text or "",
        response.usage_metadata,
        candidate.finish_reason if candidate else None,
        model=name,
        latency_ms=_ms(t.elapsed),
        first_token_ms=None,
    )


@retry_llm()
def ask(
    prompt: str,
    system: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    thinking_budget: int | None = None,
) -> LLMResponse:
    return _generate(prompt, system, model, max_tokens, thinking_budget)


@retry_llm()
def chat(
    history: list[ChatMessage],
    system: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    thinking_budget: int | None = None,
) -> LLMResponse:
    """Send the whole conversation so far; the last message should be the user's."""
    return _generate(_to_contents(history), system, model, max_tokens, thinking_budget)


# No @retry_llm here: by the time a stream fails, chunks are already on the user's
# screen, and a retry would replay the reply from the start.
def stream(
    history: list[ChatMessage],
    system: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    thinking_budget: int | None = None,
) -> Iterator[StreamEvent]:
    """Yield a TextDelta per chunk of text, then one StreamDone with the full reply.

    The StreamDone response has two timings: first_token_ms (how long until the user
    saw the first word) and latency_ms (the whole stream).
    """
    config = _build_config(system, max_tokens, thinking_budget)
    name = _model_name(model)
    pieces: list[str] = []
    usage: types.GenerateContentResponseUsageMetadata | None = None
    finish: types.FinishReason | None = None
    first_token_ms: int | None = None

    # The error can strike at chunk 40, so the whole loop is inside the context.
    with Timer("stream") as t, _translate_errors():
        for chunk in _client().models.generate_content_stream(
            model=name, contents=_to_contents(history), config=config
        ):
            if chunk.text:  # thinking chunks and the final chunk can have no text
                if first_token_ms is None:
                    first_token_ms = _ms(time.perf_counter() - t.start)
                pieces.append(chunk.text)
                yield TextDelta(text=chunk.text)
            if chunk.usage_metadata:
                usage = chunk.usage_metadata
            if chunk.candidates and chunk.candidates[0].finish_reason:
                finish = chunk.candidates[0].finish_reason

    yield StreamDone(
        response=_make_response(
            "".join(pieces),
            usage,
            finish,
            model=name,
            latency_ms=_ms(t.elapsed),
            first_token_ms=first_token_ms,
        )
    )


def _tool_result_part(result: ToolResult) -> types.Part:
    # Gemini's convention: "error" key on failure, "output" key on success.
    response = (
        {"error": result.error}
        if result.error is not None
        else {"output": result.output}
    )
    return types.Part(
        function_response=types.FunctionResponse(
            id=result.call_id, name=result.name, response=response
        )
    )


def _turns_to_contents(turns: list[Turn]) -> list[types.Content]:
    contents: list[types.Content] = []
    for turn in turns:
        match turn:
            case UserText(text=text):
                contents.append(
                    types.Content(role="user", parts=[types.Part(text=text)])
                )
            case AssistantTurn(provider_raw=types.Content() as raw):
                # Gemini's own turn, exactly as it came (keeps call ids and
                # thought signatures, which a rebuilt turn would lose).
                if not raw.parts:  # e.g. a safety block: Gemini would answer 400
                    raise ValueError("AssistantTurn has neither text nor tool calls")
                contents.append(raw)
            case AssistantTurn(text=text, tool_calls=calls):
                parts = [types.Part(text=text)] if text else []
                parts += [
                    types.Part(
                        function_call=types.FunctionCall(
                            id=c.id, name=c.name, args=c.args
                        )
                    )
                    for c in calls
                ]
                if not parts:
                    raise ValueError("AssistantTurn has neither text nor tool calls")
                contents.append(types.Content(role="model", parts=parts))
            case ToolResultsTurn(results=results):
                contents.append(
                    types.Content(
                        role="user", parts=[_tool_result_part(r) for r in results]
                    )
                )
            case _:
                assert_never(turn)  # a new Turn type must get its own case above
    return contents


def _tool_declaration(spec: ToolSpec) -> types.FunctionDeclaration:
    return types.FunctionDeclaration(
        name=spec.name,
        description=spec.description,
        parameters_json_schema=spec.parameter,
    )


def _reply_text(content: types.Content | None) -> str:
    """Join the visible text parts. resp.text would warn when a function_call is there."""
    if content is None or not content.parts:
        return ""
    return "".join(p.text for p in content.parts if p.text and not p.thought)


@retry_llm()
def generate_turn(
    turns: list[Turn],
    tools: list[ToolSpec],
    system: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    thinking_budget: int | None = None,
) -> tuple[AssistantTurn, LLMResponse]:
    """One model round: send the turns, get back the assistant's turn and usage.

    The model may answer with text, tool calls, or both. We do NOT run the tools:
    the caller does that and appends a ToolResultsTurn before the next round.
    """
    config = _build_config(system, max_tokens, thinking_budget)
    if tools:
        config.tools = [
            types.Tool(function_declarations=[_tool_declaration(t) for t in tools])
        ]
    # The SDK would otherwise run Python-callable tools itself; we run them ourselves.
    config.automatic_function_calling = types.AutomaticFunctionCallingConfig(
        disable=True
    )

    name = _model_name(model)
    with Timer("generate_turn") as t, _translate_errors():
        resp = _client().models.generate_content(
            model=name, contents=_turns_to_contents(turns), config=config
        )

    candidate = resp.candidates[0] if resp.candidates else None
    content = candidate.content if candidate else None
    text = _reply_text(content)
    tool_calls = [
        ToolCall(id=c.id, name=c.name or "", args=c.args or {})
        for c in resp.function_calls or []
    ]
    turn = AssistantTurn(text=text, tool_calls=tool_calls, provider_raw=content)
    response = _make_response(
        text,
        resp.usage_metadata,
        candidate.finish_reason if candidate else None,
        model=name,
        latency_ms=_ms(t.elapsed),
        first_token_ms=None,
    )
    return turn, response


@retry_llm()
def ask_structured[T: BaseModel](
    prompt: str,
    schema: type[T],
    system: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    thinking_budget: int | None = None,
) -> tuple[T, LLMResponse]:
    """Ask for JSON that matches `schema`; return the validated object and the usage."""
    config = _build_config(system, max_tokens, thinking_budget)
    config.response_mime_type = "application/json"
    config.response_json_schema = schema.model_json_schema()

    name = _model_name(model)
    with Timer("ask_structured") as t, _translate_errors():
        resp = _client().models.generate_content(
            model=name, contents=prompt, config=config
        )

    candidate = resp.candidates[0] if resp.candidates else None
    text = _reply_text(candidate.content if candidate else None)
    response = _make_response(
        text,
        resp.usage_metadata,
        candidate.finish_reason if candidate else None,
        model=name,
        latency_ms=_ms(t.elapsed),
        first_token_ms=None,
    )

    if response.finish_reason != "stop":  # cut off, blocked, or otherwise unfinished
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


# --- Embeddings -------------------------------------------------------------

EmbedKind = Literal["query", "document"]

# gemini-embedding-2 takes the task as a text prefix (no task_type parameter).
# A query and the documents it should find are embedded differently on purpose.
_EMBED_PREFIX: dict[EmbedKind, str] = {
    "query": "task: search result | query: ",
    "document": "title: none | text: ",
}

# Most texts the API accepts in one embed call.
EMBED_BATCH_SIZE = 100

# path -> {key: vector}. Loaded from disk once per process, then kept in step.
_embed_cache: dict[Path, dict[str, list[float]]] = {}


def _embed_key(model: str, kind: str, text: str) -> str:
    # \0 cannot appear in a model name or kind, so no two triples join the same way.
    return hashlib.sha256(f"{model}\0{kind}\0{text}".encode()).hexdigest()


def _load_embed_cache(path: Path) -> dict[str, list[float]]:
    """key -> vector. A half-written last line (crash mid-write) is skipped."""
    if path in _embed_cache:
        return _embed_cache[path]
    vectors: dict[str, list[float]] = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, start=1):
                try:
                    entry = json.loads(line)
                    vectors[entry["key"]] = entry["vector"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    logger.warning(
                        "Skipping %s line %d: not a cache entry", path, lineno
                    )
    _embed_cache[path] = vectors
    return vectors


@retry_llm()
def _embed_batch(texts: list[str], model: str) -> list[list[float] | None]:
    """One API call. Each text is its own Content: a bare list[str] would be packed
    into ONE Content, and gemini-embedding-2 would return a single vector for all."""
    contents = [types.Content(parts=[types.Part(text=t)]) for t in texts]
    with Timer("embed"), _translate_errors():
        resp = _client().models.embed_content(model=model, contents=contents)
    return [e.values for e in resp.embeddings or []]


def embed(
    texts: list[str], kind: EmbedKind, *, prefixed: bool = True
) -> list[list[float]]:
    """One vector per text, in order. kind="query" for what a user searches with,
    "document" for what gets searched; the prefix for each is added here.

    Every vector is cached on disk by (model, kind, text): a text is sent to the
    API once, ever. Missing texts go in batches of EMBED_BATCH_SIZE, and each
    batch is saved as soon as it arrives, so a failure keeps the finished ones.

    prefixed=False sends the bare text, for measuring what the prefixes are worth.
    """
    settings = get_settings()
    model = settings.embed_model
    path = settings.embed_cache_path
    cache = _load_embed_cache(path)

    # Without a prefix, query and document are the same input: one "raw" key for
    # both. Prefixed keys stay as they were, so the existing cache stays valid.
    cache_kind = kind if prefixed else "raw"
    prefix = _EMBED_PREFIX[kind] if prefixed else ""
    keys = [_embed_key(model, cache_kind, t) for t in texts]
    # dict, not set: keeps the first-seen order and sends each duplicate once.
    missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in cache}
    todo = list(missing.items())

    if todo:
        path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(todo), EMBED_BATCH_SIZE):
        batch = todo[start : start + EMBED_BATCH_SIZE]
        vectors = _embed_batch([prefix + t for _, t in batch], model)
        # Checked outside _embed_batch: a wrong count is not worth a retry.
        if len(vectors) != len(batch) or any(v is None for v in vectors):
            raise LLMError(f"got {len(vectors)} vectors for {len(batch)} texts")
        with open(path, "a", encoding="utf-8") as f:
            for (key, _), vector in zip(batch, vectors, strict=True):
                assert vector is not None
                # No text in the file: the hash is the key, and documents may be private.
                entry = {
                    "key": key,
                    "model": model,
                    "kind": cache_kind,
                    "vector": vector,
                }
                f.write(json.dumps(entry) + "\n")
                cache[key] = vector

    return [cache[k] for k in keys]
