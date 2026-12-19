"""Public LLM API. Import from here, not from the backend modules."""

from pydantic import BaseModel

from ai_lab.llm import gemini, openai_compat
from ai_lab.llm.gemini import ask, chat, embed, stream
from ai_lab.llm.schemas import (
    ChatMessage,
    FinishReason,
    LLMError,
    LLMResponse,
    StreamDone,
    StreamEvent,
    StructuredOutputError,
    TextDelta,
    from_message,
    to_message,
)
from ai_lab.llm.usage import call_context, log_usage_to


def ask_structured[T: BaseModel](
    prompt: str,
    schema: type[T],
    system: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    thinking_budget: int | None = None,
    temperature: float | None = None,
) -> tuple[T, LLMResponse]:
    """Ask for JSON matching `schema`, from whichever provider serves `model`:
    Gemini by default, DeepSeek or OpenRouter by model id (see openai_compat)."""
    if model is not None and openai_compat.provider_for(model):
        return openai_compat.ask_structured(
            prompt,
            schema,
            system,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    return gemini.ask_structured(
        prompt, schema, system, model, max_tokens, thinking_budget, temperature
    )


__all__ = [
    "ChatMessage",
    "FinishReason",
    "LLMError",
    "LLMResponse",
    "StreamDone",
    "StreamEvent",
    "StructuredOutputError",
    "TextDelta",
    "ask",
    "ask_structured",
    "call_context",
    "chat",
    "embed",
    "from_message",
    "log_usage_to",
    "stream",
    "to_message",
]
