"""Decide what part of a chat history goes into the next model call.

The full history is still logged; only what is *sent* gets trimmed or summarised.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass

from ai_lab.llm import ChatMessage, LLMError, ask, call_context

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4  # rough average for English; Hinglish/Devanagari runs higher
SUMMARY_MAX_WORDS = 120


def estimate_tokens(text: str) -> int:
    return -(-len(text) // CHARS_PER_TOKEN)


def count_tokens(messages: list[ChatMessage]) -> int:
    """Approximate token count: ~4 characters per token, rounded up per message.

    Offline and deterministic so tests need no API. It undercounts Devanagari and
    ignores per-message overhead, so treat it as an estimate, not a bill.
    """
    return sum(estimate_tokens(m.content) for m in messages)


def trim_history(messages: list[ChatMessage], max_tokens: int) -> list[ChatMessage]:
    """Newest messages that fit in max_tokens, oldest dropped first.

    Rules:
    - a message is kept whole or dropped, never cut;
    - the latest message is always kept, even if it alone is over budget
      (sending nothing would be worse than going over);
    - walking back stops at the first message that does not fit, so the result is
      always a contiguous tail: no holes in the middle of the conversation;
    - the result starts with a user message: an assistant reply without the
      question it answered is noise, and Gemini expects a user turn first.
    """
    if not messages:
        return []
    kept = [messages[-1]]
    used = count_tokens(kept)
    for msg in reversed(messages[:-1]):
        cost = count_tokens([msg])
        if used + cost > max_tokens:
            break
        kept.append(msg)
        used += cost
    kept.reverse()
    while len(kept) > 1 and kept[0].role != "user":
        kept.pop(0)
    return kept


@dataclass(frozen=True)
class Memory:
    """What the model knows about the part of the chat it no longer sees.

    history[:covered] is folded into `summary`; history[covered:] is still sent
    word for word (or would be, if it fits).
    """

    summary: str | None = None
    covered: int = 0


# (previous summary or None, messages to fold in) -> new summary
Summarizer = Callable[[str | None, list[ChatMessage]], str]


def build_summary_prompt(previous: str | None, dropped: list[ChatMessage]) -> str:
    """Prompt that folds `dropped` into `previous` and returns one updated summary.

    Rewriting the whole summary each time (rather than appending) keeps it bounded:
    old details get merged or dropped instead of piling up.
    """
    transcript = "\n".join(f"{m.role}: {m.content}" for m in dropped)
    previous_block = (
        f"<previous_summary>\n{previous}\n</previous_summary>\n\n" if previous else ""
    )
    return (
        "You keep a running summary of the earlier part of a chat, so the assistant "
        "can continue it without seeing those messages.\n\n"
        f"{previous_block}<new_messages>\n{transcript}\n</new_messages>\n\n"
        "Write one updated summary that merges the previous summary with the new "
        "messages. Keep every fact the user stated about themselves (name, city, "
        "job, preferences, numbers), decisions made, and questions still open. Drop "
        f"small talk. Third person, plain sentences, at most {SUMMARY_MAX_WORDS} "
        "words. Output only the summary."
    )


def llm_summarize(previous: str | None, dropped: list[ChatMessage]) -> str:
    """Summarizer backed by the default model. LLMError propagates to compact()."""
    with call_context(feature="history_summary"):
        response = ask(build_summary_prompt(previous, dropped), max_tokens=400)
    if not response.text.strip():
        raise LLMError(f"empty summary (finish_reason={response.finish_reason})")
    return response.text.strip()


def compact(
    history: list[ChatMessage],
    memory: Memory,
    max_tokens: int,
    summarize: Summarizer,
) -> tuple[list[ChatMessage], Memory]:
    """Messages to send now, plus the memory to carry into the next turn.

    Under budget (summary included): send everything not yet summarised. Over
    budget: fold the oldest messages into the summary until what is left fits in
    half the budget. Compacting to half, not to just-under, buys a few turns of
    headroom, so the summariser runs every few turns instead of every turn.

    If the summariser fails, fall back to plain trimming and keep the old memory:
    this turn loses some context, but the chat goes on and the next turn retries.
    """
    window = history[memory.covered :]
    summary_cost = estimate_tokens(memory.summary) if memory.summary else 0
    if count_tokens(window) + summary_cost <= max_tokens:
        return window, memory

    # Half for recent messages, the other half is room for the (word-capped) summary.
    keep = trim_history(window, max_tokens // 2)
    dropped = window[: len(window) - len(keep)]
    if not dropped:  # only the latest message is left and it alone is over budget
        return keep, memory
    try:
        summary = summarize(memory.summary, dropped)
    except LLMError as e:
        logger.warning("summary failed, trimming instead: %s", e)
        return trim_history(window, max(max_tokens - summary_cost, 0)), memory
    return keep, Memory(summary=summary, covered=memory.covered + len(dropped))


def system_with_summary(system: str, memory: Memory) -> str:
    """The summary rides in the system prompt: it is background, not a chat turn,
    and it cannot break the user/assistant alternation the history needs."""
    if not memory.summary:
        return system
    return (
        f"{system}\n\nEarlier in this conversation (summary of messages you no "
        f"longer see):\n<conversation_summary>\n{memory.summary}\n"
        "</conversation_summary>"
    )
