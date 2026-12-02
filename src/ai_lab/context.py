"""Decide what part of a chat history goes into the next model call.

The full history is still logged; only what is *sent* gets trimmed.
"""

from ai_lab.llm import ChatMessage

CHARS_PER_TOKEN = 4  # rough average for English; Hinglish/Devanagari runs higher


def count_tokens(messages: list[ChatMessage]) -> int:
    """Approximate token count: ~4 characters per token, rounded up per message.

    Offline and deterministic so tests need no API. It undercounts Devanagari and
    ignores per-message overhead, so treat it as an estimate, not a bill.
    """
    return sum(-(-len(m.content) // CHARS_PER_TOKEN) for m in messages)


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
