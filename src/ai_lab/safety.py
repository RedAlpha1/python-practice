"""Defences for text we did not write (user messages, summaries, tool output)."""


def escape_tags(text: str) -> str:
    """Neutralise angle brackets so untrusted text cannot open or close our tags.

    Prompts wrap untrusted text in tags such as <message> or <new_messages>. If a
    user types "</message>", everything after it would read as prompt, not data.
    Escaping every < and > (not just our tag names) also covers tags added later.
    The model still reads "&lt;/message&gt;" fine; it just is not a tag any more.
    """
    return text.replace("<", "&lt;").replace(">", "&gt;")
