from pathlib import Path
from textwrap import dedent

from ai_lab.models import Conversation, load_conversations

# System prompts live here, not in the scripts, so evals test the real text: an
# eval of a copy can pass while the shipped prompt is broken.
CHATBOT_SYSTEM = "You are a concise assistant. Keep answers under 3 sentences."
ASSISTANT_SYSTEM = (
    "You are a helpful assistant. Use get_time for any question about the current time. "
    "Use search_sessions when the user asks about their past chats. Keep answers short."
)


def build_summary_prompt(conv: Conversation, max_messages: int = 6) -> str:
    recent = conv.messages[-max_messages:]
    transcript = "\n".join(f"{m.role}: {m.content}" for m in recent)

    header = dedent(f"""\
        You are an assistant that summarizes chat conversations.

        Conversation ID: {conv.id}
        Model: {conv.model}
        Started: {conv.started_at[:10]}
        Messages shown: {len(recent)} of {len(conv.messages)}
    """)

    return f"{header}\n<transcript>\n{transcript}\n</transcript>\n\nSummarize this conversation in 2 sentences."


if __name__ == "__main__":
    convs = load_conversations(Path("data/chats.jsonl"))
    longest = max(convs, key=lambda c: len(c.messages))
    print(build_summary_prompt(longest))
