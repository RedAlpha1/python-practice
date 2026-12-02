"""Turn 2 states a fact, turn 30 needs it: plain trimming vs rolling summary.

Turns 1-29 are scripted with canned bot replies, so they cost nothing. Only the
summaries and the two final answers hit the API (about 6-8 calls in total).

    uv run python scripts/memory_demo.py          # budget 250 (est. tokens)
    uv run python scripts/memory_demo.py 400  # bigger budget, fewer summaries
"""

import sys
from pathlib import Path

from ai_lab.context import (
    Memory,
    compact,
    count_tokens,
    llm_summarize,
    system_with_summary,
    trim_history,
)
from ai_lab.llm import ChatMessage, call_context, chat, log_usage_to

SYSTEM = "You are a helpful assistant for job seekers. Keep answers short."
BUDGET = int(sys.argv[1]) if len(sys.argv) > 1 else 250
FACT = (
    "Mera naam Ravi hai, main Indore se hoon. Mujhe warehouse picker ki job "
    "chahiye, night shift nahi chalegi kyunki din mein college hai."
)
QUESTION = (
    "Ek baar confirm karo: mera naam kya hai, main kis city se hoon, kaunsi job "
    "chahiye aur kaunsi shift nahi chalegi?"
)
SMALL_TALK = [
    ("Aaj mausam kaisa hai?", "Mujhe live mausam nahi pata, local app dekh lo."),
    ("Resume mein photo lagani chahiye?", "Zaroori nahi, saaf aur ek page ka rakho."),
    ("Interview mein kya pehnu?", "Saaf, simple kapde; formal shirt theek hai."),
    ("Bike ka licence zaroori hai?", "Delivery jobs mein haan, warehouse mein nahi."),
    (
        "PF kya hota hai?",
        "Provident Fund: salary ka hissa jo retirement ke liye jama hota hai.",
    ),
    ("Kitne ghante ki shift hoti hai?", "Aam taur par 8 se 9 ghante."),
    ("Overtime milta hai?", "Kai companies dete hain, offer letter mein check karo."),
    ("ESIC card kya hai?", "Health insurance card hai, hospital ilaaj ke liye."),
    ("Joining ke din kya laana hai?", "ID proof, bank details, photo aur documents."),
    ("Training paid hoti hai?", "Kuch jagah haan, recruiter se pooch lo."),
    (
        "Uniform free milti hai?",
        "Aksar company deti hai, kuch jagah deposit lagta hai.",
    ),
    ("Weekly off kab hota hai?", "Roster pe depend karta hai, har hafte ek din."),
    ("Canteen hoti hai?", "Bade warehouses mein aksar hoti hai."),
    ("Transport milta hai?", "Kuch sites pe bus hoti hai, location pe depend."),
]


def scripted_history() -> list[ChatMessage]:
    """29 turns: greeting, the fact, then small talk; ends on the question."""
    turns = [
        ("Namaste", "Namaste! Kaise madad karun?"),
        (FACT, "Theek hai, note kar liya."),
    ]
    while len(turns) < 29:
        turns.append(SMALL_TALK[(len(turns) - 2) % len(SMALL_TALK)])
    msgs: list[ChatMessage] = []
    for user_text, bot_text in turns:
        msgs += [
            ChatMessage(role="user", content=user_text),
            ChatMessage(role="assistant", content=bot_text),
        ]
    return [*msgs, ChatMessage(role="user", content=QUESTION)]


def answer(sent: list[ChatMessage], system: str, label: str) -> None:
    with call_context(feature="memory_demo", mode=label):
        reply = chat(sent, system=system)
    print(f"\n--- {label}: sent {len(sent)} msgs, ~{count_tokens(sent)} est tokens")
    print(reply.text.strip())


def main() -> None:
    log_usage_to(Path("data/llm_calls.jsonl"))
    history = scripted_history()
    print(
        f"{len(history)} messages, ~{count_tokens(history)} est tokens, budget {BUDGET}"
    )

    # Plain trimming: one cut at the end.
    answer(trim_history(history, BUDGET), SYSTEM, "trim only")

    # Summarising: replay the chat turn by turn, as the chatbot would have seen it,
    # so the summary rolls forward instead of being written once from everything.
    memory = Memory()
    sent: list[ChatMessage] = []
    for end in range(1, len(history) + 1, 2):  # after each user message
        sent, memory = compact(history[:end], memory, BUDGET, llm_summarize)
    print(f"\nSummary (covers {memory.covered} messages):\n{memory.summary}")
    answer(sent, system_with_summary(SYSTEM, memory), "rolling summary")


if __name__ == "__main__":
    main()
