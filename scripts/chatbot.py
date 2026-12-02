import argparse
from datetime import datetime
from pathlib import Path

from ai_lab.config import get_settings
from ai_lab.context import (
    Memory,
    compact,
    count_tokens,
    estimate_tokens,
    llm_summarize,
    system_with_summary,
)
from ai_lab.llm import (
    ChatMessage,
    LLMError,
    LLMResponse,
    StreamDone,
    TextDelta,
    log_usage_to,
    stream,
    to_message,
)
from ai_lab.models import Conversation, append_conversation
from ai_lab.prompts import CHATBOT_SYSTEM as SYSTEM

SESSIONS_PATH = Path("data/chat_sessions.jsonl")
USAGE_PATH = Path("data/llm_calls.jsonl")
HELP = "Commands: /reset clears the history, /exit saves the chat and quits."


def save_session(history: list[ChatMessage], started_at: datetime) -> None:
    if not history:
        return
    session = Conversation(
        id=f"s{started_at:%Y%m%d-%H%M%S}",
        model=get_settings().default_model,
        started_at=started_at.isoformat(timespec="seconds"),
        messages=[to_message(m) for m in history],
    )
    append_conversation(session, SESSIONS_PATH)
    print(f"Saved {len(history)} messages to {SESSIONS_PATH} as {session.id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the default model.")
    parser.add_argument(
        "--thinking",
        type=int,
        default=None,
        help="thinking budget in tokens; omit for the model default. Some models "
        "(e.g. gemini-3.5-flash-lite) reject 0 with a 400.",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=600,
        help="estimated tokens of history + summary sent per call (half is kept for "
        "the summary). Small default so summarising shows up within a few turns.",
    )
    args = parser.parse_args()
    thinking_budget: int | None = args.thinking
    history_budget: int = args.budget

    history: list[ChatMessage] = []
    memory = Memory()
    turn = 0
    started_at = datetime.now()

    log_usage_to(USAGE_PATH)
    print(f"Chatbot ready. {HELP}")
    try:
        while True:
            try:
                user_text = input("you> ").strip()
            except EOFError:
                break
            if user_text == "/exit":
                break
            if user_text == "/reset":
                save_session(history, started_at)
                history, memory, turn, started_at = [], Memory(), 0, datetime.now()
                print("History cleared.")
                continue
            if not user_text:
                continue

            # Only commit the turn to history once the call succeeds. `pending` is the
            # full log; `sent` is the recent tail that actually goes to the model, and
            # older messages reach it only through memory.summary.
            pending = [*history, ChatMessage(role="user", content=user_text)]
            before = memory.covered
            # The summary only covers messages already in history, never this turn's,
            # so it stays valid even if this turn fails below.
            sent, memory = compact(pending, memory, history_budget, llm_summarize)
            if memory.covered > before:
                print(
                    f"     [summarised {memory.covered - before} older messages; "
                    f"summary ~{estimate_tokens(memory.summary or '')} tokens]"
                )
            print("bot> ", end="", flush=True)
            result: LLMResponse | None = None
            try:
                for event in stream(
                    sent,
                    system=system_with_summary(SYSTEM, memory),
                    thinking_budget=thinking_budget,
                ):
                    match event:
                        case TextDelta(text=text):
                            print(text, end="", flush=True)
                        case StreamDone(response=response):
                            result = response
            except LLMError as e:
                wait = f", retry in {e.retry_after:.0f}s" if e.retry_after else ""
                print(f"\n[stream interrupted; turn not saved] [{e.status}{wait}: {e}]")
                continue
            print()

            if result is None or result.finish_reason != "stop" or not result.text:
                print(
                    f"[warning: turn not saved; "
                    f"finish_reason={result.finish_reason if result else None}]"
                )
                continue

            history = [*pending, ChatMessage(role="assistant", content=result.text)]
            turn += 1

            print(
                f"     [turn {turn} | sent {len(sent)}/{len(pending)} msgs, "
                f"~{count_tokens(sent)}/{count_tokens(pending)} est tokens, "
                f"{memory.covered} summarised "
                f"(budget {history_budget}) | "
                f"in={result.input_tokens} out={result.output_tokens} "
                f"think={result.thinking_tokens} | {result.finish_reason}]"
            )
    except KeyboardInterrupt:
        print("\n[interrupted]")
    finally:
        save_session(history, started_at)


if __name__ == "__main__":
    main()
