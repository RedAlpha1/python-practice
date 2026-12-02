from ai_lab.context import (
    Memory,
    build_summary_prompt,
    compact,
    count_tokens,
    system_with_summary,
    trim_history,
)
from ai_lab.llm import ChatMessage, LLMError


def user(text: str) -> ChatMessage:
    return ChatMessage(role="user", content=text)


def bot(text: str) -> ChatMessage:
    return ChatMessage(role="assistant", content=text)


def chat(n_turns: int, chars: int = 40) -> list[ChatMessage]:
    """n user/assistant pairs, each message `chars` long (= chars/4 tokens)."""
    msgs = []
    for i in range(n_turns):
        msgs += [user(f"{i}".ljust(chars, "u")), bot(f"{i}".ljust(chars, "b"))]
    return msgs


def test_count_tokens_is_chars_over_four_rounded_up_per_message():
    assert count_tokens([]) == 0
    assert count_tokens([user("abcd")]) == 1
    assert count_tokens([user("abcde")]) == 2
    assert count_tokens([user("abcd"), bot("a")]) == 2


def test_under_budget_comes_back_unchanged():
    msgs = chat(3)  # 6 messages x 10 tokens
    assert trim_history(msgs, max_tokens=60) == msgs
    assert trim_history(msgs, max_tokens=1000) == msgs


def test_over_budget_keeps_the_newest_messages():
    msgs = [*chat(5), user("q".ljust(40, "q"))]  # 11 messages x 10 tokens
    kept = trim_history(msgs, max_tokens=50)
    assert kept == msgs[-5:]
    assert count_tokens(kept) <= 50


def test_huge_latest_message_is_still_kept_alone():
    big = user("x" * 4000)  # 1000 tokens
    assert trim_history([*chat(3), big], max_tokens=100) == [big]


def test_messages_are_never_split():
    msgs = [*chat(2), user("q".ljust(40, "q"))]
    for budget in range(10, 60):
        kept = trim_history(msgs, budget)
        assert all(m in msgs for m in kept)  # whole objects, never truncated text


def test_result_always_starts_with_a_user_message():
    msgs = [*chat(3), user("q".ljust(40, "q"))]
    # budget 20 fits [assistant, user]: the orphan reply must go.
    kept = trim_history(msgs, max_tokens=20)
    assert kept == msgs[-1:]
    assert kept[0].role == "user"


def test_tail_is_contiguous_even_if_an_older_small_message_would_fit():
    msgs = [user("hi"), bot("y" * 400), user("q".ljust(40, "q"))]
    # "hi" (1 token) fits the leftover budget, but skipping the 100-token reply to
    # take it would leave a hole in the conversation.
    assert trim_history(msgs, max_tokens=20) == msgs[-1:]


def test_empty_history():
    assert trim_history([], max_tokens=100) == []


# --- summarisation -----------------------------------------------------------


class FakeSummarizer:
    """Keeps every user line, so a test can check what reached the summary."""

    def __init__(self, fail: bool = False):
        self.calls: list[tuple[str | None, list[ChatMessage]]] = []
        self.outputs: list[str] = []
        self.fail = fail

    def __call__(self, previous, dropped):
        self.calls.append((previous, dropped))
        if self.fail:
            raise LLMError("quota", status=429)
        lines = [m.content for m in dropped if m.role == "user"]
        self.outputs.append(" | ".join([previous, *lines] if previous else lines))
        return self.outputs[-1]


def test_compact_under_budget_sends_everything_and_does_not_summarize():
    msgs = chat(3)
    fake = FakeSummarizer()
    sent, memory = compact(msgs, Memory(), max_tokens=100, summarize=fake)
    assert sent == msgs and memory == Memory() and fake.calls == []


def test_compact_over_budget_folds_oldest_into_summary_and_keeps_half():
    msgs = [*chat(5), user("q".ljust(40, "q"))]  # 11 x 10 tokens
    fake = FakeSummarizer()
    sent, memory = compact(msgs, Memory(), max_tokens=100, summarize=fake)

    assert count_tokens(sent) <= 50
    assert sent == msgs[-5:]
    ((previous, dropped),) = fake.calls
    assert previous is None and dropped == msgs[:-5]
    assert memory.covered == 6
    assert sent[0].role == "user"


def test_compact_reuses_memory_until_the_budget_is_hit_again():
    msgs = [*chat(5), user("q".ljust(40, "q"))]
    fake = FakeSummarizer()
    _, memory = compact(msgs, Memory(), max_tokens=100, summarize=fake)
    # window 50 + summary ~31 + 10 new = 91: still fits, so no new summary.
    grown = [*msgs, bot("b" * 20), user("u" * 20)]
    sent, again = compact(grown, memory, max_tokens=100, summarize=fake)
    assert again == memory and len(fake.calls) == 1
    assert sent == grown[memory.covered :]


def test_summary_rolls_forward_with_the_previous_one():
    fake = FakeSummarizer()
    msgs, memory = [], Memory()
    for i in range(12):
        msgs = [*msgs, user(f"fact{i}".ljust(40, "u"))]
        _, memory = compact(msgs, memory, max_tokens=100, summarize=fake)
        msgs = [*msgs, bot("b" * 40)]
    assert len(fake.calls) >= 2
    # Each call gets the summary the previous call produced, not a fresh start.
    for (previous, _), before in zip(fake.calls[1:], fake.outputs, strict=False):
        assert previous == before
    assert fake.outputs[-1].startswith("fact0")


def test_fact_from_turn_2_survives_to_turn_30_only_with_summary():
    """The point of summarising: plain trimming forgets early facts."""
    fake = FakeSummarizer()
    msgs, memory = [], Memory()
    for turn in range(1, 31):
        text = "Mera naam Ravi hai, Indore se hoon" if turn == 2 else f"turn {turn}"
        msgs = [*msgs, user(text.ljust(40, "."))]
        sent, memory = compact(msgs, memory, max_tokens=200, summarize=fake)
        msgs = [*msgs, bot("ok".ljust(40, "."))]

    trimmed = trim_history(msgs[:-1], 200)
    assert not any("Indore" in m.content for m in trimmed)
    assert not any("Indore" in m.content for m in sent)
    assert "Indore" in system_with_summary("SYS", memory)


def test_summarizer_failure_falls_back_to_trimming_and_keeps_memory():
    msgs = [*chat(5), user("q".ljust(40, "q"))]
    sent, memory = compact(msgs, Memory(), 100, FakeSummarizer(fail=True))
    assert memory == Memory()
    assert sent == trim_history(msgs, 100)


def test_huge_latest_message_alone_is_sent_without_a_summary_call():
    big = [user("x" * 4000)]
    fake = FakeSummarizer()
    sent, memory = compact(big, Memory(), 100, fake)
    assert sent == big and memory == Memory() and fake.calls == []


def test_system_prompt_unchanged_without_summary():
    assert system_with_summary("SYS", Memory()) == "SYS"
    assert "<conversation_summary>\nRavi, Indore\n</conversation_summary>" in (
        system_with_summary("SYS", Memory(summary="Ravi, Indore", covered=4))
    )


def test_summary_prompt_tags_and_previous_only_when_present():
    first = build_summary_prompt(None, [user("Ravi {x}"), bot("hi")])
    assert "<previous_summary>" not in first
    assert "<new_messages>\nuser: Ravi {x}\nassistant: hi\n</new_messages>" in first
    later = build_summary_prompt("Ravi from Indore", [user("aur?")])
    assert "<previous_summary>\nRavi from Indore\n</previous_summary>" in later
