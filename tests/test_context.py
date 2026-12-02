from ai_lab.context import count_tokens, trim_history
from ai_lab.llm import ChatMessage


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
