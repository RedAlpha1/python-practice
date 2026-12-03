import pytest

from ai_lab.intents import PROMPTS, LabeledCase
from scripts import evals_intents as E

CASE = LabeledCase(id="1", text="hi", intent="other", city=None, split="dev")


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("v2", ("v2", None)),
        ("v2@0", ("v2", 0)),
        ("v2@512", ("v2", 512)),
        ("v3@auto", ("v3", -1)),
    ],
)
def test_parse_spec(spec, expected):
    assert E.parse_spec(spec) == expected


@pytest.mark.parametrize("spec", ["v9", "v2@", "v2@-5", "v2@lots"])
def test_parse_spec_rejects_bad_input(spec):
    with pytest.raises(ValueError):
        E.parse_spec(spec)


def variant(spec: str) -> E.Variant:
    return E.make_variant(spec, PROMPTS)


def test_thinking_budget_is_added_on_top_of_max_tokens():
    assert variant("v2").max_tokens == E.MAX_TOKENS
    assert variant("v2@0").max_tokens == E.MAX_TOKENS
    assert variant("v2@512").max_tokens == E.MAX_TOKENS + 512
    assert variant("v2@auto").max_tokens == E.MAX_TOKENS + E.AUTO_THINKING_HEADROOM


def test_every_thinking_setting_gets_its_own_cache_key():
    keys = {E.cache_key(CASE, variant(s)) for s in ("v2", "v2@0", "v2@512", "v2@auto")}
    assert len(keys) == 4


def test_cache_key_without_thinking_matches_the_old_format():
    """Keys written before thinking existed must still hit, or every cached answer
    would be paid for again. This is the payload the old cache_key hashed."""
    import hashlib
    import json

    old_payload = {
        "prompt": PROMPTS["v2"].format(text=CASE.text),
        "schema": E.IntentResult.model_json_schema(),
        "model": E.MODEL,
        "max_tokens": E.MAX_TOKENS,
    }
    blob = json.dumps(old_payload, sort_keys=True, ensure_ascii=False)
    old_key = hashlib.sha256(blob.encode("utf-8")).hexdigest()

    assert E.cache_key(CASE, variant("v2")) == old_key


def test_percentile_nearest_rank():
    values = list(range(1, 21))  # 1..20
    assert E._percentile(values, 50) == 10
    assert E._percentile(values, 95) == 19
    assert E._percentile([7], 95) == 7


def test_context_changes_the_v2_ctx_cache_key_but_not_v2():
    """Same text, different bot question: v2-ctx sees a different prompt, so it needs
    a different key. v2 never sees the question, so its answer can be shared."""
    a = CASE.model_copy(
        update={"text": "Jaipur", "last_bot_message": "Kis city mein job?"}
    )
    b = CASE.model_copy(
        update={"text": "Jaipur", "last_bot_message": "Interview kahan?"}
    )
    none = CASE.model_copy(update={"text": "Jaipur"})

    ctx = variant("v2-ctx")
    assert len({E.cache_key(c, ctx) for c in (a, b, none)}) == 3
    assert len({E.cache_key(c, variant("v2")) for c in (a, b, none)}) == 1


def test_real_case_file_loads_with_context_cases():
    cases = E.load_cases(E.CASES_PATH)
    with_ctx = [c for c in cases if c.last_bot_message is not None]
    assert len(with_ctx) >= 6
    jaipur = {c.intent for c in with_ctx if c.text == "Jaipur"}
    assert jaipur == {"apply", "application_status", "salary_query"}
