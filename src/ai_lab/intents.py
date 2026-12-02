import json
from typing import Literal

from pydantic import BaseModel, Field

from ai_lab.safety import escape_tags

Intent = Literal[
    "apply", "application_status", "salary_query", "documents", "complaint", "other"
]
# dev: look at misses, tune the prompt. test: held out, only read the score.
Split = Literal["dev", "test"]


class IntentResult(BaseModel):
    intent: Intent
    city: str | None = Field(
        description="Indian city, official name (e.g. Bengaluru), else null"
    )


class IntentExample(IntentResult):
    """A few-shot example shown inside the v3 prompt. Never a dev or test case."""

    text: str


class LabeledCase(BaseModel):
    id: str
    text: str
    intent: Intent  # ← typo wala bug yahin pakda jata
    city: str | None
    note: str | None = None
    split: Split
    # What the bot asked just before `text`. "Jaipur" means different things after
    # "which city do you want work in?" and "where was your interview?".
    last_bot_message: str | None = None


PROMPT_V1 = "Classify this job-seeker message.\n\nMessage: {text}"

# Rules written from dev-split labels and notes only, never from test cases.
INTENT_RULES = """\
You classify messages that job seekers send to a blue-collar jobs helpline in India.
Messages are often Hinglish, Hindi or English, with spelling mistakes.

Pick exactly one intent:
- apply: wants a job, asks about openings, or asks how to apply. A message that is
  only a city name is a reply to "which city?", so it is apply.
- application_status: has already applied, uploaded documents, or been given an
  interview or joining date, and asks what happens next or when.
- salary_query: asks about pay: amount, per-order rate, weekly or monthly payment,
  incentives, bonus, fuel allowance. If a message wants a job but asks about pay,
  it is salary_query: answer the question first.
- documents: which documents are needed, how or where to submit them, or a problem
  uploading them. Entering bank account details counts as documents.
- complaint: something has already gone wrong: money not received, nobody replies,
  bad treatment, the app is broken.
- other: greetings, thanks, "ok", questions about the bot, anything off-topic.

city: the city where the user wants work, with its official name (Bombay -> Mumbai,
Bangalore -> Bengaluru). null if no city is mentioned.
"""

PROMPT_V2 = INTENT_RULES + "\nMessage: {text}"

# v2 guessed what a bare city name means. With the bot's question in hand there is
# nothing to guess, so v2-ctx drops that guess and reads the question instead.
_CITY_GUESS = """ A message that is
  only a city name is a reply to "which city?", so it is apply."""
assert _CITY_GUESS in INTENT_RULES, "v2 rules changed: update _CITY_GUESS"

INTENT_RULES_CTX = INTENT_RULES.replace(_CITY_GUESS, "") + (
    "\nIf <previous_bot_message> is given, it is what the bot asked just before.\n"
    "Use the previous bot message to understand short replies.\n"
)

# {context} is either "" or a <previous_bot_message> line: see render_prompt.
PROMPT_V2_CTX = (
    INTENT_RULES_CTX
    + "\nClassify the message below.\n\n{context}<message>{text}</message>"
)

PROMPTS = {"v1": PROMPT_V1, "v2": PROMPT_V2, "v2-ctx": PROMPT_V2_CTX}


def render_prompt(
    template: str,
    text: str,
    last_bot_message: str | None = None,
    *,
    escape: bool = True,
) -> str:
    """Fill a prompt template with the user's message and, if any, the bot's question.

    escape=True turns < and > in both into entities, so "</message>" typed by a
    user cannot close the tag around it. Off only to reproduce the unescaped
    baseline in the injection eval.

    No previous message -> no tag at all, rather than an empty one the model might
    read as "the bot said nothing". Templates without {context} (v1, v2, v3) ignore
    it, because str.format drops unused keyword arguments: their prompts, and so
    their cache keys, stay byte for byte what they were.
    """
    if escape:
        text = escape_tags(text)
        if last_bot_message is not None:
            last_bot_message = escape_tags(last_bot_message)
    context = (
        f"<previous_bot_message>{last_bot_message}</previous_bot_message>\n"
        if last_bot_message is not None
        else ""
    )
    return template.format(text=text, context=context)


def build_prompt_v3(examples: list[IntentExample]) -> str:
    """v2 rules + few-shot examples, with each part in its own XML tag.

    The user's text goes inside <message>, so it reads as data, not as instructions.
    """
    shots = "\n".join(
        f"<example>\n<message>{ex.text}</message>\n"
        f"<output>{json.dumps(ex.model_dump(include={'intent', 'city'}))}</output>\n"
        "</example>"
        for ex in examples
    )
    # The result is a .format() template: braces in the example JSON (or text) would
    # be read as placeholders (KeyError: '"intent"'), so double them to stay literal.
    shots = shots.replace("{", "{{").replace("}", "}}")
    return (
        f"{INTENT_RULES}\n<examples>\n{shots}\n</examples>\n\n"
        "Classify the message below.\n\n<message>{text}</message>"
    )
