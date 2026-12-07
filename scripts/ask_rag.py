"""Ask the FAQ bot one question and print the checked answer.

    uv run python scripts/ask_rag.py "salary kab aayegi?"
    uv run python scripts/ask_rag.py "fraud call aaya" --category support

One generation call per question (plus one embedding call if the question is
new). Retrieved ids and scores are logged to stderr and to the usage log.
"""

import argparse
import logging
from pathlib import Path

from ai_lab.faq import CATEGORIES
from ai_lab.llm import log_usage_to
from ai_lab.rag import RagUnavailable, answer

USAGE_PATH = Path("data/llm_calls.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=3)
    parser.add_argument("--category", choices=sorted(CATEGORIES))
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    logging.getLogger("ai_lab.rag").setLevel(logging.INFO)
    log_usage_to(USAGE_PATH)

    try:
        result = answer(args.question, k=args.k, category=args.category)
    except RagUnavailable as e:
        # An API would answer 503 here: the service is down, not the content.
        raise SystemExit(f"unavailable ({e.stage}): {e.__cause__}") from e
    print(f"outcome: {result.outcome}")
    print(result.answer.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
