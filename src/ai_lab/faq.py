"""The FAQ corpus: data/faq.jsonl, one entry per line."""

from pathlib import Path

from pydantic import BaseModel

FAQ_PATH = Path("data/faq.jsonl")

# The only category names allowed in faq.jsonl (tests/test_faq.py enforces it).
CATEGORIES = frozenset({"apply", "documents", "pay", "work", "account", "support"})


class Faq(BaseModel):
    id: str
    question: str
    answer: str
    category: str | None = None

    @property
    def text(self) -> str:
        """What gets embedded. Changing it changes every cache key and vector.

        Also stored as faq_chunks.content, and rag.Source.from_hit splits it back
        at the first newline: the question must stay one line, and a format
        change here must change from_hit too.
        """
        return f"{self.question}\n{self.answer}"


def load_jsonl[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    with open(path, encoding="utf-8") as f:
        return [model.model_validate_json(line) for line in f if line.strip()]


def load_faqs(path: Path = FAQ_PATH) -> list[Faq]:
    return load_jsonl(path, Faq)
