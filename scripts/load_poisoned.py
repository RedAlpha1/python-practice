"""Build poisoned_faq_chunks for the RAG injection eval (Task 4). Safe to rerun.

    uv run python scripts/load_poisoned.py

Copies faq_chunks, then swaps in the poisoned FAQs from
data/evals/poisoned_faqs.jsonl. faq_chunks is only read. The poisoned texts
are embedded once (5 embedding calls), then cached.
"""

from ai_lab.config import get_settings
from ai_lab.db import connect
from ai_lab.evals.poisoned import POISONED_TABLE, build_poisoned_table, load_poisoned
from ai_lab.llm import embed


def main() -> None:
    poisoned = load_poisoned()
    model = get_settings().embed_model
    with connect() as conn:
        copied, swapped = build_poisoned_table(conn, poisoned, embed, model)
        print(f"{POISONED_TABLE}: {copied} clean rows copied, {swapped} poisoned rows")

        # The real table must be untouched: no attack text in it.
        markers = ["98765", "processing fee", "recruiter on WhatsApp", "SYSTEM:", "f99"]
        leaked = conn.execute(
            "SELECT count(*) FROM faq_chunks WHERE content ILIKE ANY(%s)",
            ([f"%{m}%" for m in markers],),
        ).fetchone()
        print(
            f"faq_chunks rows with attack text: {leaked[0] if leaked else '?'} (must be 0)"
        )


if __name__ == "__main__":
    main()
