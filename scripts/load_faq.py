"""Embed data/faq.jsonl and upsert it into faq_chunks. Safe to run any number of times.

    docker compose up -d
    uv run python scripts/migrate.py      # once, or after adding a sql/ file
    uv run python scripts/load_faq.py

Vectors come from embed(), which caches on disk: a rerun makes no API calls.
"""

from ai_lab.config import get_settings
from ai_lab.db import connect
from ai_lab.faq import load_faqs
from ai_lab.faq_store import load


def main() -> None:
    faqs = load_faqs()
    with connect() as conn:
        result = load(conn, faqs)
        total = conn.execute(
            "SELECT count(*) FROM faq_chunks WHERE model = %s",
            (get_settings().embed_model,),
        ).fetchone()
    print(
        f"{len(faqs)} FAQs: {result.inserted} inserted, {result.updated} updated, "
        f"{result.unchanged} unchanged. Rows for this model: {total[0] if total else '?'}"
    )


if __name__ == "__main__":
    main()
