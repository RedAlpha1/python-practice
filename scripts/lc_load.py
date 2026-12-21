"""Load the 30 FAQs into the LangChain tables (lc_rag.TABLES), through LangChain.

    uv run --extra langchain python scripts/lc_load.py            # both tables
    uv run --extra langchain python scripts/lc_load.py matched    # one

Each table is dropped and rebuilt: one embed call per table. Production's
faq_chunks is not touched.
"""

import sys

from ai_lab.faq import load_faqs
from ai_lab.lc_rag import EMBEDDINGS, TABLES, load_store, pg_engine


def main() -> None:
    names = sys.argv[1:] or list(TABLES)
    engine = pg_engine()
    faqs = load_faqs()
    for name in names:
        store = load_store(engine, TABLES[name], EMBEDDINGS[name](), faqs)
        hits = store.similarity_search("salary kab milegi", k=1)
        print(f"{TABLES[name]}: {len(faqs)} FAQs, check query -> {hits[0].metadata}")


if __name__ == "__main__":
    main()
