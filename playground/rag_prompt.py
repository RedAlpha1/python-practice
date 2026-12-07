"""Print the RAG prompt for one question, with real sources from Postgres.

    uv run python playground/rag_prompt.py "salary kab aayegi?"

One embedding call for an uncached question (cached after); no generation call.
"""

import sys

from ai_lab.db import connect
from ai_lab.llm import embed
from ai_lab.pg_search import search_pg
from ai_lab.rag import Source, build_rag_prompt

question = sys.argv[1] if len(sys.argv) > 1 else "salary kab aayegi?"
[vec] = embed([question], kind="query")
with connect() as conn:
    sources = [Source.from_hit(h) for h in search_pg(conn, vec, k=3)]

for s in sources:
    print(f"# retrieved {s.faq_id}  score {s.score:.3f}  (not in the prompt)")
print()
p = build_rag_prompt(question, sources)
print("===== system =====")
print(p.system)
print("\n===== prompt =====")
print(p.prompt)
