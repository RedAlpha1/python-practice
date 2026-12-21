"""Phase 7, LangChain step 1: does GoogleGenerativeAIEmbeddings give embed()'s vectors?

Embeds 3 FAQ texts and 3 hard-set dev queries with our embed() and with
LangChain in three settings, prints the cosine to embed() for each, and the
JSON body LangChain puts on the wire (captured with an httpx request hook).

    uv run --extra langchain python scripts/lc_embed_check.py

Costs 6 LangChain embed calls (3 settings x documents/queries). embed() is cached.
"""

import json

import httpx
import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from ai_lab.config import get_settings
from ai_lab.faq import load_faqs
from ai_lab.llm import embed

FAQ_IDS = ["f01", "f02", "f10"]
QUERY_IDS = ["x01", "x12", "x19"]  # two_topic, messy, near_dup (Devanagari)
DOC_PREFIX = "title: none | text: "
QUERY_PREFIX = "task: search result | query: "

bodies: list[dict] = []


def capture(request: httpx.Request) -> None:
    if request.url.path.endswith(":batchEmbedContents") or "embed" in request.url.path:
        bodies.append(
            {"url": str(request.url.path), "body": json.loads(request.content)}
        )


def cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a), np.asarray(b)
    return float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))


def lc(task_type: str | None = None) -> GoogleGenerativeAIEmbeddings:
    s = get_settings()
    return GoogleGenerativeAIEmbeddings(
        model=s.embed_model,
        api_key=s.gemini_api_key,
        task_type=task_type,
        client_args={"event_hooks": {"request": [capture]}},
    )


def main() -> None:
    faqs = {f.id: f for f in load_faqs()}
    with open("data/evals/retrieval_hard.jsonl", encoding="utf-8") as f:
        hard = {d["id"]: d["query"] for d in map(json.loads, f)}
    docs = [faqs[i].text for i in FAQ_IDS]
    queries = [hard[i] for i in QUERY_IDS]

    ref_d = embed(docs, kind="document")
    ref_q = embed(queries, kind="query")

    variants = {
        "A: LangChain defaults": (lc(), docs, queries),
        "B: + our prefixes": (
            lc(),
            [DOC_PREFIX + t for t in docs],
            [QUERY_PREFIX + t for t in queries],
        ),
        "C: + prefixes, TASK_TYPE_UNSPECIFIED": (
            lc("TASK_TYPE_UNSPECIFIED"),
            [DOC_PREFIX + t for t in docs],
            [QUERY_PREFIX + t for t in queries],
        ),
    }

    print(f"model={get_settings().embed_model} dims={len(ref_d[0])}\n")
    for name, (emb, d_in, q_in) in variants.items():
        start = len(bodies)
        d_out = emb.embed_documents(d_in)
        q_out = [emb.embed_query(q) for q in q_in]
        print(name)
        for i, v, r in zip(FAQ_IDS, d_out, ref_d, strict=True):
            print(f"  doc   {i}: cos={cosine(v, r):.6f}")
        for i, v, r in zip(QUERY_IDS, q_out, ref_q, strict=True):
            print(f"  query {i}: cos={cosine(v, r):.6f}")
        # First doc request and first query request of this variant, trimmed.
        for b in (bodies[start], bodies[start + 1]):
            body = json.loads(json.dumps(b["body"]))
            for r in body.get("requests", [body]):
                for p in r.get("content", {}).get("parts", []):
                    p["text"] = p["text"][:60] + ("..." if len(p["text"]) > 60 else "")
            print(f"  wire {b['url']}: {json.dumps(body, ensure_ascii=False)[:400]}")
        print()


if __name__ == "__main__":
    main()
