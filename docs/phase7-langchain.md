# Phase 7: the FAQ RAG in LangChain

**2026-12-21.** The RAG rebuilt twice in LangChain (`src/ai_lab/lc_rag.py`),
scored with our own harness against production `rag.answer()`. One run each,
dev split only, no judge, nothing tuned afterwards. Production code is unchanged.

- **V1, idiomatic:** a `PGVectorStore` table loaded through LangChain, its
  retriever (k=3), our RULES/RULES_AGAIN in a `ChatPromptTemplate`,
  `.with_structured_output(RagAnswer)`. No rewrite, threshold or guards.
- **V2, faithful:** our rewrite prompt, search original + rewrites, RRF, top 3,
  threshold on the original's cosine, citation check, output guard, support
  line, outages as `RagUnavailable`.
- **Extra 1:** V1's retriever with embed()'s prefixes (retrieval only).
- **Extra 2:** a default LangChain retriever over production's `faq_chunks`,
  whose rows hold prefixed vectors; queries go out unprefixed (retrieval only).

All versions use production's answer model, `gemini-3.5-flash-lite` (from
`.env`), and the same answer prompt (a test checks the template renders exactly
what `build_rag_prompt()` does).

## Results

| | hard r@1 | hard r@3 | near_dup r@3 | messy r@3 | both@3 | retrieval_hit | decision | answer | citation | language |
|---|---|---|---|---|---|---|---|---|---|---|
| production | 0.82 | **1.00** | 1.00 | 1.00 | 1.00 | 23/23 | 40/40 | 22/22 | 22/22 | 35/35 |
| V1 (defaults) | 0.76 | 0.85 | 0.56 | 0.90 | 1.00 | **20/23** | 40/40 | 19/19 | 19/19 | 40/40 |
| Extra 1: V1 + prefixes | 0.82 | 0.88 | 0.67 | 0.90 | 1.00 | | | | | |
| Extra 2: LangChain on faq_chunks | 0.82 | 0.88 | 0.67 | 0.90 | 1.00 | | | | | |
| V2 (faithful) | 0.88 | 0.97 | 0.89 | 1.00 | 1.00 | 23/23 | 40/40 | 22/22 | 22/22 | 35/35 |

Hard set: dev split, 33 queries (rare_term 8, two_topic 6 were 1.00 for all).
Answers: main RAG set, 40 case runs.

**Latency, ms, p50 / p95** (from our stage timers and LangChain callbacks):

| | rewrite | embed + search | llm | total |
|---|---|---|---|---|
| production | 1530 / 3725 | 494 + 45 / 645 + 59 | 1548 / 4154 | 3035 / 6957 |
| V1 | | 555 / 903 | 1219 / 3782 | 1844 / 4289 |
| V2 | 1067 / 8055 | 1076 / 1580 | 1341 / 8004 | 3865 / 12466 |

Production's numbers come from its existing run (same prompt and retrieval
config), with the 10 rewrite and 11 embed cache hits left out. LangChain
reports embed and search as one retriever run. V2 embeds each query
separately (1 + rewrites calls) where production embeds them in one call:
hence 1076 vs 539 ms. V2's p95s include one 66 s rewrite (h02); LangChain
calls skip our usage log, so we can't tell if that was a 60 s timeout plus a
retry.

**Reading it.**
- V1 loses retrieval, not decisions. q01 ("paise kab aayenge account mein")
  retrieved f24 (bank details) in all 3 runs, and V1 confidently answered the
  wrong fact. `decision_correct` counts that as correct; only `retrieval_hit`
  sees it.
- Prefixes alone recover a little (r@3 0.85 → 0.88), still one query short
  of production's embeddings-only retrieval (0.91, docs/phase7-retrieval.md);
  not checked whether that query is the drifted document vectors (below).
  The rewrite is what fixes near_dup.
- Extra 2 is the realistic mistake: nothing errors, the store reads the
  halfvec table fine, and recall@3 is 0.88 against 0.91 for the same rows
  searched with prefixed queries. Top cosines fall much more (0.60 → 0.46 on
  "slry kb aygi"): against the 0.62 threshold that means more refusals.
- V2 matches production on every answer metric. Its one retrieval miss
  (x16) equals searching with the original alone. The rewrite returned
  nothing usable or failed, and `with_fallbacks` swallowed it without a
  trace. Rerun, the same rewrite gets f05 back at rank 3.

## Lines of code

Code lines only (no blank lines, comments, docstrings or imports):

| | lines |
|---|---|
| rag.py: retrieval + answer (checks, `answer()` section) | 206 |
| lc_rag.py shared: embeddings fix, store loading, prompt, callbacks timer | 94 |
| V1 on top of shared | 36 (total 130) |
| V2 on top of shared | 165 (total 259), and it still imports production's `_check`, output guard, rewrite prompt and `clean()` |

## What LangChain saved

- **Store plumbing.** Table creation, inserts with stable ids, cosine search:
  about 30 lines instead of migrations plus `search_pg`.
- **Prompt and structured output.** `ChatPromptTemplate | llm.with_structured_output()`
  is three lines. Under the hood it is the same as ours: JSON mode with
  `response_json_schema` from `model_json_schema()`, not a tool call.
- **Error classes.** The chat model maps 4xx to typed errors
  (`GoogleRateLimitError` ...) and keeps the google-genai error as `__cause__`,
  so status and `retry_after` can be recovered (`to_llm_error`). Outages
  *can* still become `RagUnavailable` / 503, but only with code we write.
- **Stage timing for free** through callbacks, and RRF maths
  (`EnsembleRetriever.weighted_reciprocal_rank`) identical to ours (tested).

## What LangChain hid

- **Embedding settings.** `GoogleGenerativeAIEmbeddings` sends
  `taskType: RETRIEVAL_DOCUMENT/QUERY` on every request (an empty `task_type`
  falls back to it) and no prefix. gemini-embedding-2 ignores `taskType`.
  Cosine to embed(): documents 0.94, queries 0.83-0.88. A custom
  `PrefixedEmbeddings` wrapper was needed; no parameter does it.
- **Storage type rules out the index.** LangChain's table uses full-precision
  `vector(3072)`; HNSW stops at 2,000 dims, so every query scans every row.
  Production stores `halfvec` (HNSW up to 4,000 dims, the Phase 4 decision).
  Invisible at 30 FAQs, a full scan at 100K chunks.
- **No guards.** V1 passed a citation of f99, never retrieved, straight
  through (test). Threshold, citation check, output guard and support line
  are all ours, in a custom step.
- **Retries and timeouts.** Chat default: 6 retries (google-genai's
  `HttpRetryOptions`, not our backoff rules), **no timeout**: one hung request
  can block a worker. The embeddings class has neither, and no way to set a
  timeout. V2 adds `.with_retry()` on the search, but LangChain's embedding
  errors are all one bare `GoogleGenerativeAIError`, so it retries a 400
  like a 503.
- **Error types depend on the method.** Unparseable output raises
  `OutputParserException` in JSON mode but a raw pydantic `ValidationError`
  in tool-calling mode. Catch only one and the other is a 500.
- **Silent request edits.** `temperature` is unset for Gemini 3+ (so V1
  sends the model default, as production does: no confound), and for an
  allowlist (`gemini-3.5-flash-lite`, `gemini-3.6-flash`) temperature, top_k
  and top_p are dropped with a warning. So V2's rewrite temperature 0.0 never
  reaches the API, and production's 0.0 is probably a no-op too
  (LangChain's claim; not measured).
- **Default prompts.** `MultiQueryRetriever`'s, which we did not use:
  > You are an AI language model assistant. Your task is to generate 3
  > different versions of the given user question to retrieve relevant
  > documents from a vector database. By generating multiple perspectives on
  > the user question, your goal is to help the user overcome some of the
  > limitations of distance-based similarity search. Provide these alternative
  > questions separated by newlines. Original question: {question}

  English-only, always 3, parsed by splitting lines, and the retriever
  returns the unique union with the original appended last.
- **Custom Runnables V2 needed:** `ScoredRetriever` (the stock retriever drops
  the score the threshold needs); per-query search + fusion
  (`MultiQueryRetriever` has no per-query ranking; `EnsembleRetriever` sends
  the *same* query to every retriever and zips weights with `strict=False`,
  so a wrong-length weights list silently drops rankings); the gate and
  guards step.
- **Observability.** LangChain calls bypass `llm_calls.jsonl` (no cost or
  latency per call), rewrites aren't cached or stored, and `with_fallbacks`
  hides why it fell back.
- **Packaging.** `PGVector` is deprecated (used `PGVectorStore`);
  langchain-postgres declares `pgvector<0.4` (uv override for our 0.5.1);
  langchain-google-genai ≥ 4.5 would have moved production's google-genai
  2.31 → 3.x (pinned 4.4.3).
- **Drift found on the way.** The cached document vectors (and so
  `faq_chunks`) are about 0.999 cosine from what the API returns today; a
  fresh call through embed()'s own path matches LangChain exactly.
