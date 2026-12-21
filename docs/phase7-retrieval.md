# Phase 7: retrieval decision

**Closed 2026-12-21.** Decided on the hard-set dev split (33 queries: messy,
near_dup, rare_term, two_topic), checked once on the test split (26 queries,
below). k = 3 sources go to the answer model.

| method | recall@1 | recall@3 | mrr | both@3 | near_dup r@1 | added latency p50 |
|---|---|---|---|---|---|---|
| embeddings (Phase 6) | 0.79 | 0.91 | 0.86 | 1.00 | 0.33 | 0.1 ms |
| hybrid: rrf(keywords, embeddings), top 10 | 0.76 | 0.94 | 0.85 | 1.00 | 0.44 | 0.2 ms |
| hybrid in Postgres (FTS `english`) | 0.76 | 0.94 | 0.85 | 1.00 | 0.44 | 1.0 ms |
| rewrite only | 0.91 | 1.00 | 0.95 | 0.67 | 0.89 | 536 ms |
| **orig+rewrite (rrf)** | **0.82** | **1.00** | **0.90** | **1.00** | **0.44** | **536 ms** |
| orig+rewrite + keywords | 0.79 | 0.91 | 0.87 | 1.00 | 0.56 | 537 ms |
| orig+rewrite weighted 0.7/0.3 | 0.82 | 1.00 | 0.91 | 0.83 | 0.67 | 536 ms |
| embeddings -> cross-encoder (bge-reranker-v2-m3) | 0.61 | 0.73 | 0.71 | 0.67 | 0.44 | +377 ms |
| embeddings -> LLM rerank | 0.94 | 1.00 | 0.97 | 1.00 | 0.78 | +1259 ms |

Latency: rewrite = the flash-lite API call (p95 808 ms); rerank = the rerank
step alone (LLM p95 3.1 s). Embedding the rewrites adds one more embed call.

## Decision

**orig+rewrite, no reranker.** `rag.answer()` rewrites the question into 1-3
English queries, searches the original and each rewrite (top 10 each), fuses
with equal-weight RRF and keeps the top 3. The answer prompt gets the original
question. The refusal threshold stays on the original query's best cosine.

## Why

- **recall@3 is the metric that matters at k = 3.** The answer model picks the
  right FAQ from rank 2 or 3 (docs/near-dup-answers.md); a miss is the FAQ
  falling out of the top 3. orig+rewrite gets recall@3 1.00, up from 0.91.
- **Keeping the original guards against drift.** Rewrite-only scores higher on
  recall@1 but merged two-topic questions into one query (x02, x47): both@3
  0.67. With the original in the fusion, both@3 stays 1.00.
- **No reranker.** The LLM reranker has the best recall@1 (0.94) but recall@3
  is already 1.00 without it, and it costs 1.3-3.5 s and a second LLM call per
  message. The cross-encoder can't read romanized Hindi (messy recall@1 0.90 ->
  0.30). Both are in `rerank.py`, marked evaluated, not used.
- **No keywords.** Hinglish shares few words with the English FAQ: hybrid tied
  embeddings, and keywords on top of rewrites made recall@3 worse.
- **Weighting didn't help.** 0.7/0.3 gained recall@1 on near_dup but lost
  both@3, and was fixed before its single run, so it can't be tuned on dev.

## Production check (RAG eval, main set)

`eval_all.py --check` with orig+rewrite in `answer()`, 40 (case, run), all run
fresh, against the Phase 6 system: **gate passed**. retrieval_hit 23/23,
decision_correct 40/40, answer_correct 22/22, citation_correct 22/22,
language_ok 35/35, faithful 35/35 (baseline 34/35), relevant 34/35 (same).

On the way, the gate first refused: `Query` gained `kind`, `split` and `also`
for the hard set, and those empty fields moved the RAG case fingerprint with no
real change. Fix: case labels now drop fields left at their defaults
(`exclude_defaults=True`), so the next optional field won't do that. That moved
the fingerprint once more, so the Phase 6 system was re-baselined under it
(`--rag-retrieval embeddings`, all 40 from the old cache, identical numbers).

## End to end on the hard set (answer(), dev)

`scripts/eval_hard_answers.py`: answer() with Phase 6 retrieval vs
orig+rewrite, 33 dev queries each. No key_facts in the hard set, so
answer_correct is not measured.

| retrieval | retrieval_hit | decision | cited | language_ok | both_in_sources |
|---|---|---|---|---|---|
| Phase 6 | 30/33 | 27/33 | 25/27 | 32/32 | 6/6 |
| orig+rewrite | **33/33** | **28/33** | **27/28** | 32/32 | 6/6 |

Retrieval is fixed: every expected FAQ now reaches the model. The answers
improve less. x39 now answers (refused before), and x01 now cites the bike FAQ
too. Of the 5 wrong decisions left, none is retrieval:
- x16, x19, x32, x35: refused with the expected FAQ in the sources. The model
  reads "not listed" (Lucknow) or "not exactly this" (money not received) as
  "not covered". Generation, not retrieval.
- x12 "slry kb aygi": refused:low_score. f05 is rank 1, but the original
  query's best cosine is 0.604, under the 0.62 threshold. The threshold stays
  on the original by design, so the rewrite can't rescue it.

## Test split (26 queries, run once at the end, nothing changed after)

| method | recall@1 | recall@3 | mrr | both@3 | near_dup r@1 | added p50 |
|---|---|---|---|---|---|---|
| embeddings (Phase 6) | 0.92 | 1.00 | 0.96 | 1.00 | 0.83 | 0.1 ms |
| hybrid in Python / Postgres | 0.65 / 0.73 | 0.96 | 0.80 / 0.85 | 1.00 | 0.17 / 0.50 | <1 ms |
| rewrite only | 0.96 | 1.00 | 0.98 | 0.83 | 0.83 | 862 ms |
| **orig+rewrite (production)** | **0.92** | **1.00** | **0.96** | **1.00** | **0.83** | **862 ms** |
| orig+rewrite weighted | 0.96 | 1.00 | 0.98 | 1.00 | 0.83 | 862 ms |
| cross-encoder | 0.62 | 0.77 | 0.71 | 0.83 | 0.50 | +317 ms |
| LLM rerank | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | +938 ms |

answer() end to end (`eval_hard_answers.py --split test`):

| retrieval | retrieval_hit | decision | cited | language_ok | both_in_sources |
|---|---|---|---|---|---|
| Phase 6 | 26/26 | 19/26 | 19/19 | 25/25 | 6/6 |
| orig+rewrite | 26/26 | 21/26 | 20/21 | 25/25 | 6/6 |

What the test split says:
- **The dev gain did not replicate.** Test queries were easier for plain
  embeddings (recall@3 already 1.00), and orig+rewrite ties them exactly,
  for ~0.9 s and one LLM call per message. The case for the rewrite rests on
  dev alone (recall@3 0.91 -> 1.00, near_dup recall@1 0.33 -> 0.44).
- **End to end +2 is mostly not retrieval.** x03 and x05 answer with rewrite
  and refuse without; x05 had the same three sources both times, so the
  difference is the answer model, not what it was given.
- **What did replicate:** keywords hurt, the cross-encoder fails on Hinglish
  (messy recall@1 0.25), LLM rerank is best (1.00), and every remaining wrong
  decision is generation or threshold, not retrieval: x24, x51, x20, x60
  refuse with the expected FAQ in the sources; x53 is refused:low_score.

## Answer-prompt rules: tried, not kept

Two rules were added together (e5f6cbc) and reverted (d44083e); the prompt
is back to aaf92f3a9f9c.
- **Partial answers** (answer the covered part, code appends the support line):
  broke x45 (now cited f14, "use the Part-time filter", for "Saturday/Sunday
  off?"; f30 before) and x01 (answered only the documents half). It also
  marked full answers partial (x39, x55, q07). Didn't move x16 or x35.
- **Complete lists** (a full list without the asked item answers it): x19 and
  x32 answered correctly ("Lucknow isn't on our list; we hire in Pune, ...").
  Never tested alone, so its effect isn't isolated from the partial rule.

The main-set gate passed with both rules; the hard set showed the damage.

## Backlog

- Complete-list rule, alone, gated (fixes x19, x32 if it holds up).
- x12 "slry kb aygi": refused:low_score at 0.604 < 0.62 with f05 at rank 1.
  The threshold sits on the original query only.
- x16 "account mein paise nahi aaye": refused with f05 in the sources.
- x35 "30 din ho gaye ab bhi mera data dikh raha": refused with f17 in the
  sources.
- Test split, same two kinds: x24, x51, x20, x60 refused with the expected FAQ
  in the sources; x53 refused:low_score.
- Is the rewrite worth ~0.9 s per message? It tied embeddings on the test
  split. Measure on real traffic before Phase 8 depends on it.

## Caveats

- 33 dev queries: one query moves a rate by 0.03.
- The rewrite and rerank prompts were written after seeing the dev queries.
  The test split, run once at the end of the phase, is the real check.
- The rewriter adds ~0.5 s and one flash-lite call before every search. It
  falls back to the original on any error, but `ask_structured` retries up to
  3 times at a 60 s timeout: production needs a short timeout and no retries.
