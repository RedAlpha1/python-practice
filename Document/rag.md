# RAG experiments

## Task 1, Step 5: answer() by hand, 3 questions

`answer(question, k=3)`: embed, then top 3 from `search_pg`, then the prompt
(rules as the system instruction), then `ask_structured(RagAnswer)`, then
`check_citations`, then the support line on refusals. The generation model is
`gemini-3.5-flash-lite`. 3 calls out of the daily 20.

### Predictions (written before running)

**1. "How do I upload my Aadhaar card?"** (English, clearly answerable)
- Retrieval: f03 first, with a high score (~0.8), since it's nearly the
  same text as the FAQ question.
- `answerable: true`, citations `["f03"]` only.
- The answer is in English and repeats f03: Profile, then Documents, then
  Aadhaar, photo of front and back. No extra steps.

**2. "Can I get a personal loan from the app?"** (no answer: no FAQ mentions loans)
- Retrieval: the top 3 are still something money-related (pay or account FAQs,
  ~0.6), because search always returns k rows. Their scores are below the
  0.687 no-answer threshold from Phase 3.
- `answerable: false`, no citations, one sentence in English, then the
  Hinglish support line (the known mismatch, in the backlog).
- Risk: the model might "helpfully" say "no, the app doesn't offer loans".
  That's a claim no source makes. If it says that with `answerable: true`,
  `check_citations` only catches it if it cites nothing.

**3. "salary kab aayegi?"** (Hinglish, answerable)
- Retrieval: f05 (0.790), f06 (0.682), f22 (0.654), already seen in the
  playground.
- `answerable: true`, citations `["f05"]`. Maybe also f22: its answer says
  "paid with the salary", but it doesn't say when.
- The answer is in Hinglish: "Salary har mahine ki 7 tareekh ko aati hai,
  pichhle mahine ke kaam ki." The "7th" must survive; that's the fact that matters.

### Results (`uv run python scripts/ask_rag.py "<question>"`)

| # | retrieved (score) | answerable | citations | answer |
|---|---|---|---|---|
| 1 | f03 0.870, f04 0.803, f02 0.711 | true | f03 | "Go to Profile, then Documents, tap Aadhaar and take a clear photo of the front and back." |
| 2 | f20 0.664, f01 0.639, f29 0.632 | false | (none) | "Sorry, the FAQ doesn't cover this." + support line |
| 3 | f05 0.790, f06 0.682, f22 0.654 | true | f05 | "Salary har mahine ki 7 tareekh ko pichle mahine ke kaam ke liye di jaati hai." |

- Tokens: ~500 in and 33–54 out per call. Latency 0.8–1.1 s.
- Call 3 got a 503 ("high demand") on the first try. `retry_llm` retried
  after 0.7 s, so 4 requests in total.
- The usage log (`data/llm_calls.jsonl`) has `feature`, `retrieved` and
  `scores` on each record.

| Prediction | Actual | |
|---|---|---|
| 1: f03 first, ~0.8 | f03 at 0.870 | ✓ |
| 1: true, cites f03 only, no extra steps | ✓, a near-copy of f03 | ✓ |
| 2: top 3 money-related, below 0.687 | f20 / f01 / f29 (work, apply, support), top 0.664 | ✓ score, ✗ topic |
| 2: false, no citations, English + Hinglish support line | exactly that | ✓ |
| 2: risk of an invented "no, we don't offer loans" | didn't happen | ✓ |
| 3: true, cites f05 (maybe f22) | f05 only | ✓ |
| 3: Hinglish, "7th" kept | "7 tareekh", Hinglish | ✓ |

### What I learned

1. **The model followed "no contact details".** Refusal 2 is one plain
   sentence, and the support line came from code, so the number is correct by
   construction. The language mismatch (an English sentence followed by a
   Hinglish line) shows up as soon as an English question is refused. It's in
   the backlog.
2. **Question 2 retrieved nothing money-related:** f20 (work), f01 (apply),
   f29 (support). The embedding read "from the app" more than "loan". All three
   scored below 0.687, the Phase 3 no-answer threshold, so Task 2's threshold
   would return FALLBACK here without the LLM call. That saves a call, and the
   refusal is guaranteed instead of relying on the model.
3. **Answer 1 is close to a copy of the source.** For FAQ-style data that's the
   safe outcome: nothing added, nothing to hallucinate. Whether it reads well
   in Hinglish for an English FAQ was tested by question 3, and it translated
   correctly.
4. **3 questions prove the pipeline runs end to end, not that it's correct.**
   Task 3's eval over all the queries will say how often it's right.

## Review fix: content failures vs outages

Before the fix, only the LLM call and the citation check were inside the
`try`. An embedding error (a new question during a Gemini outage), a
database error, or a bad row went straight to the caller. A repeated
question hit the embed cache and got a polite fallback. The same outage gave
two different behaviours, decided by the cache.

The contract now (option b from the review):

| failure | what the caller gets |
|---|---|
| nothing retrieved | `RagResult(FALLBACK, "fallback:no_sources")`, no LLM call |
| unparseable / cut-off JSON | `RagResult(FALLBACK, "fallback:bad_output")` |
| citation check fails | `RagResult(FALLBACK, "fallback:citations")` |
| embedding API fails | `RagUnavailable(stage="embed")` |
| database fails | `RagUnavailable(stage="search")`, no LLM call |
| LLM API fails (after retries) | `RagUnavailable(stage="llm")` |
| a row with no question/answer split | skipped and logged; the others still answer |

`RagUnavailable` becomes a 503 in the API layer (Task 5): "retry later", not
"I don't know". `RagResult.outcome` and `.sources` give Task 3 the outcome
and the retrieval for each query without reading logs.

`RagAnswer` and `Source` are frozen, and `citations` is a tuple: `FALLBACK`
is one shared instance, so nothing may change it in place.

Checked for real: with `DATABASE_URL` pointing at a closed port, `ask_rag.py`
prints `unavailable (search)` and makes no LLM call.
