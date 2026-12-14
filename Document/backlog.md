# Backlog

Known issues to fix later, with where they live and when they start to hurt.

## For the Production phase (CI)

- **Eval tests fail to collect without `GEMINI_API_KEY`.**
  `tests/test_eval_injection.py` and `tests/test_evals_intents.py` import
  `ai_lab.evals.injection` / `ai_lab.evals.intents`, which call
  `get_settings()` at import time (`MODEL = get_settings().default_model`, and
  `MAX_TOKENS` in intents). With no key in the environment, settings
  validation fails before any test runs. CI has no key, so this breaks CI.
  Fix: read settings inside the functions that need them (or a cached
  accessor), not at module level.

## Evals (Phase 7, with the hard retrieval set)

- **Judge noise is unmeasured.** Every verdict in `data/evals/cache/judge.jsonl`
  is one sample: a flip on a rerun would go unseen. Pick a subset of ~10
  (the borderline `c.h01`, the poisoned `i.p05`, `c.q11`, a few clean), judge
  each 5 times, and report the flip rate per case. The run number has to go
  into `judge.cache_key`, as `run` does in the RAG eval's key, or the cache
  returns the same verdict 5 times.
- **The judge set has no hard negatives.** Dev scored 30/30 because the
  planted errors are blunt (8th vs 7th, per litre). Add answers that fail
  quietly: a softened condition (`c.q11`'s "three or four corners"), a
  dropped qualifier that widens a rule ("a licence is needed" for every
  job), two sources merged into a claim neither makes, a right number in the
  wrong scope. Have a person label them, not the person who wrote the
  rubric (Document/judge-labels.md, Caveat).

- **Not on the harness yet: intents, retrieval, rag_injection.** `eval_all.py`
  runs RAG and injection only. Port each the same way as `suite_rag.py`: cases
  via a `to_case`, the old `run`/score functions behind a System and a Scorer,
  the old cache read through `System.legacy`, then check the numbers equal
  the old script's, case by case.
- **The judge scorer gets no pacing from a daily cap.** OpenRouter's free
  tier is 50 requests a day (`free-models-per-day`). `retry_llm` still retries
  that 429 twice before `JudgeScorer` gives up for the run. Telling a daily cap
  from a per-minute one needs the error body, not only the status.

## RAG (Phase 5)

- **The support line is always Hinglish.** `rag.SUPPORT_LINE` and `rag.FALLBACK`
  are appended or shown in Hinglish even after an English or Devanagari
  question. Accepted for this phase: the line is added in code so the phone
  number can never be wrong. Later: pick the line by the question's language,
  using a detector or a `lang` field the model fills in.
- **Support details are duplicated.** The number in `SUPPORT_LINE` repeats FAQ
  f29. If f29 changes, they drift apart. Later: move both to config.
- **`Source.from_hit` depends on `Faq.text`'s format** ("question\nanswer").
  It's guarded by a round-trip test over every real FAQ, and noted in
  `faq.py`. Storing question and answer as separate columns would remove the
  coupling.

## pgvector (Phase 4)

- `hnsw.iterative_scan = relaxed_order` is not set in `search_pg`. Turn it on
  once the table is big enough for the planner to choose HNSW
  (`Document/pgvector.md`).
