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
