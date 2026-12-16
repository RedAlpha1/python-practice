# Break test: does the gate catch a language regression?

Change: remove the language rule from both copies in `src/ai_lab/rag.py`
(`RULES`: "Reply in the same language..." and "The sources are in English...
translate..."; `RULES_AGAIN`: "Same language as the question..."). Run
`scripts/eval_all.py --evals rag --check`, then revert both.

## Prediction (written before running, by Claude at the user's request, not by Prakhar)

- **Metric:** `rag.language_ok` drops from 35/35 (100%) to about 20-25/35
  (~60-70%). Sources and instructions are in English, so flash-lite will drift
  to English on romanized Hinglish questions, refusals included. Devanagari
  (1 case) likely stays Devanagari: script is a stronger cue than romanized
  Hindi. English cases (3-4) stay correct.
- **Other metrics:** decision, retrieval, citation and answer_correct unchanged
  (key facts are numbers and app labels, language-independent). `faithful` and
  `relevant` unchanged within one case: the judge checks facts, not language.
  But they may come out INCOMPLETE: the prompt change misses the cache, so all
  35 replies need new judge calls, and today's 50-call free quota was partly
  used by the baseline run.
- **Exit code of `--check`:** 1 (regression).
- **Why:** `language_ok` is scored by `detect_language()` with no judge call, so
  it is complete even if the judge quota runs out, and `gate_exit_code` checks
  FAIL before INCOMPLETE; with no `margins.json` any drop fails.
