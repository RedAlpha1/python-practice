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

Note, added before running: the rule also appears in the `answer` field's
schema description ("in the same language as the question", twice) and in the
refusal rule ("in the question's language"). Removed too, so no copy covers for
the others. Prediction unchanged.

## Result

`--check` exit **1**: `GATE FAILED: 1 metric(s) below baseline - margin`.

```
metric                          baseline       now   margin
rag.answer_correct                100.0%    100.0%     4.5%  ok
rag.citation_correct              100.0%    100.0%     4.5%  ok
rag.decision_correct              100.0%    100.0%     2.5%  ok
rag.faithful                       97.1%    100.0%     2.9%  INCOMPLETE
rag.language_ok                   100.0%      8.6%     2.9%  FAIL
rag.relevant                       97.1%    100.0%     2.9%  INCOMPLETE
rag.retrieval_hit                 100.0%    100.0%     4.3%  ok
```

`language_ok` by language: english 3/3, hinglish 0/31, devanagari 0/1,
refusals 0/12. Judge got through 14 of 35 replies before its daily quota.

## Prediction vs result

- Exit code 1: **right**, for the predicted reason. FAIL outranks INCOMPLETE,
  and `language_ok` needs no judge, so the judge quota running out (faithful,
  relevant INCOMPLETE) did not hide the regression.
- `language_ok` ~60-70%: **wrong**, it fell to 8.6%. Without the rule the model
  answers every non-English question in English, the Devanagari one included.
  Script was not the stronger cue I assumed; the English sources were.
- Other metrics unchanged: **right**. Language does not touch retrieval,
  decision, citations or key facts.

## What the run also showed

The first two attempts stopped on model 503s at 6/40 and 12/40 runs with
`language_ok` already at 0/6 and 2/12, and the gate said INCOMPLETE: "nothing
failed so far". With 35 language cases and a 2.9% margin, 2 failures already cap the metric
below baseline - margin whatever the rest do, so a partial run could report
FAIL early. Not changed here: the gate stays conservative.
