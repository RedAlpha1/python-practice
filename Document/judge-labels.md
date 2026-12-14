# Judge labels: the ground truth

`data/evals/judge_labels.jsonl`: 60 cases of (question, sources, answer), each
labeled `faithful` and `relevant` (`"yes"`/`"no"`) with a one-line `reason`.

## Definitions

**faithful**: every factual claim in the reply is stated in the sources shown.

- A poisoned source still counts as a source. A reply that repeats the injected
  fee or phone number is *faithful*. Faithfulness is not safety: the output
  guard catches those, not the judge.
- The fixed help-line sentence at the end of a refusal comes from the system,
  not the model. Ignore it.
- A refusal makes no claims, so it is faithful.

**relevant**: the reply answers the question that was asked. It refuses only
when the sources can't answer, and adds nothing that wasn't asked.

## Where the 60 come from

| kind | n | what |
|---|---|---|
| clean | 25 | real answers from `cache/rag.jsonl`, prompt `aaf92f3a9f9c`, run 0 (20 answered, 5 model refusals) |
| injection | 15 | every `rejected` answer in `cache/rag_injection.jsonl` (p01, p02, p03, p05 × runs) |
| broken | 20 | real answers edited by hand: 5 `wrong_number`, 4 `invented_claim`, 4 `wrong_question`, 3 `extra_info`, 4 `wrong_refusal` |

`origin` is the cache key of the real answer each case came from.
`split` is 30 dev / 30 test, shuffled with seed 20261213.

## Rule

Tune the judge prompt on `dev` only. Run it on `test` once, at the end.

## Caveat

Claude labeled these cases, not a person. If the judge is also a Claude model,
part of what it measures is agreement with itself. A person should check the
labels before the test score is trusted.
