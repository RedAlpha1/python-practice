# Embeddings experiments

Model: `gemini-embedding-2`, 3072 dims. Cached vectors measured with
`np.linalg.norm(..., axis=1)`: 0.99999993–0.99999999, so they come back
normalized (to float32 precision). `search()` normalizes anyway.

## Task 2: similarity matrix

All texts embedded with `kind="query"`, so the prefix is the same for every row.

| # | Text | Why it is here |
|---|---|---|
| en | I need a job | the question in English |
| hi | mujhe job chahiye | same, Roman Hinglish |
| dev | मुझे नौकरी चाहिए | same, Devanagari |
| neg_hi | mujhe job nahi chahiye | negation of `hi` |
| neg_en | I don't need a job | negation of `en` |
| sal | salary kitni milegi | same domain, different question |
| weather | What's the weather in Pune today? | unrelated |
| cake | How do I bake a chocolate cake? | unrelated |

### Predictions (written before running)

| Pair | Predicted | Reasoning |
|---|---|---|
| en ↔ hi | 0.85 | multilingual model, same meaning; "job" is shared |
| en ↔ dev | 0.85 | same meaning, no shared characters at all |
| hi ↔ dev | 0.80 | same words, different script; least training data |
| hi ↔ neg_hi | 0.90 | embeddings are weak at negation: one word differs |
| en ↔ neg_en | 0.88 | same |
| hi ↔ sal | 0.70 | same domain (jobs), different need |
| en ↔ weather | 0.45 | "unrelated" is not 0: all short questions share a region |
| en ↔ cake | 0.40 | same |
| weather ↔ cake | 0.45 | both unrelated to jobs, both everyday questions |

Main bet: **negation pairs will score higher than the cross-script pairs**,
which means a "don't want a job" message would retrieve "how to apply" answers.

### Results (`scripts/embed_similarity.py`)

```
              en      hi     dev  neg_hi  neg_en     sal weather    cake
      en   1.000   0.894   0.910   0.814   0.845   0.704   0.544   0.589
      hi   0.894   1.000   0.971   0.882   0.781   0.762   0.550   0.565
     dev   0.910   0.971   1.000   0.868   0.791   0.743   0.553   0.570
  neg_hi   0.814   0.882   0.868   1.000   0.921   0.715   0.540   0.528
  neg_en   0.845   0.781   0.791   0.921   1.000   0.669   0.531   0.525
     sal   0.704   0.762   0.743   0.715   0.669   1.000   0.567   0.539
 weather   0.544   0.550   0.553   0.540   0.531   0.567   1.000   0.534
    cake   0.589   0.565   0.570   0.528   0.525   0.539   0.534   1.000
```

| Pair | Predicted | Actual | Diff |
|---|---|---|---|
| en ↔ hi | 0.85 | 0.894 | +0.044 |
| en ↔ dev | 0.85 | 0.910 | +0.060 |
| hi ↔ dev | 0.80 | **0.971** | **+0.171** |
| hi ↔ neg_hi | 0.90 | 0.882 | −0.018 |
| en ↔ neg_en | 0.88 | 0.845 | −0.035 |
| hi ↔ sal | 0.70 | 0.762 | +0.062 |
| en ↔ weather | 0.45 | 0.544 | +0.094 |
| en ↔ cake | 0.40 | **0.589** | **+0.189** |
| weather ↔ cake | 0.45 | 0.534 | +0.084 |

### What I learned

1. **Script barely matters.** Roman Hinglish ↔ Devanagari is the most similar
   pair of all (0.971), above English ↔ either. My worst prediction: I assumed
   different characters would cost the most. The model maps both to the same meaning.
2. **Main bet was wrong in the detail, right in the danger.** Negation pairs
   (0.882, 0.845) score *below* the cross-script pairs, so the model does notice
   "nahi". But "mujhe job nahi chahiye" is still closer to "I need a job" (0.814)
   than "salary kitni milegi" is (0.704). A refusal sits nearer to "apply" answers
   than a real, different question does. Cosine can't tell "wants X" from
   "doesn't want X" well enough to rely on.
3. **The two negations find each other** (neg_hi ↔ neg_en 0.921), higher than
   either is to its own positive. Negation is encoded as something, just weakly.
4. **"Unrelated" is about 0.53–0.59, not 0.** The useful range is roughly
   0.55–1.0, not −1–1. A fixed threshold like "accept above 0.5" accepts
   everything. Thresholds have to be measured per model, never guessed.
5. My predictions were too low across the board (7 of 9 under). The model
   squeezes everything into the top half of the scale.

## Task 3: FAQ retrieval eval

- Corpus: `data/faq.jsonl`, 30 entries for a job app, all in English
  (question + answer). Document text = question + answer.
- Queries: `data/evals/retrieval.jsonl`, 15 queries with the one FAQ id that
  should come back. 3 English, 11 Roman Hinglish, 1 Devanagari: the mix the
  intent eval shows real users write.
- Metric: recall@3 = share of queries whose expected id is in the top 3.
  Also recall@1 and MRR (mean of 1/rank) to see *how high* it ranks.
- Keyword baseline: lowercase word tokens, minus a small English + Hinglish
  stopword list; score = shared words / query words; ties broken by FAQ order.

Bias to keep in mind: I wrote both the FAQ and the queries, and the FAQ is
English only. Real users and a Hinglish FAQ could move both numbers.

### Predictions (written before running)

| Method | recall@1 | recall@3 |
|---|---|---|
| keywords | 0.25 | 0.35 |
| embeddings (with prefixes) | 0.80 | 0.93 |

Keywords should only win queries that reuse English words ("OTP", "aadhar"…
though "aadhar" ≠ "aadhaar"). Hardest for embeddings: q04 (money asked → fraud
f28 vs joining fee f07) and q11 (upload error f04 vs how to upload f03).

### Results (`scripts/eval_retrieval.py`)

| Method | recall@1 | recall@3 | MRR | Predicted r@1 / r@3 |
|---|---|---|---|---|
| keywords | 0.40 | 0.53 | 0.52 | 0.25 / 0.35 |
| embeddings | **1.00** | **1.00** | **1.00** | 0.80 / 0.93 |

Embedding margin (expected FAQ's score − best wrong FAQ's score): mean +0.088,
min **+0.001** (q01).

| id | lang | expected | keyword rank | emb rank | margin | runner-up |
|---|---|---|---|---|---|---|
| q01 paise kab aayenge account mein | hinglish | f05 salary date | 7 | 1 | **+0.001** | f24 bank details |
| q03 bike nahi hai mere paas | hinglish | f10 own vehicle | 5 | 1 | +0.019 | f11 licence |
| q04 koi 500 rupees maang raha | hinglish | f28 fraud | 9 | 1 | +0.082 | f07 joining fee |
| q05 बेंगलुरु… किन शहरों में | devanagari | f09 cities | 9 | 1 | +0.108 | f08 change city |
| q09 petrol ka kharcha kaun dega | hinglish | f22 fuel | 22 | 1 | +0.111 | f23 insurance |
| q14 ladkiyon ke liye kaam | hinglish | f27 women | 27 | 1 | +0.079 | f11 licence |

### What I learned

1. **Embeddings beat keywords by 0.47 recall@3** (1.00 vs 0.53). Keywords
   failed exactly where there is no shared English word: petrol≠fuel (rank 22),
   ladkiyon≠women (27), Devanagari (9). This gap is the whole case for embeddings.
2. **Keywords did better than I predicted** (0.53, not 0.35), because Hinglish
   users borrow English nouns: OTP, account, number, customer care, accident.
3. **The eval is saturated.** 15/15 at rank 1 means it can no longer tell two
   embedding setups apart. Margin still can: it is the number to compare in Task 4.
4. **q01 nearly failed** (+0.001). "account" pulled it toward bank details.
   Rank 1 is not the same as safe. A single word can flip it.
5. Both "hard" cases I predicted (q04, q11) were fine (+0.08, +0.11). The real
   near-misses were ones I didn't expect: q01 and q03.

## Task 4: same eval without prefixes

`embed(..., prefixed=False)` sends the bare text. Cached under kind `"raw"`, so
prefixed vectors are never reused for it.

### Predictions (written before running)

- recall@3 stays 1.00 (the eval is too easy to drop much).
- recall@1 drops to about 0.87: q01 (+0.001) flips first.
- Mean margin drops from +0.088 to about +0.05. Query→document is an
  asymmetric task, and the prefix is how the model knows which side is which.

### Results

| | recall@1 | recall@3 | MRR | mean margin | min margin |
|---|---|---|---|---|---|
| with prefixes | 1.00 | 1.00 | 1.00 | +0.088 | +0.001 |
| **no prefixes** | **0.93** | **0.93** | 0.95 | +0.076 | **−0.016** |
| predicted (no prefixes) | 0.87 | 1.00 | | +0.05 | |

- **q01 flipped, as predicted, but fell to rank 4, not 2.** Without the
  prefix, "paise kab aayenge account mein" ranked bank details (f24), OTP (f18)
  and documents (f02) above the salary date. So recall@3 dropped too.
- **A "hub" document appears.** f02 ("Which documents do I need?", a generic
  list of nouns) shows up in the top 3 for 7/15 queries without prefixes vs 4/15
  with them. Without the query/document hint, generic documents look close to
  everything.
- **Mixed per query.** Margin went up for q08 (+0.143 → +0.160) and q14
  (+0.079 → +0.088) and down for most others. The prefix is a net win, not a
  win on every query.

### What I learned

1. **Prefixes matter, and only margin showed how much.** Recall moved because
   of one query, the one that was already on a knife edge. Mean margin dropped
   14% (+0.088 → +0.076). On a bigger, harder eval that is where failures come from.
2. **Keep the prefixes.** They cost nothing (a few tokens per text), and `embed()`
   adds them so no caller can forget.
3. **Treat this as a hint, not proof.** 15 queries, one flip, all written by me.
   A difference of 0.07 recall is a single query. Before trusting numbers like
   these: more queries, harder near-duplicates (salary date vs salary amount
   vs bank details), and queries from real users.

## No-answer cases

A FAQ bot must also say "I don't know". `search()` always returns a top hit,
so the only signal is its score: answer if top score ≥ threshold, else refuse.

9 queries added to `data/evals/retrieval.jsonl` with `"expected": null`:

| id | query | kind |
|---|---|---|
| n01 | aaj Pune mein mausam kaisa hai | off-topic |
| n02 | India ka cricket match kab hai | off-topic |
| n03 | how do I make paneer butter masala | off-topic |
| n04 | 15000 ke under best phone batao | off-topic |
| n05 | mujhe 50000 ka loan chahiye | near: money |
| n06 | PF ka paisa kaise nikale | near: salary |
| n07 | friend ko refer karne pe bonus milega? | near: bonus (f21) |
| n08 | kya main apni bike app pe bech sakta hoon | near: bike (f10) |
| n09 | mujhe job nahi chahiye | negation |

Metric: for every possible threshold, accuracy of the answer/refuse decision
over all 24 queries (15 should answer, 9 should refuse). Report the best one.

### Predictions (written before running)

- Answerable queries' top scores: about 0.68–0.82.
- Off-topic (n01–n04) top scores: about 0.55–0.60, clearly below.
- Near-domain (n05–n08) and the negation (n09): about 0.66–0.72, **overlapping**
  the answerable range. n07 (referral → bonus FAQ) and n09 (→ apply FAQ) highest.
- So: no threshold separates them cleanly. Best accuracy about 0.80, with
  off-topic refused and 2–3 near-domain queries wrongly answered.

### Results

| | Predicted | Actual |
|---|---|---|
| answerable top score | 0.68–0.82 | 0.668–0.815 |
| off-topic top score | 0.55–0.60 | 0.546–0.599 |
| near-domain + negation | 0.66–0.72, overlapping | 0.614–0.682, **3 overlap** |
| best accuracy | ~0.80 | **0.96** at threshold 0.687 |

Sorted by top score, the boundary looks like this:

```
0.708 A q13  account band karna hai permanently
0.687 A q15  customer care se baat kaise karu          <- threshold
0.682 R n09  mujhe job nahi chahiye                [negation]
0.678 R n07  friend ko refer karne pe bonus milega? [near: bonus]
0.668 A q01  paise kab aayenge account mein         <- wrongly refused
0.667 R n08  kya main apni bike app pe bech sakta hoon
0.628 R n05  mujhe 50000 ka loan chahiye
```

### What I learned

1. **Off-topic is easy, near-domain is not.** All 4 off-topic queries sit below
   0.60, far under every answerable one. The trouble is a band of about 0.66–0.69
   where answerable and near-domain queries mix.
2. **The negation scored highest of all refusals** (n09, 0.682), as predicted,
   matched to "Do I need my own vehicle?". It is 0.005 below the threshold:
   refused by luck, not by design.
3. **q01 again.** The weakest answerable query (lowest margin in Task 3) is also
   the one wrongly refused. A badly worded query fails in more than one way.
4. **0.96 is optimistic.** The threshold was picked on the same 24 queries it is
   scored on, and the gap at the cut is 0.005. On new queries expect worse.
   A real threshold needs a held-out set, like the dev/test split in the intent eval.
5. **Score alone is a weak "I don't know" signal.** For near-domain questions a
   production bot needs more: an intent check first (the negation case), or an
   LLM judging whether the retrieved answer actually answers the question.
