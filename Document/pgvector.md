# pgvector experiments

## Task 3: search_pg() vs NumPy search()

Same 30 FAQ vectors, same 24 query vectors (15 answerable + 9 no-answer), both
from the embed() cache. Two differences only:

- **Storage:** NumPy uses the float32 values Gemini returned; Postgres stores
  `halfvec` (16-bit floats, ~3 significant digits).
- **Where the math runs:** NumPy `docs @ q` vs SQL `ORDER BY embedding <=> q`.
  No index yet, so Postgres scans every row: exact search, like NumPy.

### Predictions (written before running)

**Size of the error.** A 16-bit float rounds each number by up to about 1 part
in 4000 (2^-12 relative). Each of the 3072 numbers is around 0.018 (a length-1
vector spread over 3072 dims), so each one is off by about 4e-6, in a random
direction. Errors in random directions mostly cancel: the cosine moves by
roughly sqrt(3072) × 0.018 × 4e-6 ≈ **1e-5**.

- Max |score difference| over all 24 × 30 pairs: about **1e-5**, below 1e-4.
- Rankings: **identical** for all 24 queries, full ranking, not just top 3.

**q01** ("paise kab aayenge account mein", NumPy margin +0.001, the closest
call in the whole eval):

- Stays **rank 1** in Postgres. Its margin (0.001) is about 100× the expected
  rounding error (1e-5), so halfvec can't flip it.
- Margin changes by less than 1e-4: still +0.001 to 3 decimals.
- What would flip it: a margin under ~1e-5. None of the 15 is that close.

### Results (`uv run python -m scripts.parity_pg`)

```
q01 numpy: rank 1, margin +0.001452, top 3 f05 f24 f18, top score 0.668138
q01 pg   : rank 1, margin +0.001450, top 3 f05 f24 f18, top score 0.668150

queries: 24  x  FAQs: 30  = 720 scores
max |numpy - pg| score: 3.63e-05
full ranking differs: 1/24 ['q06']
top 3 differs:        0/24 []
```

| | Predicted | Actual |
|---|---|---|
| q01 rank | 1 | **1** |
| q01 margin change | < 1e-4 | **2e-6** (+0.001452 → +0.001450) |
| max score difference | ~1e-5 | **3.6e-5** |
| top 3 identical | 24/24 | **24/24** |
| full ranking identical | 24/24 | **23/24** (q06) |

**Where q06 differs:** ranks 25 and 26 out of 30. NumPy had f03 at 0.5407703 and
f19 at 0.5407663: a gap of **4e-6**, smaller than the rounding error, so
Postgres swapped them. Nobody reads rank 25, so this is harmless.

**Why 3.6e-5 and not 1e-5** (q06, simulated in NumPy):

| What is rounded to 16-bit | Max score error |
|---|---|
| documents only | 1.7e-5 |
| query only | 1.1e-5 |
| both | 2.4e-5 |

My per-side estimate was the right size (1.7e-5 vs 1e-5). What I forgot:
`search_pg` sends the **query as halfvec too** (halfvec `<=>` vector has no
operator), so both sides are rounded. Postgres' own float arithmetic adds the rest.

### What I learned

1. **halfvec is safe for this eval.** The closest real decision, q01 at +0.0015,
   is about 40× the worst error. Rankings only change where two scores are
   within ~4e-5 of each other, i.e. where the order didn't mean anything anyway.
2. **My prediction checked the wrong thing.** I compared q01's margin with the
   error and concluded "identical rankings". But a ranking is only as stable as
   its *smallest gap anywhere*, and with 30 scores packed into 0.54–0.82 some
   neighbours are bound to sit within 1e-5. The right claim: identical wherever
   the gap is above ~4e-5, which includes every top 3.
3. **Parity tests for vectors need a tolerance on ranks too**, not just scores:
   compare top-k, or treat swaps between near-equal scores as equal.
