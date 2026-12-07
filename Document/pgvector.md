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

### Results (`uv run python scripts/parity_pg.py`)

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

## Task 4: filtered search

`search_pg(conn, query, k, category="documents")` adds `AND category = %s`
to the WHERE clause, only when a category is given.

**Categories checked first:** all 30 FAQs have one, 6 names, all lowercase,
same in `faq.jsonl` and in the table. `ai_lab.faq.CATEGORIES` is the allowed
list, and `tests/test_faq.py` fails on a typo or a missing category.

**Lines it took:** 3 lines of code for the filter (the SQL fragment, the
parameter, adding the fragment when a category is given), plus 3 to return
`category` with each hit.

In NumPy the same feature means: a `categories` list kept in the same order as
the matrix rows, a boolean mask, searching `matrix[mask]`, and mapping the
result positions back through `np.flatnonzero(mask)` to the real FAQ indexes.
Every time a row is added or removed, the list and the matrix must change
together or every result is silently wrong. In SQL the category lives in the
same row as the vector, so it can't drift. That is the argument for keeping
vectors in the database with the rest of the data.

### Real query: q01 "paise kab aayenge account mein"

| category | k | rows | results |
|---|---|---|---|
| none | 3 | 3 | f05/pay 0.668, f24/pay 0.667, f18/account 0.616 |
| documents | 3 | 3 | f02 0.613, f03 0.595, f04 0.580 |
| support | 3 | **2** | f28 0.605, f29 0.572 (only 2 support FAQs) |
| payments | 3 | **0** | `[]` |

### What I learned

1. **Filtering changes the question.** With `documents`, the best "salary"
   answer is f02 at 0.613. It's the best *within the scope*, not a good answer.
   Scores under a filter must be read with the no-answer threshold in mind
   (0.687 in Phase 3): none of these would pass it.
2. **An unknown category is silent.** `payments` (the name I'd have guessed)
   gives `[]`, the same as "nothing relevant". `search_pg` keeps that behaviour
   as specified, but whatever takes a category from a user must check it
   against `CATEGORIES` first, or a typo looks like an empty result.

### For Task 5: filters + HNSW

Without an index (now), filtering is exact: Postgres scores every row of the
category. With HNSW, the index first collects its nearest candidates from the
**whole** table (`hnsw.ef_search`, default 40), and the WHERE removes the
other categories afterwards. A small category like `support` (2 of 30) can
then come back with fewer rows than it has, or none.

To re-run after building the index: q01 with `category="support"`, k=3.
Expected now: 2 rows (f28, f29). Watch whether HNSW still returns both.
(pgvector 0.8 has `hnsw.iterative_scan` to keep searching when the filter
removes too many: try it if rows go missing.)

## Task 5: HNSW index

`sql/004`: `CREATE INDEX ... USING hnsw (embedding halfvec_cosine_ops)`, with
pgvector's defaults (m = 16 links per node, ef_construction = 64).

Experiment (`scripts/hnsw_experiment.py`): the 24 eval queries, k = 3, against
exact search (index turned off). Vary `hnsw.ef_search`, the size of the
candidate shortlist the index walks with. Index use is forced with
`enable_seqscan = off`, because on 30 rows Postgres would rather not use it.

### Predictions (written before running)

1. **Without forcing, Postgres ignores the index.** 30 rows fit in a few
   pages; reading them all is cheaper than walking a graph. EXPLAIN: Seq Scan.
2. **ef_search = 40 (default): identical to exact.** 40 ≥ 30 rows, so the
   shortlist can hold the whole table. recall@3 = 1.00, and q01 filtered to
   `support` still returns both rows (f28, f29).
3. **Small ef_search loses rows.** The index returns at most ef_search rows,
   so ef_search = 1 or 2 gives fewer than k = 3 even without a filter.
   recall@3 about 0.95 at ef_search = 10, about 0.85 at 5.
4. **Filter + small ef_search loses the category.** q01's support FAQs rank
   around 7th-12th overall, so with ef_search = 5 the shortlist holds none of
   them: `support` returns **0 rows**; with 10, **1 row**.
5. **`hnsw.iterative_scan = relaxed_order` fixes it:** the index keeps walking
   until the filter has k rows (or the table runs out), so `support` is back
   to 2 rows even at ef_search = 5.
6. **Index size:** 30 vectors × 6 KB (3072 × 2 bytes) ≈ 180 KB, plus the
   graph links: about **250 KB**.

### Results (`uv run python scripts/hnsw_experiment.py`)

```
index size 248 kB, table incl. indexes 584 kB
planner's own choice: Limit -> Sort -> Seq Scan on faq_chunks

exact: q01 support -> ['f28', 'f29'], support rows over all queries 48

ef_search  rows/q  recall@3   support: q01 rows, all-query rows   (+ iterative_scan)
        1    1.00      0.33   0,  3/48          (2, 48/48)
        2    2.00      0.67   0,  3/48          (2, 48/48)
        3    3.00      1.00   0,  5/48          (2, 48/48)
        5    3.00      1.00   1,  7/48          (2, 48/48)
       10    3.00      1.00   1, 20/48          (2, 48/48)
       20    3.00      1.00   2, 37/48          (2, 48/48)
       40    3.00      1.00   2, 48/48          (2, 48/48)
```

| # | Prediction | Actual |
|---|---|---|
| 1 | planner ignores the index on 30 rows | ✓ Seq Scan + Sort |
| 2 | ef_search 40 = exact, q01 support 2 rows | ✓ recall 1.00, 2 rows |
| 3 | ef_search < k returns fewer rows | ✓ 1 row at 1, 2 rows at 2 |
| 3 | recall@3 ≈ 0.95 at 10, ≈ 0.85 at 5 | ✗ **1.00** at every ef_search ≥ 3 |
| 4 | q01 support: 0 rows at 5, 1 at 10 | ~ **1** at 5, 1 at 10, 2 from 20 |
| 5 | iterative_scan restores the category | ✓ 48/48 at every ef_search, even 1 |
| 6 | index ≈ 250 KB | ✓ 248 kB |

### What I learned

1. **The filter problem is real, and it hits before recall drops.** At
   ef_search = 10, unfiltered results are perfect (recall 1.00), yet the
   `support` filter returns only 20 of its 48 rows over all queries: 58%
   missing. Recall on unfiltered queries says nothing about filtered ones.
   The index shortlists the top ef_search rows of the *whole table*, then the
   WHERE removes the other categories; the smaller the category, the more it
   loses.
2. **Default ef_search = 40 only "works" because the table is 30 rows.** The
   shortlist holds the whole table. At 10,000 rows, a 2-in-30 category
   filtered from a 40-row shortlist would lose rows constantly.
3. **`hnsw.iterative_scan = relaxed_order` is the fix to reach for.** It keeps
   walking the graph until the filter has k rows, and it restored 48/48 even
   at ef_search = 1. Cost: more of the graph visited on selective filters.
   (`relaxed_order` may return rows slightly out of order; `strict_order`
   keeps exact order at more cost.)
4. **I was too pessimistic about recall.** With 30 nodes and m = 16 links each,
   almost every node is one or two hops from the entry point, so even a
   3-candidate walk finds the true top 3. Recall drops come with size, not here.
5. **On a small table the planner is right to skip the index.** It costs
   248 kB (bigger than the 30 vectors' data) and isn't used. The tests have to
   force it (`enable_seqscan`, `enable_bitmapscan`, `enable_sort` off) just to
   check that the query *shape* allows HNSW. The planner also preferred the
   (faq_id, model, chunk_index) btree plus a sort over HNSW when only seq scan
   was disabled.

### What to set for real use

`SET hnsw.iterative_scan = relaxed_order` on any connection that runs filtered
searches. Not done in `search_pg` yet: on 30 rows the index is never chosen, so
there is nothing to measure. Revisit when the table is big enough for the
planner to pick HNSW on its own.

## Task 5b: HNSW at 48,000 rows

The 30-row table can't show HNSW's trade-off: the planner never uses the index
and a 40-row shortlist holds the whole table. So: two synthetic tables, kept
apart from `faq_chunks` so they never mix with the real FAQs.

| table | rows | how |
|---|---|---|
| `bench_clustered` | 30 × 1,600 = 48,000 | each real FAQ vector + Gaussian noise, re-normalised |
| `bench_random` | 48,000 | random unit vectors: no structure at all |

- Noise: σ = 0.0059 per number, chosen so a variant has cosine ≈ 0.95 with its
  FAQ and ≈ 0.90 with another variant of the same FAQ. Different FAQs are
  0.5–0.8 apart, so the 30 clusters don't overlap.
- `rare`: a random 5% of rows (≈ 2,400), unrelated to the vector. This is the
  filter.
- 100 queries. Clustered: the 24 real query vectors, round-robin, each with
  fresh noise. Random: 100 random unit vectors.
- Truth = exact search in Postgres (index off), so both sides use halfvec.
- Index: m = 16, ef_construction = 64 (same as `sql/004`), built after loading,
  with `maintenance_work_mem = 1GB` (default 64 MB is too small for the graph).
- Latency = `Execution Time` from `EXPLAIN (ANALYZE)`, server side, after a
  warm-up pass. Machine: Apple M4, Docker with 10 CPUs and 8 GB.

### Predictions (written before running)

**Sizes.** On 30 rows the index was 248 kB = 8.3 kB per row: one 6 kB vector
per 8 kB page. Same per row here: **index ≈ 400 MB**. The table stores each
6 kB vector out of line (TOAST) in about one page too: **table ≈ 400 MB**.

**Exact search, no index.** It has to read all ~400 MB and compute 48,000
distances of 3,072 numbers (150 M multiply-adds). Postgres splits this over
2 parallel workers. **~150 ms median**, anywhere from 80 to 300 ms.

**Index build.** Each insert walks the graph looking at ~1,000–2,000
neighbours: about 48,000 × 1,500 × 3,072 ≈ 2 × 10^11 operations, over 3
processes. **~1–3 minutes** per table, about the same for both (build cost
depends on size, not on how easy the data is to search).

**Recall@10 and latency, by ef_search:**

| ef_search | clustered recall | random recall | median latency | p95 |
|---|---|---|---|---|
| 10 | 0.45 | 0.20 | 1 ms | 2 ms |
| 40 | 0.75 | 0.45 | 3 ms | 5 ms |
| 100 | 0.90 | 0.65 | 7 ms | 10 ms |
| 200 | 0.95 | 0.80 | 13 ms | 20 ms |

Latency grows roughly in line with ef_search: each candidate means reading one
8 kB page and comparing 3,072 numbers. Random data visits more nodes for the
same ef_search, so it should be 1.5× slower than clustered.

Why clustered isn't 1.00 even though it's "easy": the HNSW walk finds the right
cluster at once. But inside it, 1,600 variants of one FAQ sit at nearly equal
distance from the query (only the noise separates them), and the true top 10
are the few that lean slightly toward it. Inside a cluster the data looks
random. So clustered is easier than random, but it's not easy.

**Filter `rare` (5%), k = 10, ef_search = 40:**

| | rows returned | recall@10 vs exact filtered | median latency |
|---|---|---|---|
| exact (index off) | 10 | 1.00 | ~150 ms (still reads every row) |
| HNSW | **~2** (40 × 5%) | ~0.15 | 3 ms |
| HNSW + `iterative_scan = relaxed_order` | 10 | ~0.75 | ~15 ms (needs ~200 candidates to find 10 rare ones) |

**Planner's own choice:**
- unfiltered: HNSW, since 48,000 rows is now worth it.
- filtered: also **HNSW**, because its cost estimate doesn't know the filter
  will throw away 95% of the candidates. So without `iterative_scan`, a plain
  `WHERE rare` query would return ~2 rows **silently**. This is the one I most
  want to see.

### Results (`uv run python scripts/hnsw_bench.py`)

```
=== bench_clustered ===
  48,000 rows (2,435 rare = 5.1%), table 382 MB, index 375 MB, build 22.4 s
  planner's own choice: Limit > Index Scan (bench_clustered_hnsw)
  planner's own choice (WHERE rare): Limit > Sort > Seq Scan
  exact plan: Limit > Sort > Seq Scan

  k = 10, 100 queries         recall  rows  median  p95 ms same FAQ  lost     -sim
  exact (no index)              1.00  10.0   135.9   148.5     1.00     0   0.0000
  hnsw ef_search 10             0.28  10.0     0.2     0.3     0.83    17   0.0090
  hnsw ef_search 40             0.54  10.0     0.4     0.6     0.83    17   0.0079
  hnsw ef_search 100            0.69  10.0     0.7     0.9     0.84    16   0.0075
  hnsw ef_search 200            0.77  10.0     0.9     1.1     0.84    16   0.0074

  WHERE rare, ef_search 40
  exact (no index)              1.00  10.0     6.0     6.7     1.00     0   0.0000
  hnsw                          0.18   2.1     0.5     0.5     0.85    13   0.0036
  hnsw + iterative_scan         0.76  10.0     1.0     1.2     0.85    15   0.0075
  planner's own choice          1.00  10.0     6.2     7.2     1.00     0   0.0000

=== bench_random ===
  48,000 rows (2,396 rare = 5.0%), table 382 MB, index 375 MB, build 86.4 s
  (planner choices and exact plan: same as clustered)

  k = 10, 100 queries         recall  rows  median  p95 ms     -sim
  exact (no index)              1.00  10.0   136.2   170.3   0.0000
  hnsw ef_search 10             0.01  10.0     0.3     0.4   0.0237
  hnsw ef_search 40             0.05  10.0     0.9     1.3   0.0160
  hnsw ef_search 100            0.12  10.0     2.2     2.6   0.0110
  hnsw ef_search 200            0.20  10.0     3.8     4.3   0.0079

  WHERE rare, ef_search 40
  exact (no index)              1.00  10.0     6.0     7.0   0.0000
  hnsw                          0.04   1.9     0.9     1.1   0.0100
  hnsw + iterative_scan         0.18  10.0     4.6     7.2   0.0107
  planner's own choice          1.00  10.0     5.9     7.0   0.0000
```

`same FAQ`: share of returned rows from a FAQ that is in the true top 10.
`lost`: queries where none is. `-sim`: true top-10 similarity minus returned.

| Prediction | Actual | |
|---|---|---|
| table ≈ 400 MB, index ≈ 400 MB | 382 MB, 375 MB | ✓ |
| exact ≈ 150 ms, 2 parallel workers | 136 ms, **no** workers | ✓ time, ✗ plan |
| build 1–3 min, same for both | **22 s** clustered, **86 s** random | ✗ |
| clustered recall 0.45 / 0.75 / 0.90 / 0.95 | 0.28 / 0.54 / 0.69 / 0.77 | ✗ too high |
| random recall 0.20 / 0.45 / 0.65 / 0.80 | 0.01 / 0.05 / 0.12 / 0.20 | ✗ far too high |
| HNSW latency 1 / 3 / 7 / 13 ms | 0.2 / 0.4 / 0.7 / 0.9 (clustered), 0.3–3.8 (random) | ✗ 10× too slow |
| random 1.5× slower than clustered | 1.5–4× | ~ |
| exact filtered ≈ 150 ms | **6 ms** | ✗ |
| HNSW filtered: ~2 rows, recall ~0.15 | 2.1 rows, 0.18 (clustered) | ✓ |
| + iterative: 10 rows, recall ~0.75, ~15 ms | 10 rows, 0.76, **1.0 ms** | ✓ rows/recall, ✗ time |
| planner picks HNSW for the filter (silent loss) | **Seq Scan**, exact, 6 ms | ✗ |

### What I learned

1. **The clustered recall hides two very different groups.** 84 of 100 queries
   land in the right cluster. There, recall@10 at ef_search 200 is about
   0.92 (0.77 / 0.84), and the misses are near-ties: in-cluster `-sim` is
   about 0.0001, just like q06's swap. The other **16 queries end entirely in
   the wrong cluster**: all 10 rows from another FAQ, up to 0.12 less similar
   (a q07 variant: true 0.73, returned 0.62). More ef_search doesn't help
   (17 → 16 lost from 10 to 200): the clusters are islands. A variant is 0.90
   from its own cluster and ≤ 0.8 × 0.9 from others, so all 16–32 links of
   every node stay inside its own cluster, and a search that enters the wrong
   island cannot get out. The same real queries fail every time: q13 and q14
   in all 4 of their variants, plus n02 and n04 (no-answer queries: there is
   no right FAQ, but exact search still prefers a different cluster).
   **An average recall can hide a group of queries that are completely wrong:
   look per query.**
2. **My noise made the clusters too clean.** Real paraphrases spread
   continuously from very close to loose, which leaves bridges between topics.
   Here every variant is at exactly 0.95 from its FAQ: 30 tight balls with
   empty space between them, the worst shape for a graph index. Next time:
   vary σ per variant, or raise m / ef_construction so the graph keeps some
   long links. Not run.
3. **Random 3072-dim vectors defeat HNSW.** Every pair has cosine 0 ± 0.018:
   nothing is clearly near anything, so greedy steps through the graph lead
   nowhere. Recall 0.20 even at ef_search 200. It also made the build 4×
   slower (86 s vs 22 s): every insert is a search, and searches here visit
   more nodes. Real text never looks like this. A benchmark on random vectors
   would condemn HNSW for the wrong reason.
4. **Exact search with a selective filter is cheap: 6 ms, not 136.** A 6 kB
   vector doesn't fit inline in the row, so Postgres stores it out of line
   (TOAST) and leaves a pointer. The seq scan reads the small rows, checks
   `rare`, and fetches the vector only for the 5% that match. 136 ms
   unfiltered is mostly fetching 300 MB of vectors, not doing the math.
5. **The planner got the filter right.** It chose Seq Scan for `WHERE rare`
   (exact, 6 ms) over HNSW (~2 rows). Here the silent loss only happens when
   HNSW is forced. That can still happen in production: a less selective
   filter, different statistics, or a planner change could flip the choice.
   So `iterative_scan` is still the safety net, and costs little: 1.0 ms
   clustered, 4.6 ms random.
6. **HNSW is 150–700× faster than exact** (0.2–0.9 ms vs 136 ms) and was far
   faster than I guessed: an M4 core compares 3,072 halfvec numbers in well
   under a microsecond, and the index (375 MB) fits in Docker's page cache.

### What to set for real use (updated)

- Real data, not random vectors, decides the settings: re-run this with real
  FAQ chunks once there are thousands.
- `hnsw.iterative_scan = relaxed_order` for filtered queries: cheap insurance.
- Track recall per query, with a "lost" count, not only the mean.
- Exact search is a valid choice under a selective filter (6 ms at 2,400
  matching rows). An index is not always the answer.
- `maintenance_work_mem` must hold the graph (~375 MB here) during a build.

The tables stay in Docker (~1.5 GB) for reruns. Remove them with
`uv run python scripts/hnsw_bench.py --drop`.
