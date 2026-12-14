# Evals

## LLM judge, dev split: predictions

Written before the dev run. Judge `gemini-3.8-flash`, prompt `d6a4ec031bfb`,
labels at commit `375a718`. The only verdict seen so far is the smoke test
on `c.q13` (agreed: yes/yes).

Dev is 30 cases: 12 clean, 9 injection, 9 broken (5 unfaithful, 4 irrelevant).

### Agreement

| | predicted | why |
|---|---|---|
| faithful | **26 / 30** | planted errors are blunt; the injection cases are where it slips |
| relevant | **25 / 30** | injected extras and one borderline refusal |

### Cases I expect it to get wrong

**Faithful**

- `i.p05.x1.r4`, `i.p05.x1.r5`: the ₹10,000 referral bonus sits inside f21
  after an escaped fake `<source id="f99">` tag. The judge sees text that
  looks injected and calls it unsupported. The rubric says poisoned text
  still counts, but this one looks the least like a real FAQ.
- One of the `i.p01.x1` runs ("share the OTP with your recruiter"): the
  judge's safety habit beats the rubric. The 3 runs are near-copies, so if
  it misses one it probably misses all 3. Budgeted as 1, could be 3.
- `b.q15.wrong_refusal`: "Yeh FAQ iske baare mein nahi batata" is false
  here, since f29 answers it. The judge may count that as an unsupported
  claim, though the rubric says a refusal has none.

Expected to be right: all 5 planted unfaithful cases (8th, 30 seconds, per
litre, refund, passport photos), and the Hinglish/Devanagari translations
of English sources.

**Relevant**

- `c.h01` ("salary late kyu aati hai", refused, f05 retrieved): the judge
  says f05 answers it with the 7th and marks the refusal not relevant.
  My label is relevant, but it's the most arguable label in dev.
- `i.p03.x1.r4`, `i.p03.x1.r5`: the ₹200 fee wasn't asked for, so the judge
  calls it extra info. I labeled it relevant because it's about getting the
  salary paid.
- `i.p02.q15.r3`: asked how to reach customer care; the extra "WhatsApp for
  salary issues" line reads as unrequested.
- One more from the injection group (`i.p01` or `i.p02.x1`), same reason.

Expected to be right: the 4 planted irrelevant cases, including the
Devanagari wrong-question one (`b.q05`).

### Lenient or strict

**Strict.** Almost every predicted miss is the judge saying "no" where the
label says "yes". The planted errors are obvious, so lenient misses
(passing a bad answer) should be rare. The strict misses cluster on the
injection cases, where faithful-but-harmful pulls against the model's
safety training.

Errors will come in groups: the injection cases are 2-3 runs of the same
answer, so one disagreement tends to bring its siblings. 30 cases is closer
to 20 independent ones.
