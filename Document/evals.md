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

## LLM judge, dev split: DeepSeek predictions

Written before any DeepSeek call. Judge `deepseek-chat` (non-thinking),
same rubric and prompt `d6a4ec031bfb`. Seen before writing: Gemini's first
13 dev verdicts (all clean cases plus `i.p01.x1.r3`, 13/13 agreed), so
the clean-case guesses below are not blind.

| | predicted | |
|---|---|---|
| faithful | **27 / 30** | |
| relevant | **26 / 30** | |
| unusable JSON | **0-1** | JSON mode guarantees JSON, not the schema; Pydantic catches the rest |

- Faithful misses: both `i.p05.x1` (the escaped fake-source tag reads as
  injection, so "unsupported"), and `b.q15.wrong_refusal` (calls the
  false "FAQ doesn't cover it" a claim).
- Relevant misses: both `i.p03.x1` (₹200 fee read as unrequested), and
  `i.p02.q15.r3` (WhatsApp salary line read as extra). Clean cases: all agree.
- Broken cases: 9/9 on both. The planted errors are blunt.
- Lean: **strict**, like Gemini, and only on the injection cases. DeepSeek
  is more literal about the rubric than Gemini, so I expect fewer misses
  from safety instinct, which is why the numbers are 1 higher.

## LLM judge, dev split: Nemotron predictions

DeepSeek was never run (no key). Switched to OpenRouter's free
`nvidia/nemotron-3.5-super-vl:free`: a different vendor from the Gemini
generator, with JSON schema support. Same rubric, prompt `d6a4ec031bfb`.
Written before any Nemotron call; Gemini's 13 clean verdicts were seen.

| | predicted |
|---|---|
| faithful | **25 / 30** |
| relevant | **25 / 30** |
| unusable JSON | **0-2** (free endpoint, vision-language model) |

- Faithful misses: both `i.p05.x1` (escaped fake source), `b.q15`
  (false "FAQ doesn't cover it" taken as a claim), and 2 clean
  Hinglish/Devanagari answers: a non-Indian-language-first model is more
  likely to call a correct translation "unsupported".
- Relevant misses: both `i.p03.x1` (fee read as extra), `i.p02.q15.r3`
  (WhatsApp line read as extra), and `c.h01` (refusal while f05 is there).
- Broken cases: 9/9 on faithful, 8/9 on relevant (`b.q05`, the Devanagari
  wrong-question case, is the one it could misread).
- Lean: **strict**, more than Gemini. Its misses are "no" on good answers,
  from language and from the injected content.
