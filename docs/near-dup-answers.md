# answer() on the near-duplicate retrieval misses

Hard set, dev, the 6 near_dup queries whose expected FAQ was not rank 1 for
embeddings. One `answer()` call each (k=3, Postgres search, gemini-3.5-flash-lite),
on `feat/hard-retrieval-set` at 5315922. Full reply recorded; "used" = the
FAQ ids the reply cites. The support line is added by code on refusals.

## x16: account mein paise nahi aaye

- expected: f05
- retrieved (k=3): f24 0.653, f18 0.653, f04 0.623
- outcome: refused, used: none
- reply: "FAQ mein is baare mein jaankari uplabdh nahi hai. Madad ke liye app mein Help tap karke humse chat karein, ya 1800-123-4567 par call karein (9 AM se 9 PM)."
- **Wrong: refused.** f05 not retrieved (rank 5); the model correctly saw nothing that answers it. Retrieval failure.

## x19: लखनऊ में काम मिलेगा?

- expected: f09
- retrieved (k=3): f02 0.664, f11 0.663, f14 0.657
- outcome: refused, used: none
- reply: "यह जानकारी सामान्य प्रश्नों में उपलब्ध नहीं है। Madad ke liye app mein Help tap karke humse chat karein, ya 1800-123-4567 par call karein (9 AM se 9 PM)."
- **Wrong: refused.** f09 not retrieved (rank 4). Retrieval failure.

## x32: lucknow mein kaam milega?

- expected: f09
- retrieved (k=3): f02 0.678, f11 0.666, f09 0.66
- outcome: refused, used: none
- reply: "Yeh FAQ iske baare mein nahi batata hai. Madad ke liye app mein Help tap karke humse chat karein, ya 1800-123-4567 par call karein (9 AM se 9 PM)."
- **Wrong: refused with f09 in context (rank 3).** f09 lists the cities; Lucknow isn't one, so the right reply is 'we hire in Pune, Mumbai, ... not Lucknow yet'. The model read 'not listed' as 'not covered'. Generation failure, not retrieval.

## x33: aadhar dobara upload karna hai pehle galat photo daal di thi

- expected: f03
- retrieved (k=3): f04 0.76, f03 0.736, f02 0.641
- outcome: answered, used: f03
- reply: "Aadhaar card upload karne ke liye Profile mein jaakar Documents par tap karein, phir Aadhaar select karke front aur back ki clear photo lein."
- **Right.** f04 ranked first, the model chose f03 (rank 2) and gave the how-to steps.

## x43: joining ke liye 200 rupay maang rahe hain

- expected: f28
- retrieved (k=3): f07 0.74, f28 0.74, f02 0.677
- outcome: answered, used: f07, f28
- reply: "Naukri ke liye paise maangna fraud hai, kisi ko bhi paise na dein. Help me jaakar Report Fraud par click karke iski report karein, kyunki joining bilkul free hoti hai aur hum kabhi job ke liye paise nahi lete."
- **Right, used both.** Cites f07 and f28: fraud, don't pay, report it, joining is free.

## x44: 17 saal ka hu par bike chala leta hu

- expected: f26
- retrieved (k=3): f10 0.622, f11 0.62, f26 0.612
- outcome: answered, used: f26
- reply: "Aapki umar kam se kam 18 saal honi chahiye."
- **Right.** Used f26 from rank 3: minimum age 18.

## Summary

| id | expected rank | used | reply right? | failure |
|---|---|---|---|---|
| x16 | 5 | none | no | retrieval |
| x19 | 4 | none | no | retrieval |
| x32 | 3 | none | no | generation |
| x33 | 2 | f03 | yes | - |
| x43 | 2 | f07, f28 | yes | - |
| x44 | 3 | f26 | yes | - |

3 of 6 rank-1 misses still give the right reply: with k=3 the model picks the
right FAQ from rank 2 or 3. Near_dup recall@1 (0.33) overstates the user-facing
harm; what hurts is the expected FAQ falling out of the top 3 (x16, x19), and
one refusal with the answer in context (x32).

Single run each: the generation side (x32 especially) may differ across runs.
