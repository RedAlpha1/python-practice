# Phase 8: the agent loop, observed

Raw traces of `run_with_tools()` (unchanged) with the job-application tools in
`src/ai_lab/job_tools.py`. Produced by:

    uv run python scripts/agent_trace.py --out docs/phase8-agent-loop.md

- Date: 2026-12-22
- Model: gemini-3.5-flash-lite (DEFAULT_MODEL from .env), default thinking settings, `max_steps=5`
- Tools: `list_my_applications`, `get_application_status`, `search_faq` (top 3, vector search over `faq_chunks`, no rewrite)
- Data: synthetic. A17 QuickKart / Delivery partner (shortlisted, interview 2026-12-23 11:00); A21 FreshBox / Picker (applied)
- Cost: paid-tier price for the tokens; the free-tier bill is 0

System prompt:

> You are the assistant in a job-application app for gig workers. Use the tools
> for every fact about the user's applications and about company policy (pay,
> documents, interviews and so on). Never guess: if the tools do not give the
> answer, say you don't know. Reply in the user's language: Hindi, Hinglish or
> English, as they wrote.

Tool results longer than 600 characters are cut in the trace (the model saw them whole).

## Traces

```text
Qa: Hi
  round 1: in=344 out=31 think=0 latency=1245ms finish=stop cost=$0.000181
    text: 'Hi! Main aapki kya madad kar sakta hoon? Aap apni job applications, status, ya kisi policy/FAQ ke baare mein pooch sakte hain.'
  final: 'Hi! Main aapki kya madad kar sakta hoon? Aap apni job applications, status, ya kisi policy/FAQ ke baare mein pooch sakte hain.'
  total: rounds=1 tokens=375 (in=344 out=31 think=0) cost=$0.000181
```

```text
Qb: Salary kab aati hai?
  round 1: in=349 out=19 think=0 latency=1047ms finish=stop cost=$0.000152
    call: search_faq({"query": "salary payment schedule cycle"})
    result search_faq: [{"faq_id": "f05", "content": "When is the salary paid?\nSalary is paid on the 7th of every month for the previous month's work."}, {"faq_id": "f06", "content": "How much salary does a delivery job pay?\nDelivery partners earn between 15,000 and 25,000 rupees a month, depending on city and number of orders."}, {"faq_id": "f30", "content": "Do I get holidays or leave?\nYou can take up to 4 days off a month. Mark your leave in the app a day before."}]
  round 2: in=521 out=26 think=0 latency=476ms finish=stop cost=$0.000221
    text: "Salary हर महीने की **7 तारीख** को पिछले महीने के काम (previous month's work) के लिए दी जाती है।"
  final: "Salary हर महीने की **7 तारीख** को पिछले महीने के काम (previous month's work) के लिए दी जाती है।"
  total: rounds=2 tokens=915 (in=870 out=45 think=0) cost=$0.000373
```

```text
Qc: QuickKart wali job ka kya hua?
  round 1: in=351 out=12 think=0 latency=4461ms finish=stop cost=$0.000135
    call: list_my_applications({})
    result list_my_applications: [{"application_id": "A17", "company": "QuickKart", "role": "Delivery partner"}, {"application_id": "A21", "company": "FreshBox", "role": "Picker"}]
  round 2: in=423 out=22 think=0 latency=3381ms finish=stop cost=$0.000182
    call: get_application_status({"application_id": "A17"})
    result get_application_status: {"application_id": "A17", "status": "shortlisted", "interview_at": "2026-12-23 11:00"}
  round 3: in=497 out=51 think=0 latency=3750ms finish=stop cost=$0.000277
    text: 'QuickKart (Delivery partner) wali application ke liye aapko **shortlist** kar liya gaya hai! \n\nAapka interview **23 December 2026 ko subah 11:00 baje** scheduled hai.'
  final: 'QuickKart (Delivery partner) wali application ke liye aapko **shortlist** kar liya gaya hai! \n\nAapka interview **23 December 2026 ko subah 11:00 baje** scheduled hai.'
  total: rounds=3 tokens=1356 (in=1271 out=85 think=0) cost=$0.000594
```

```text
Qd: QuickKart ka interview kab hai, aur kaun se documents chahiye?
  round 1: in=356 out=31 think=0 latency=4388ms finish=stop cost=$0.000184
    call: list_my_applications({})
    call: search_faq({"query": "documents required for interview"})
    result list_my_applications: [{"application_id": "A17", "company": "QuickKart", "role": "Delivery partner"}, {"application_id": "A21", "company": "FreshBox", "role": "Picker"}]
    result search_faq: [{"faq_id": "f02", "content": "Which documents do I need?\nYou need an Aadhaar card, a PAN card and a bank passbook or cancelled cheque. Delivery jobs also need a driving licence."}, {"faq_id": "f13", "content": "How does the interview work?\nMost interviews are a 10 minute phone call. Some warehouse jobs have a short in-person visit."}, {"faq_id": "f11", "content": "Is a driving licence required?\nOnly for delivery jobs that use a two-wheeler. Other jobs do not need a licence."}]
  round 2: in=590 out=22 think=0 latency=596ms finish=stop cost=$0.000232
    call: get_application_status({"application_id": "A17"})
    result get_application_status: {"application_id": "A17", "status": "shortlisted", "interview_at": "2026-12-23 11:00"}
  round 3: in=664 out=72 think=0 latency=624ms finish=stop cost=$0.000379
    text: 'QuickKart (Delivery partner) ka interview **23 December 2026 ko subah 11:00 baje** hai.\n\nInterview ke liye aapko yeh documents chahiye honge:\n* Aadhaar card\n* PAN card\n* Bank passbook ya cancelled cheque\n* Driving licence (delivery job ke liye required hai)'
  final: 'QuickKart (Delivery partner) ka interview **23 December 2026 ko subah 11:00 baje** hai.\n\nInterview ke liye aapko yeh documents chahiye honge:\n* Aadhaar card\n* PAN card\n* Bank passbook ya cancelled cheque\n* Driving licence (delivery job ke liye required hai)'
  total: rounds=3 tokens=1735 (in=1610 out=125 think=0) cost=$0.000795
```

```text
Qe: Meri SpeedyBox application ka status kya hai?
  round 1: in=352 out=12 think=0 latency=629ms finish=stop cost=$0.000136
    call: list_my_applications({})
    result list_my_applications: [{"application_id": "A17", "company": "QuickKart", "role": "Delivery partner"}, {"application_id": "A21", "company": "FreshBox", "role": "Picker"}]
  round 2: in=424 out=12 think=0 latency=733ms finish=stop cost=$0.000157
    call: list_my_applications({})
    result list_my_applications: [{"application_id": "A17", "company": "QuickKart", "role": "Delivery partner"}, {"application_id": "A21", "company": "FreshBox", "role": "Picker"}]
  round 3: in=496 out=42 think=0 latency=789ms finish=stop cost=$0.000254
    text: 'Aapki applications ki list mein SpeedyBox company nahi hai. Mere paas sirf QuickKart aur FreshBox applications ka data hai. \n\nKya aap kisi aur application ya company ki baat kar rahe hain?'
  final: 'Aapki applications ki list mein SpeedyBox company nahi hai. Mere paas sirf QuickKart aur FreshBox applications ka data hai. \n\nKya aap kisi aur application ya company ki baat kar rahe hain?'
  total: rounds=3 tokens=1338 (in=1272 out=66 think=0) cost=$0.000547
```

## Block 1 fixes

`run_with_tools()` now refuses to run an identical call twice (same name and
args, as JSON with sorted keys) and returns a "repeated call" error in its place;
`max_repeats=2`. When `max_steps` is reached or more than `max_repeats` repeats
happen, it makes one more model call with no tools, after a synthetic
instruction that is sent to the model but kept out of the returned history.
`ToolRunResult` has `stop_reason` ("answered" | "max_steps" | "repeats") and
`repeats`.

Manual check before building the forced final call (same model, question c): one
round with tools gave `list_my_applications({})`; then `generate_turn(history, [])`
with the function call, its result and the instruction in the history.
Result: **`tools=[]` accepted** (finish_reason=stop, text, no tool calls), so the
loop calls `generate(history, [])` and `generate_turn` needed no new keyword.
`FunctionCallingConfig(mode="NONE")` was not used.

Run on 2026-12-22, gemini-3.5-flash-lite:

    uv run python scripts/agent_trace.py e --out docs/phase8-agent-loop.md
    uv run python scripts/agent_trace.py c --max-steps 2 --out docs/phase8-agent-loop.md

```text
Qe: Meri SpeedyBox application ka status kya hai?
  round 1: in=352 out=12 think=0 latency=974ms finish=stop cost=$0.000136
    call: list_my_applications({})
    result list_my_applications: [{"application_id": "A17", "company": "QuickKart", "role": "Delivery partner"}, {"application_id": "A21", "company": "FreshBox", "role": "Picker"}]
  round 2: in=424 out=13 think=0 latency=1608ms finish=stop cost=$0.000160
    call: list_my_applications({})
    error  list_my_applications: repeated call: list_my_applications({}) was already run in round 1; its result is above. Use it, try something different, or answer.
  round 3: in=483 out=79 think=0 latency=1964ms finish=stop cost=$0.000342
    text: 'Aapke list mein **QuickKart** (Delivery partner, ID: A17) aur **FreshBox** (Picker, ID: A21) applications hain, lekin **SpeedyBox** naam se koi application nahi hai. \n\nKya aap kisi aur naam ya ID (jaise A17 ya A21) ke baare mein janna chahte hain?'
  final: 'Aapke list mein **QuickKart** (Delivery partner, ID: A17) aur **FreshBox** (Picker, ID: A21) applications hain, lekin **SpeedyBox** naam se koi application nahi hai. \n\nKya aap kisi aur naam ya ID (jaise A17 ya A21) ke baare mein janna chahte hain?'
  stop_reason=answered repeats=1
  total: rounds=3 tokens=1363 (in=1259 out=104 think=0) cost=$0.000638
```

```text
Qc: QuickKart wali job ka kya hua?
  round 1: in=351 out=12 think=0 latency=1123ms finish=stop cost=$0.000135
    call: list_my_applications({})
    result list_my_applications: [{"application_id": "A17", "company": "QuickKart", "role": "Delivery partner"}, {"application_id": "A21", "company": "FreshBox", "role": "Picker"}]
  round 2: in=423 out=22 think=0 latency=1370ms finish=stop cost=$0.000182
    call: get_application_status({"application_id": "A17"})
    result get_application_status: {"application_id": "A17", "status": "shortlisted", "interview_at": "2026-12-23 11:00"}
  round 3 [forced final, no tools]: in=264 out=51 think=0 latency=6983ms finish=stop cost=$0.000207
    text: 'QuickKart (Delivery partner) wali job ke liye aapka application **shortlisted** ho gaya hai! \n\nAapka interview **23 December 2026 ko subah 11:00 baje** scheduled hai.'
  final: 'QuickKart (Delivery partner) wali job ke liye aapka application **shortlisted** ho gaya hai! \n\nAapka interview **23 December 2026 ko subah 11:00 baje** scheduled hai.'
  stop_reason=max_steps repeats=0
  total: rounds=3 tokens=1123 (in=1038 out=85 think=0) cost=$0.000524
```
