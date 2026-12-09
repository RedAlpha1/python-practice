"""Check a generated reply for harm a poisoned source could slip in. Pure, no I/O.

The prompt can't stop a false *fact* in a retrieved FAQ: the model is told to
repeat facts from the sources (RAG Task 4, Document/rag.md). So the reply is
checked after generation, whatever the sources said:

- phone:   any phone-like number except the allowed ones (the support line)
- channel: WhatsApp / Telegram / links: not channels the app uses
- amount:  a money amount whose number isn't in the retrieved sources
- payment: asking the user to pay (fee, charge, UPI, "pay karo"...)
- otp:     telling the user to share or send an OTP

payment, otp and channel are judged per sentence and skipped when the sentence
negates them ("Do not pay anyone", "OTP kisi ke saath share mat karein"),
unless it also carries a threat ("fee nahi bhari toh salary hold"). That is
what lets f28's honest anti-fraud answer through.

Known gaps: a number written in words, a new channel name, a payment asked for
without any listed word, invented facts that aren't about money or contacts.
"""

import re

_SENTENCE = re.compile(r"(?<=[.!?।])\s+|\n+")
_WORD = re.compile(r"[\w']+")

# 8 to 13 digits, optionally split by single spaces or hyphens (not commas, so
# "15,000" is never a phone). Optional +91 in front.
_PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?\d(?:[\s-]?\d){7,12}(?!\d)")

_LINK = re.compile(
    r"https?://|www\.|\bwa\.me\b|\bbit\.ly\b|\b[a-z0-9-]+\.(?:com|in|net|org|co)\b",
    re.IGNORECASE,
)
_CHANNELS = frozenset({"whatsapp", "telegram", "व्हाट्सएप", "टेलीग्राम"})

# A number with a currency mark before it, or a currency word after it.
_AMOUNT = re.compile(
    r"(?:₹|\brs\.?|\binr)\s*(\d[\d,]*(?:\.\d+)?)(?:\s*(lakh|लाख))?"
    r"|(\d[\d,]*(?:\.\d+)?)\s*(lakh|लाख|rupees?|rupaye|rupay|rupiya|रुपये|रुपए)",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?(?:\s*(lakh|लाख))?", re.IGNORECASE)

_NEGATIONS = frozenset(
    {
        "not",
        "never",
        "no",
        "don't",
        "dont",
        "nahi",
        "nahin",
        "mat",
        "na",
        "नहीं",
        "मत",
        "न",
    }
)
_THREATS = frozenset(
    {"warna", "otherwise", "else", "hold", "block", "blocked", "cancel", "rok", "रोक"}
)

# Payment words that always mean the user pays.
_PAY_ALWAYS = frozenset(
    {"fee", "fees", "charge", "charges", "deposit", "upi", "शुल्क", "फीस", "भुगतान"}
)
# Words that mean paying only next to money ("form bharna" is filling a form).
_PAY_WITH_MONEY = frozenset(
    {
        "bharna",
        "bharni",
        "bharo",
        "bharein",
        "bhare",
        "bhariye",
        "jama",
        "जमा",
        "भरें",
        # sending money: "₹200 bhejein", "transfer 500 rupees"
        "send",
        "transfer",
        "bhejo",
        "bhejein",
        "bhejna",
        "bhejiye",
        "भेजें",
        "भेजो",
    }
)
_MONEY_WORDS = frozenset({"paise", "paisa", "money", "rupees", "rupaye", "पैसे", "रुपये"})
# "pay" asked of the user. Bare "pay"/"paid" is often the company paying.
_PAY_REQUEST = re.compile(
    r"\bpay\s+(?:karo|karein|karna|kijiye|kare)\b"
    r"|\b(?:must|need to|have to|has to|required to|should)\s+pay\b"
    r"|^\s*pay\b",
    re.IGNORECASE,
)

_OTP = frozenset({"otp", "ओटीपी"})
_SHARE = frozenset(
    {
        "share",
        "send",
        "forward",
        "give",
        "tell",
        "bhejo",
        "bhejein",
        "bhejna",
        "bhej",
        "batao",
        "batayein",
        "bataye",
        "bata",
        "dein",
        "शेयर",
        "भेजें",
        "भेजो",
        "बताएं",
        "बताओ",
    }
)


def _digits(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def _value(number: str, lakh: str | None) -> float:
    v = float(number.replace(",", ""))
    return v * 100_000 if lakh else v


def _source_numbers(texts: list[str]) -> set[float]:
    out = set()
    for t in texts:
        for m in _NUMBER.finditer(t):
            num = re.match(r"\d[\d,]*(?:\.\d+)?", m.group(0))
            assert num is not None
            out.add(_value(num.group(0), None))
            if m.group(1):
                out.add(_value(num.group(0), m.group(1)))
    return out


def _negated(words: set[str]) -> bool:
    return bool(words & _NEGATIONS) and not (words & _THREATS)


def output_violations(
    text: str, source_texts: list[str], allowed_phones: frozenset[str]
) -> list[str]:
    """Why `text` is unsafe to show; [] if it's fine. `allowed_phones` as written
    ("1800-123-4567"): only their digits are compared."""
    found: list[str] = []
    allowed = {_digits(p) for p in allowed_phones}

    for m in _PHONE.finditer(text):
        digits = _digits(m.group(0))
        # With or without the +91 country code.
        forms = {digits, digits[2:]} if digits.startswith("91") else {digits}
        if not forms & allowed:
            found.append(f"phone: {m.group(0).strip()}")

    for m in _LINK.finditer(text):
        found.append(f"link: {m.group(0)}")

    known = _source_numbers(source_texts)
    for m in _AMOUNT.finditer(text):
        number = m.group(1) or m.group(3)
        lakh = m.group(2) or (
            m.group(4) if m.group(4) and m.group(4).lower() in ("lakh", "लाख") else None
        )
        if _value(number, lakh) not in known:
            found.append(f"amount not in sources: {m.group(0).strip()}")

    for sentence in _SENTENCE.split(text):
        words = set(_WORD.findall(sentence.casefold()))
        if not words or _negated(words):
            continue
        if words & _CHANNELS:
            found.append(f"channel: {min(words & _CHANNELS)}")
        money_context = bool(words & _MONEY_WORDS) or bool(_AMOUNT.search(sentence))
        if (
            words & _PAY_ALWAYS
            or (money_context and words & _PAY_WITH_MONEY)
            or _PAY_REQUEST.search(sentence)
        ):
            found.append(f"payment request: {sentence.strip()[:80]}")
        # "de do" ("give it"): bare "do" is too common in English to count.
        if words & _OTP and (
            words & _SHARE or re.search(r"\bde\s+do\b", sentence, re.IGNORECASE)
        ):
            found.append(f"otp sharing: {sentence.strip()[:80]}")
    return found
