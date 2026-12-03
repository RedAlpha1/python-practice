"""Task 2: cosine similarity matrix over a few hand-picked texts.

Predictions are in Document/embeddings.md, written before the first run.

    uv run python scripts/embed_similarity.py
"""

import numpy as np

from ai_lab.llm import embed

TEXTS = {
    "en": "I need a job",
    "hi": "mujhe job chahiye",
    "dev": "मुझे नौकरी चाहिए",
    "neg_hi": "mujhe job nahi chahiye",
    "neg_en": "I don't need a job",
    "sal": "salary kitni milegi",
    "weather": "What's the weather in Pune today?",
    "cake": "How do I bake a chocolate cake?",
}

PREDICTED = {
    ("en", "hi"): 0.85,
    ("en", "dev"): 0.85,
    ("hi", "dev"): 0.80,
    ("hi", "neg_hi"): 0.90,
    ("en", "neg_en"): 0.88,
    ("hi", "sal"): 0.70,
    ("en", "weather"): 0.45,
    ("en", "cake"): 0.40,
    ("weather", "cake"): 0.45,
}


def main() -> None:
    names = list(TEXTS)
    m = np.asarray(embed(list(TEXTS.values()), kind="query"))
    m = m / np.linalg.norm(m, axis=1, keepdims=True)
    sim = m @ m.T  # every pair at once: (8, 8)

    print(" " * 8 + "".join(f"{n:>8}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:>8}" + "".join(f"{sim[i, j]:8.3f}" for j in range(len(names))))

    print("\npair               predicted  actual   diff")
    for (a, b), p in PREDICTED.items():
        actual = sim[names.index(a), names.index(b)]
        print(f"{a + ' - ' + b:<18} {p:9.2f} {actual:7.3f} {actual - p:+6.3f}")

    off_diag = sim[~np.eye(len(names), dtype=bool)]
    print(f"\nall pairs: min {off_diag.min():.3f}  max {off_diag.max():.3f}")


if __name__ == "__main__":
    main()
