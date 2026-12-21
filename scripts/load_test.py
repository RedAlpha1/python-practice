"""Task 5 Step 4: latency per stage under load, against a running API.

    uv run uvicorn ai_lab.api:app --port 8000      # in another terminal
    uv run python scripts/load_test.py             # 20 requests at concurrency 1, then 5

Questions are the 30 retrieval-eval queries, whose query embeddings are
already in data/cache/embeddings.jsonl: no embedding calls. Every question
that clears the score threshold still makes one real Gemini generation call
(the free tier allows 15 per minute).

Per-stage numbers come from the Server-Timing header /ask returns; "client"
is the full round trip measured here. p95 is nearest-rank: with 20 requests
it is the 19th fastest, so a single slow request moves it.
"""

import argparse
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import httpx

from ai_lab.config import get_settings
from ai_lab.evals.retrieval import load_queries

# _embed_key / _load_embed_cache are private, but a script that only checks
# "is this text cached?" is the one place that needs them.
from ai_lab.llm.gemini import _embed_key, _load_embed_cache

STAGES = ["embed", "search", "llm", "guard", "total", "client"]
# Cached, and far below the score threshold: refused:low_score, no LLM call.
# Loads the embedding cache in the server before anything is timed.
WARM_UP = "what is the capital of France?"


@dataclass
class Sample:
    status: int
    outcome: str
    timings_ms: dict[str, float] = field(default_factory=dict)


def parse_server_timing(header: str) -> dict[str, float]:
    """'embed;dur=0.4, llm;dur=950.3' -> {"embed": 0.4, "llm": 950.3}."""
    out: dict[str, float] = {}
    for part in filter(None, (p.strip() for p in header.split(","))):
        name, _, params = part.partition(";")
        for param in params.split(";"):
            key, _, value = param.strip().partition("=")
            if key == "dur":
                out[name.strip()] = float(value)
    return out


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank: the smallest value with at least p% of values at or below it."""
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * p // 100))  # ceil without importing math
    return ordered[int(rank) - 1]


def cached_questions() -> list[str]:
    settings = get_settings()
    cache = _load_embed_cache(settings.embed_cache_path)
    return [
        q.query
        for q in load_queries()
        if _embed_key(settings.embed_model, "query", q.query) in cache
    ]


def ask(client: httpx.Client, question: str) -> Sample:
    start = time.perf_counter()
    r = client.post("/ask", json={"question": question})
    client_ms = (time.perf_counter() - start) * 1000
    timings = parse_server_timing(r.headers.get("Server-Timing", ""))
    timings["client"] = round(client_ms, 1)
    outcome = r.json().get("outcome", "") if r.status_code == 200 else ""
    return Sample(r.status_code, outcome or f"http_{r.status_code}", timings)


def run_round(
    client: httpx.Client, questions: list[str], concurrency: int
) -> tuple[list[Sample], float]:
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        samples = list(pool.map(lambda q: ask(client, q), questions))
    return samples, time.perf_counter() - start


def report(samples: list[Sample], wall_s: float, concurrency: int) -> None:
    print(f"\n=== concurrency {concurrency}: {len(samples)} requests in {wall_s:.1f}s")
    print("outcomes:", dict(Counter(s.outcome for s in samples)))
    print(f"{'stage':<8} {'n':>3} {'p50 ms':>9} {'p95 ms':>9} {'max ms':>9}")
    for stage in STAGES:
        values = [s.timings_ms[stage] for s in samples if stage in s.timings_ms]
        if not values:
            continue
        print(
            f"{stage:<8} {len(values):>3} {statistics.median(values):>9.1f} "
            f"{percentile(values, 95):>9.1f} {max(values):>9.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("-n", type=int, default=20, help="requests per round")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 5])
    parser.add_argument(
        "--pause",
        type=float,
        default=65,
        help="seconds between rounds, so each starts with a fresh per-minute quota",
    )
    args = parser.parse_args()

    questions = cached_questions()
    if len(questions) < args.n:
        raise SystemExit(f"only {len(questions)} cached questions, need {args.n}")
    # The same questions in every round, so the rounds differ only in concurrency.
    questions = questions[: args.n]

    with httpx.Client(base_url=args.url, timeout=180) as client:
        client.get("/health").raise_for_status()
        ask(client, WARM_UP)
        for i, concurrency in enumerate(args.concurrency):
            if i:
                print(f"\n(waiting {args.pause:.0f}s for the per-minute quota)")
                time.sleep(args.pause)
            samples, wall_s = run_round(client, questions, concurrency)
            report(samples, wall_s, concurrency)


if __name__ == "__main__":
    main()
