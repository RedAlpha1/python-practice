# API (RAG Task 5)

`src/ai_lab/api.py`: `POST /ask` and `GET /health` around `rag.answer()`.
Run with `uv run uvicorn ai_lab.api:app --reload`. Docs are at `/docs`.

## Sync vs async endpoints

`answer()` is synchronous: it blocks its thread while it waits on Gemini and
Postgres. That decides how the endpoint is declared:

- **`def ask(...)`** (what `api.py` uses): FastAPI runs it on a worker
  thread from a pool (anyio, 40 threads by default). The event loop, the one
  thread that accepts connections and runs every `async def`, stays free.
- **`async def ask(...)` calling `answer()`**: the endpoint runs **on** the
  event loop. While `answer()` waits, the loop can do nothing else, so every
  request from every user waits, `/health` included.

Android analogy: the event loop is the main thread. A blocking call inside
`async def` is a network call on the main thread, and the whole app freezes
(on Android that's an ANR). A `def` endpoint is like
`withContext(Dispatchers.IO)`: the blocking work moves to a thread pool, and
that pool has a cap too (IO's is 64 threads, anyio's is 40).

### Measured (one-off experiment, 2026-12-10)

A throwaway FastAPI app on a real uvicorn server (the script was not kept).
Each slow request blocks for 1 s with `time.sleep`, the way `answer()` waits
on Gemini. N requests are sent at once with `httpx.AsyncClient`, and meanwhile an instant `GET /ping` stands in
for "every other user". Same numbers on 3 runs:

| endpoint | n | wall time | worst `/ping` |
|---|---|---|---|
| `def` + blocking call | 10 | 1.02 s | 1 ms |
| **`async def` + blocking call** | 10 | **10.06 s** | **10,002 ms** |
| `async def` + `await run_in_threadpool(blocking)` | 10 | 1.02 s | 3 ms |
| `async def` + `await asyncio.sleep` (real async I/O) | 10 | 1.01 s | 1 ms |
| `def` + blocking call | 80 | 2.11 s | 2 ms |
| `async def` + real async I/O | 80 | 1.53 s | 214–287 ms |

- **The bug:** `async def` around blocking code ran the 10 requests one
  after another (10 s instead of 1 s). A ping that should take 1 ms waited
  10 s. A health probe would time out and the load balancer would mark the
  instance dead.
- **`def` with 80 requests took 2 s:** 40 threads, so the requests ran in
  two waves of 40. That is the thread pool's limit, and the reason
  `max_size=10` connections is enough: a request holds a connection only
  for the search.
- **Real async I/O** has no thread cap: 80 requests finished in about one
  wait. The extra 0.5 s and the slower pings in that row were not
  investigated. A likely cause is opening 80 connections at once with the
  client and server on the same machine.

Why this is a bug, what a fully async version needs, and the interview
answer: `Document/rag.md`, "Task 5, Step 3".

## Connection pool

One `psycopg_pool.ConnectionPool` per process. FastAPI's `lifespan` creates it
at startup and closes it at shutdown. `/ask` and `/health` borrow from it.
`answer()` gets the pool through its `search_fn` parameter
(`rag.pooled_search(pool)`), so `rag.py` never needs to know about the pool.

Android analogy: the pool is like one `OkHttpClient` per app, which reuses
its connections. One `OkHttpClient` per request would redo the handshake
every time.

### Settings (`db.py`)

| setting | value | why |
|---|---|---|
| `min_size` | 2 | Kept open while idle, so the first requests after a quiet spell skip the TCP + auth handshake (~20 ms locally, more over a network). Two, not one, so a single slow query doesn't make the next request open a new connection. |
| `max_size` | 10 | A request holds a connection only for the vector search (a few ms). It gives it back **before** the Gemini call, which takes ~1 s. 40 concurrent requests (uvicorn's thread pool size) need far fewer than 40 connections. The limit that matters: workers × max_size must stay under Postgres's `max_connections` (100 by default). 10 leaves room for a few workers, migrations and psql. |
| `timeout` | 5 s | How long a request waits for a free connection. When every connection has been busy for 5 s, something is wrong (Postgres down, a stuck query), and a quick 503 + `Retry-After` serves the app better than a hung request. The library default (30 s) is longer than a user will wait on a spinner. |
| `connect_timeout` | 5 s | For each new connection. Without it, a host that silently drops packets blocks a pool worker forever. |
| `check` | `check_connection` | A ping when a connection is handed out. After a Postgres restart, the dead connections are replaced instead of failing one request each. It costs one round trip per request, which is small next to the ~1 s Gemini call. |
| `open=False`, then `open()` without waiting | | The service starts even when Postgres is down. `/health` reports 503 until the DB is back, so nothing crash-loops. |
| `/health` timeout | 2 s | Shorter than `/ask`'s, so a load balancer's health probe gets an answer quickly. |

### Checked against a live server (2026-12-10)

| step | result |
|---|---|
| normal `/health`, `/ask` | 200, 200 (`/ask` answered, f05) |
| `docker compose stop db` | `/health` 503 in 2.0 s; `/ask` 503 with `retry-after: 30` in 5.0 s (`PoolTimeout`) |
| `docker compose start db` | both 200 again; the pool reconnected on its own |
| Ctrl+C | `pool closed` in the log |

**Trade-off:** with Postgres down, `/ask` now fails after the full 5 s pool
timeout. With a new connection per request it failed in ~30 ms on
"connection refused". The pool can't tell "the DB is down" from "all
connections are busy", so it waits. A circuit breaker would fix that (see
below).

### `PoolTimeout`

`psycopg_pool.PoolTimeout` subclasses `psycopg.OperationalError` (checked
with psycopg-pool 3.3.4), so `except psycopg.Error` in `answer()` already
caught it. It is now named explicitly anyway, and
`test_infrastructure_failures_raise_rag_unavailable[pool-exhausted]` plus
`tests/test_pool.py` pin it: if a library update changes the class
hierarchy, the tests fail instead of a 500 reaching the app.

### Vs production

- **Size from measurements, not reasoning.** Production would size the pool
  from load-test numbers (connection wait time, `pool.get_stats()`) and
  export those stats as metrics.
- **PgBouncer** in front of Postgres when there are many instances, so their
  pools share one set of server connections.
- **A circuit breaker:** after N failures in a row, fail at once for a few
  seconds, instead of every request waiting the 5 s timeout.
- **`max_waiting`:** a cap on the queue for connections, so an overload
  fails fast instead of piling up behind the timeout.
- **Async:** an `AsyncConnectionPool` with `async def` endpoints, instead
  of threads, once the LLM client is async too.
