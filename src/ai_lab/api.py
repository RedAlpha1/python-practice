"""HTTP API around rag.answer(), for the Android app.

Run: uv run uvicorn ai_lab.api:app --reload   (docs at /docs)

Status codes:
- 200 for every content outcome (answered, refused*, fallback:*). The app
  shows `answer` either way; `outcome` says which it was.
- 503 + Retry-After when a dependency is down (RagUnavailable): retry later.
- 422 for invalid input (FastAPI/pydantic, before answer() is called).

Endpoints are plain `def`, not `async def`: answer() blocks on network calls,
and FastAPI runs sync endpoints in a thread pool, so one slow Gemini call
doesn't freeze every other request.
"""

import logging
import math
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import partial
from typing import Annotated, Literal

import psycopg
from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, ConfigDict, StringConstraints

from ai_lab.db import make_pool
from ai_lab.rag import RagResult, RagUnavailable, answer, pooled_search

logger = logging.getLogger(__name__)

# uvicorn configures only its own loggers, so without this every ai_lab log
# line (request ids, rag outcomes, retrieved scores) is dropped. No-op if the
# root logger already has a handler (pytest, a --log-config file).
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
)

MAX_QUESTION_CHARS = 500
# Seconds the app should wait before retrying a 503, when the provider gave no
# hint of its own. Gemini's per-minute quota resets within a minute.
RETRY_AFTER_S = 30
# /health must answer fast even when Postgres is unreachable.
HEALTH_DB_TIMEOUT_S = 2

# Same values as faq.CATEGORIES (a test keeps them equal). A Literal, not a
# runtime check, so /docs and openapi.json list the allowed values: a client
# generator turns them into an enum.
Category = Literal["account", "apply", "documents", "pay", "support", "work"]

Question = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARS
    ),
]


class AskRequest(BaseModel):
    # A typo'd field name ("categry") is a 422, not silently ignored.
    model_config = ConfigDict(extra="forbid")

    question: Question
    category: Category | None = None


class Citation(BaseModel):
    faq_id: str
    question: str  # the FAQ's question, so the app can show "Source: ..."


class AskResponse(BaseModel):
    answerable: bool
    answer: str
    citations: list[Citation]
    outcome: str
    request_id: str


class ErrorResponse(BaseModel):
    detail: str
    request_id: str


# --- dependencies (swapped in tests via app.dependency_overrides) --------------------

AnswerFn = Callable[..., RagResult]
DbCheck = Callable[[], None]


def get_pool(request: Request) -> ConnectionPool:
    """The process's one pool, made by lifespan() at startup."""
    return request.app.state.pool


def get_answer(pool: Annotated[ConnectionPool, Depends(get_pool)]) -> AnswerFn:
    return partial(answer, search_fn=pooled_search(pool))


def get_db_check(pool: Annotated[ConnectionPool, Depends(get_pool)]) -> DbCheck:
    def select_1() -> None:
        # Through the pool, not a fresh connection: it checks the path /ask
        # uses. Short timeout, so a busy pool can't make /health hang.
        with pool.connection(timeout=HEALTH_DB_TIMEOUT_S) as conn:
            conn.execute("SELECT 1")

    return select_1


# --- app -----------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs once per process: before the first request, and at shutdown.

    open() doesn't wait for Postgres, so the service starts even when the DB is
    down; /health and /ask return 503 until it's back. close() at shutdown
    returns every connection, instead of leaving them for Postgres to time out.
    """
    pool = make_pool()
    pool.open()
    app.state.pool = pool
    logger.info(
        "pool open min=%s max=%s timeout=%ss",
        pool.min_size,
        pool.max_size,
        pool.timeout,
    )
    try:
        yield
    finally:
        pool.close()
        logger.info("pool closed")


app = FastAPI(title="ai-lab FAQ assistant", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def request_id_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Every request gets an id: in the response body (for /ask), in the
    X-Request-ID header and in the log line. A user reports it, we grep it."""
    request.state.request_id = uuid.uuid4().hex
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    logger.info(
        "http request_id=%s %s %s status=%s ms=%.0f",
        request.state.request_id,
        request.method,
        request.url.path,
        response.status_code,
        (time.perf_counter() - start) * 1000,
    )
    return response


def _retry_after(e: RagUnavailable) -> int:
    """The provider's own hint (a 429's Retry-After) if it gave one, else ours."""
    hint = getattr(e.__cause__, "retry_after", None)
    return max(1, math.ceil(hint)) if hint else RETRY_AFTER_S


@app.exception_handler(RagUnavailable)
def rag_unavailable_handler(request: Request, e: RagUnavailable) -> JSONResponse:
    request_id = request.state.request_id
    # The cause (hostnames, API messages) goes to the log, never to the client.
    logger.warning("rag unavailable request_id=%s stage=%s: %s", request_id, e.stage, e)
    return JSONResponse(
        status_code=503,
        content=ErrorResponse(
            detail="Service temporarily unavailable, please retry.",
            request_id=request_id,
        ).model_dump(),
        headers={"Retry-After": str(_retry_after(e))},
    )


def _to_response(result: RagResult, request_id: str) -> AskResponse:
    # check_citations guarantees every cited id was retrieved, so the lookup
    # can't miss; .get() keeps a future bug from turning into a 500.
    questions = {s.faq_id: s.question for s in result.sources}
    return AskResponse(
        answerable=result.answer.answerable,
        answer=result.answer.answer,
        citations=[
            Citation(faq_id=c, question=questions.get(c, ""))
            for c in result.answer.citations
        ],
        outcome=result.outcome,
        request_id=request_id,
    )


@app.post(
    "/ask",
    response_model=AskResponse,
    responses={503: {"model": ErrorResponse, "description": "Retry later"}},
)
def ask(
    body: AskRequest,
    request: Request,
    answer_fn: Annotated[AnswerFn, Depends(get_answer)],
) -> AskResponse:
    result = answer_fn(body.question, category=body.category)
    logger.info(
        "ask request_id=%s outcome=%s category=%s",
        request.state.request_id,
        result.outcome,
        body.category,
    )
    return _to_response(result, request.state.request_id)


@app.get("/health")
def health(db_check: Annotated[DbCheck, Depends(get_db_check)]) -> JSONResponse:
    """Liveness of what we own: the database. Gemini is left out on purpose, so
    a quota problem shows up as 503s on /ask, not as the whole service down
    (which would make a load balancer pull every instance)."""
    try:
        db_check()
    except psycopg.Error as e:
        logger.warning("health db check failed: %s", e)
        return JSONResponse(status_code=503, content={"status": "unavailable"})
    return JSONResponse(status_code=200, content={"status": "ok"})
