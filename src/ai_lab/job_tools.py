"""Tools for a job-application assistant: the user's applications and the FAQ.

Applications are synthetic, in-memory data: enough to watch the agent loop pick
tools, chain them and recover from errors. search_faq reads the real FAQ table.
"""

from collections.abc import Callable

from pydantic import BaseModel, Field

from ai_lab.assistant_tools import tool_spec
from ai_lab.db import connect
from ai_lab.llm import embed
from ai_lab.llm.schemas import ToolSpec
from ai_lab.llm.tools import Handler
from ai_lab.pg_search import PgHit, search_pg

FAQ_TOP_K = 3

# One fake user's applications. Status lives apart from the list on purpose: to
# answer "what happened with QuickKart?" the model must chain two tools.
APPLICATIONS: list[dict[str, str]] = [
    {"application_id": "A17", "company": "QuickKart", "role": "Delivery partner"},
    {"application_id": "A21", "company": "FreshBox", "role": "Picker"},
]
STATUSES: dict[str, dict[str, str | None]] = {
    "A17": {"status": "shortlisted", "interview_at": "2026-12-23 11:00"},
    "A21": {"status": "applied", "interview_at": None},
}

EmbedFn = Callable[[str], list[float]]
SearchFn = Callable[[list[float], int], list[PgHit]]


class ListMyApplicationsArgs(BaseModel):
    pass


class GetApplicationStatusArgs(BaseModel):
    application_id: str = Field(
        description="Application id from list_my_applications, e.g. A17"
    )


class SearchFaqArgs(BaseModel):
    query: str = Field(
        description="A short search query in English, e.g. 'salary payment date'. "
        "Translate Hindi or Hinglish questions to English first."
    )


def list_my_applications() -> list[dict[str, str]]:
    """The user's applications: id, company and role. No status: see below."""
    return [dict(a) for a in APPLICATIONS]  # copies: a caller can't edit our data


def get_application_status(application_id: str) -> dict[str, str | None]:
    if application_id not in STATUSES:
        raise ValueError(
            f"no application with id {application_id!r}. "
            "Call list_my_applications to get the user's application ids."
        )
    return {"application_id": application_id, **STATUSES[application_id]}


def _embed_query(text: str) -> list[float]:
    return embed([text], kind="query")[0]


def _search_db(vec: list[float], k: int) -> list[PgHit]:
    """One new connection per call: fine for a script, not for the API."""
    with connect() as conn:
        return search_pg(conn, vec, k=k)


def search_faq(
    query: str,
    *,
    embed_fn: EmbedFn = _embed_query,
    search_fn: SearchFn = _search_db,
) -> list[dict[str, str]]:
    """Top FAQ chunks for `query` by vector search. No rewrite, no answer(): the
    model reads the chunks and writes the reply itself."""
    if not query.strip():
        raise ValueError("query must not be empty")
    hits = search_fn(embed_fn(query), FAQ_TOP_K)
    return [{"faq_id": h.faq_id, "content": h.content} for h in hits]


def _search_faq_tool(query: str) -> list[dict[str, str]]:
    # The model gets this wrapper: embed_fn and search_fn are for tests only.
    return search_faq(query)


TOOLS: list[ToolSpec] = [
    tool_spec(
        "list_my_applications",
        "List the user's job applications: application id, company and role. "
        "Does not include status.",
        ListMyApplicationsArgs,
    ),
    tool_spec(
        "get_application_status",
        "Get the status of one application, and its interview time if one is set.",
        GetApplicationStatusArgs,
    ),
    tool_spec(
        "search_faq",
        "Search the help FAQ: applying, interviews, documents, pay, work, account, "
        "support. "
        f"Returns the top {FAQ_TOP_K} FAQ passages with their faq_id.",
        SearchFaqArgs,
    ),
]

HANDLERS: dict[str, Handler] = {
    "list_my_applications": list_my_applications,
    "get_application_status": get_application_status,
    "search_faq": _search_faq_tool,
}
