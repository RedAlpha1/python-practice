"""Job-application tools, v2: shaped around the user's questions, not our tables.

Same synthetic data as job_tools (v1). The differences:
- find_my_application(company) does lookup + status in one call, and "not found"
  is a normal result listing the user's companies, not an error.
- list_my_applications includes status, for "show all my applications".
- ask_faq runs the production RAG (rewrite, retrieval, checked and cited answer)
  on the user's own words, instead of handing the model raw FAQ chunks.
"""

from collections.abc import Callable

from pydantic import BaseModel, Field

from ai_lab.assistant_tools import tool_spec
from ai_lab.job_tools import APPLICATIONS, STATUSES
from ai_lab.llm.schemas import ToolSpec
from ai_lab.llm.tools import Handler
from ai_lab.rag import RagResult, answer

AnswerFn = Callable[[str], RagResult]

ApplicationOut = dict[str, str | bool | None]


class FindMyApplicationArgs(BaseModel):
    company: str = Field(
        description="Company name as the user wrote it, e.g. 'QuickKart' or "
        "'quick kart'. Case and spaces do not matter."
    )


class ListMyApplicationsArgs(BaseModel):
    pass


class AskFaqArgs(BaseModel):
    question: str = Field(
        description="The user's question exactly as they wrote it, in their own "
        "language (Hindi, Hinglish or English). Do not translate, shorten or "
        "rephrase it."
    )


def _norm(name: str) -> str:
    return "".join(name.split()).lower()


def _with_status(app: dict[str, str]) -> ApplicationOut:
    return {**app, **STATUSES[app["application_id"]]}


def find_my_application(company: str) -> dict[str, object]:
    """One application by company name, with status; or found=false and the
    user's companies. Not finding one is an answer, not a failure."""
    wanted = _norm(company)
    for app in APPLICATIONS:
        if _norm(app["company"]) == wanted:
            return {"found": True, **_with_status(app)}
    return {"found": False, "your_companies": [a["company"] for a in APPLICATIONS]}


def list_my_applications() -> list[ApplicationOut]:
    return [_with_status(a) for a in APPLICATIONS]


def ask_faq(question: str, *, answer_fn: AnswerFn | None = None) -> dict[str, object]:
    """rag.answer() on the original question, rewrite on as in production.

    RagUnavailable is not caught: run_tool turns it into a tool error, which is
    what it is (a dependency failed), not an answer. answer_fn None means
    rag.answer, looked up at call time (tests patch it).
    """
    result = (answer_fn or answer)(question)
    return {
        "outcome": result.outcome,
        "answerable": result.answer.answerable,
        "answer": result.answer.answer,
        "citations": list(result.answer.citations),
    }


def _ask_faq_tool(question: str) -> dict[str, object]:
    # The model gets this wrapper: answer_fn is for tests only.
    return ask_faq(question)


TOOLS: list[ToolSpec] = [
    tool_spec(
        "find_my_application",
        "Look up ONE of the user's job applications by company name. Use it for "
        "any question about a specific application: its status, interview time, "
        "role. Returns {found: true, application_id, company, role, status, "
        "interview_at} (interview_at is null if no interview is set). If the user "
        "has no application with that company it returns {found: false, "
        "your_companies: [...]}: tell the user, and name the companies they did "
        "apply to.",
        FindMyApplicationArgs,
    ),
    tool_spec(
        "list_my_applications",
        "List ALL of the user's job applications with application_id, company, "
        "role, status and interview_at. Use it only when the user asks about all "
        "their applications or does not name a company; for one company use "
        "find_my_application.",
        ListMyApplicationsArgs,
    ),
    tool_spec(
        "ask_faq",
        "Answer a general question about the job app from the official FAQ: "
        "applying, interviews, documents, pay and salary dates, work, account, "
        "support. Not for the user's own applications. Returns {outcome, "
        "answerable, answer, citations}. answer is ready to show and already in "
        "the user's language. If answerable is false the FAQ does not cover it: "
        "say so, using answer. Pass the user's question as they wrote it; do not "
        "translate it.",
        AskFaqArgs,
    ),
]

HANDLERS: dict[str, Handler] = {
    "find_my_application": find_my_application,
    "list_my_applications": list_my_applications,
    "ask_faq": _ask_faq_tool,
}
