"""Plain test doubles for the Gemini client. No pytest magic: import and use."""

from types import SimpleNamespace

from google.genai import types


def error_body(code: int, status: str, details: list[dict] | None = None) -> dict:
    """The JSON body Gemini sends with an error response."""
    return {
        "error": {
            "code": code,
            "message": "nope",
            "status": status,
            "details": details or [],
        }
    }


def chunk(text=None, usage=None, finish=None) -> SimpleNamespace:
    """One streamed chunk. Thinking chunks have no text; the last has the finish."""
    candidates = [SimpleNamespace(finish_reason=finish)] if finish else None
    return SimpleNamespace(text=text, usage_metadata=usage, candidates=candidates)


class FailingModels:
    """generate_content always raises `error`."""

    def __init__(self, error: Exception):
        self.error = error

    def generate_content(self, **_kwargs):
        raise self.error


class StreamingModels:
    """generate_content_stream yields the chunks, then raises `error` if given."""

    def __init__(self, chunks, error: Exception | None = None):
        self.chunks = chunks
        self.error = error

    def generate_content_stream(self, **_kwargs):
        yield from self.chunks
        if self.error:
            raise self.error


class RecordingModels:
    """generate_content returns `response` (or raises `error`) and records its kwargs."""

    def __init__(
        self, response: types.GenerateContentResponse | None = None, error=None
    ):
        self.response = response
        self.error = error
        self.kwargs: dict = {}

    def generate_content(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.response


def fake_response(
    parts: list[types.Part], finish=types.FinishReason.STOP
) -> types.GenerateContentResponse:
    """A one-candidate model response with fixed usage numbers (11 in, 4 out, 3 think)."""
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=parts), finish_reason=finish
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=11, candidates_token_count=4, thoughts_token_count=3
        ),
    )


class EmbeddingModels:
    """embed_content returns one fake vector per Content and records every call.

    The vector is [len(text), call number], so a test can tell a fresh vector from
    a cached one. Errors in `errors` are raised one per call before succeeding.
    """

    def __init__(self, *errors: Exception):
        self.errors = list(errors)
        self.calls: list[dict] = []

    def embed_content(self, *, model, contents, config=None):
        if self.errors:
            raise self.errors.pop(0)
        self.calls.append({"model": model, "contents": contents, "config": config})
        texts = [c.parts[0].text for c in contents]
        n = float(len(self.calls))
        return types.EmbedContentResponse(
            embeddings=[
                types.ContentEmbedding(values=[float(len(t)), n]) for t in texts
            ]
        )

    def texts(self, call: int = -1) -> list[str]:
        """The texts that went to the API in one call (default: the last one)."""
        return [c.parts[0].text for c in self.calls[call]["contents"]]
