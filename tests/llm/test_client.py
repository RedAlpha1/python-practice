from ai_lab.config import get_settings
from ai_lab.llm import gemini


def make_client(monkeypatch) -> dict:
    """Build the real _client with genai.Client faked out; return its kwargs."""
    seen: dict = {}
    monkeypatch.setattr(gemini.genai, "Client", lambda **kw: seen.update(kw))
    gemini._client.cache_clear()
    try:
        gemini._client()
    finally:
        gemini._client.cache_clear()
    return seen


def test_client_has_a_request_timeout(monkeypatch):
    """Without one a call that never gets a response hangs forever, and retry never
    fires because no error is raised."""
    kwargs = make_client(monkeypatch)

    assert kwargs["http_options"].timeout == 60_000  # SDK takes milliseconds


def test_request_timeout_comes_from_settings(monkeypatch):
    monkeypatch.setenv("REQUEST_TIMEOUT_S", "2.5")
    get_settings.cache_clear()

    assert make_client(monkeypatch)["http_options"].timeout == 2_500
