from ai_lab import db
from ai_lab.config import get_settings


def test_database_url_defaults_to_docker_compose(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    get_settings.cache_clear()

    url = get_settings().database_url.get_secret_value()

    assert url == "postgresql://ai_lab:ai_lab@127.0.0.1:5433/ai_lab"
    get_settings.cache_clear()


def test_database_url_password_is_hidden_in_repr(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:hunter2@h/d")
    get_settings.cache_clear()

    assert "hunter2" not in repr(get_settings())
    get_settings.cache_clear()


def test_connect_uses_settings_url_and_registers_vector(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@h/d")
    get_settings.cache_clear()
    seen: dict = {}

    def fake_connect(url, connect_timeout=None):
        seen["timeout"] = connect_timeout
        return seen.setdefault("url", url)

    monkeypatch.setattr(db.psycopg, "connect", fake_connect)
    monkeypatch.setattr(
        db, "register_vector", lambda conn: seen.setdefault("reg", conn)
    )

    conn = db.connect()

    assert seen == {"url": "postgresql://u:p@h/d", "reg": conn, "timeout": None}
    db.connect(connect_timeout=2)
    assert seen["timeout"] == 2
    get_settings.cache_clear()
