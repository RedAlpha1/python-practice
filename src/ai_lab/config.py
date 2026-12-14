from functools import cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    gemini_api_key: SecretStr
    default_model: str = "gemini-3.5-flash"
    max_tokens: int = 1024
    # Per HTTP request. Without it a call with no response hangs forever and retry
    # never fires. Generous enough for thinking calls; lower it for chat latency.
    request_timeout_s: float = 60.0
    # DeepSeek (OpenAI-compatible API). Optional: only the judge uses it.
    deepseek_api_key: SecretStr | None = None
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    # OpenRouter (OpenAI-compatible, many vendors). Optional: only the judge uses it.
    openrouter_api_key: SecretStr | None = Field(
        default=None,
        # Both spellings: OpenRouter's docs say OPENROUTER_, people write OPEN_ROUTER_.
        validation_alias=AliasChoices("OPENROUTER_API_KEY", "OPEN_ROUTER_API_KEY"),
    )
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    embed_model: str = "gemini-embedding-2"
    # One JSON line per vector. Vectors are never re-fetched, so do not delete it
    # casually: rebuilding a big corpus costs real quota.
    embed_cache_path: Path = Path("data/cache/embeddings.jsonl")
    # Matches docker-compose.yml. SecretStr: it holds a password, so it must not
    # show up in logs or reprs. Override with DATABASE_URL in .env.
    database_url: SecretStr = SecretStr(
        "postgresql://ai_lab:ai_lab@127.0.0.1:5433/ai_lab"
    )


@cache
def get_settings() -> Settings:
    return Settings()  # pyright: ignore[reportCallIssue]
