"""Apply sql/*.sql to DATABASE_URL. Every file is idempotent, so rerunning is safe.

uv run python scripts/migrate.py
"""

from ai_lab.config import get_settings
from ai_lab.db import apply_migrations

if __name__ == "__main__":
    for name in apply_migrations(get_settings().database_url.get_secret_value()):
        print(f"applied {name}")
