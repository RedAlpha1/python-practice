"""Apply the sql/*.sql files DATABASE_URL has not run yet (see schema_migrations).

uv run python scripts/migrate.py
"""

from ai_lab.config import get_settings
from ai_lab.db import apply_migrations

if __name__ == "__main__":
    ran = apply_migrations(get_settings().database_url.get_secret_value())
    for name in ran:
        print(f"applied {name}")
    if not ran:
        print("up to date")
