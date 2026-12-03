"""Is Postgres up, is pgvector installed, does the table look right, do vectors
round-trip from NumPy? Writes nothing: the test row is rolled back.

    docker compose up -d
    uv run python scripts/db_check.py
"""

import numpy as np
from pgvector import HalfVector

from ai_lab.config import get_settings
from ai_lab.db import connect

DIMS = 3072


def main() -> None:
    with connect() as conn:
        server = conn.execute("SHOW server_version").fetchone()
        ext = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
        print(
            f"postgres {server[0] if server else '?'}, "
            f"pgvector {ext[0] if ext else 'NOT INSTALLED'}"
        )

        print("\nfaq_chunks columns:")
        for name, type_, nullable in conn.execute(
            """SELECT column_name, format_type(atttypid, atttypmod), is_nullable
               FROM information_schema.columns c
               JOIN pg_attribute a ON a.attrelid = 'faq_chunks'::regclass
                                  AND a.attname = c.column_name
               WHERE c.table_name = 'faq_chunks' ORDER BY c.ordinal_position"""
        ):
            print(f"  {name:<11} {type_:<26} {'null ok' if nullable == 'YES' else ''}")

        # Round trip inside a transaction that is never committed.
        rng = np.random.default_rng(0)
        vec = rng.standard_normal(DIMS).astype(np.float32)
        vec /= np.linalg.norm(vec)
        with conn.transaction(force_rollback=True):
            row = conn.execute(
                """INSERT INTO faq_chunks (faq_id, content, model, dims, embedding)
                   VALUES (%s, %s, %s, %s, %s) RETURNING embedding""",
                (
                    "test",
                    "round trip",
                    get_settings().embed_model,
                    DIMS,
                    HalfVector(vec),
                ),
            ).fetchone()
            assert row is not None
            back = row[0].to_numpy()
            err = float(np.abs(back - vec).max())
            print(
                f"\nround trip: {type(row[0]).__name__} of {len(back)} dims, "
                f"max error {err:.1e} (16-bit floats)"
            )

            try:
                with conn.transaction():
                    conn.execute(
                        """INSERT INTO faq_chunks (faq_id, content, model, dims,
                           embedding) VALUES ('bad', 'x', 'm', 768, %s)""",
                        (HalfVector(np.zeros(768, dtype=np.float32)),),
                    )
                print("768-dim insert: ACCEPTED (should have failed)")
            except Exception as e:  # noqa: BLE001 - we print whatever Postgres says
                print(f"768-dim insert rejected: {type(e).__name__}")

        count = conn.execute("SELECT count(*) FROM faq_chunks").fetchone()
        print(f"rows after check: {count[0] if count else '?'} (nothing written)")


if __name__ == "__main__":
    main()
