"""Drop and recreate all tables with vector(<EMBEDDING_DIM>) from settings."""

import re
import sys
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from server.config import settings

TABLES = ("run_log", "source_pages", "gap_questions", "kb_entries")


def main() -> None:
    schema = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
    schema = re.sub(r"vector\(\d+\)", f"vector({settings.embedding_dim})", schema)

    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        with conn.cursor() as cur:
            for table in TABLES:
                cur.execute(f"DROP TABLE IF EXISTS {table};")
            cur.execute(schema)

    print(
        f"Reset complete: provider={settings.embedding_provider}, "
        f"embedding_dim={settings.embedding_dim}, "
        f"tables={', '.join(TABLES)}"
    )


if __name__ == "__main__":
    main()
