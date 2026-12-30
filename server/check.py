"""Read-only configuration and database check (section 5.3, 14).

Verifies DB connectivity, pgvector, table existence, required columns and
vector dimension against EMBEDDING_DIM. Makes zero writes.

Run with: uv run python -m server.check
"""

from __future__ import annotations

from typing import Any

from server.adapters.postgres_pgvector import vector_dimension
from server.config import settings
from server.store import get_store


def _check_table(label: str, info: dict[str, Any], expected_dim: int) -> list[str]:
    problems: list[str] = []
    if not info["exists"]:
        return [f"{label}: table {info['name']!r} does not exist."]

    columns = info["columns"]
    missing = [name for name in info["required_columns"] if name not in columns]
    if missing:
        problems.append(f"{label}: missing column(s): {', '.join(missing)}.")

    for name in info.get("vector_columns", []):
        if name not in columns:
            continue
        actual_dim = vector_dimension(columns[name])
        if actual_dim != expected_dim:
            problems.append(
                f"{label}.{name}: expected vector({expected_dim}) "
                f"(EMBEDDING_DIM), found {columns[name]!r}."
            )
    return problems


def run_check() -> list[str]:
    """Return a list of problems; empty means everything passed."""
    print(f"Config folder: {settings.config_dir}")
    print(f"Schema file:   {settings.schema_path}")
    print(f"Embedding:     {settings.embedding_provider}, dim={settings.embedding_dim}")

    store = get_store()
    inspect = getattr(store, "inspect_schema", None)
    if inspect is None:
        raise ValueError("The selected storage adapter does not support read-only checks.")

    info = inspect()
    expected_dim = info["expected_dim"]
    problems: list[str] = []
    if not info["vector_installed"]:
        problems.append("pgvector extension is not installed in this database.")

    print(f"Knowledge table: {info['knowledge']['name']}")
    problems.extend(_check_table("knowledge table", info["knowledge"], expected_dim))
    for name, table_info in info["plugin_tables"].items():
        print(f"Plugin table:    {name}")
        problems.extend(_check_table(f"plugin table {name}", table_info, expected_dim))
    return problems


def main() -> None:
    try:
        problems = run_check()
    except Exception as exc:
        print(f"FAIL: could not connect or inspect database: {exc}")
        raise SystemExit(1) from exc
    if problems:
        print("FAIL:")
        for problem in problems:
            print(f"  - {problem}")
        print(
            "Hint: create the plugin-owned tables with "
            "`uv run python -m server.setup_plugin_tables`, check "
            "KB_CONFIG_DIR/schema.yaml, and check EMBEDDING_DIM (section 15)."
        )
        raise SystemExit(1)
    print("OK: connection, tables, columns and vector dimension match.")


if __name__ == "__main__":
    main()
