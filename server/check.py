"""Read-only configuration and database check (sections 5.2, 5.3, 14).

Verifies DB connectivity, pgvector, every collection's connection, table,
columns, vector dimension vs EMBEDDING_DIM and any required column nothing
fills, plus the plugin-owned kb_gap tables. Makes zero writes unless
--write-test is passed (dev only).

Run with: uv run python -m server.check
          uv run python -m server.check --write-test   # dev database only
"""

from __future__ import annotations

import sys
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
        problems.append("pgvector extension is not installed in the main database.")

    print(f"Collections ({len(info['collections'])}):")
    for collection in info["collections"]:
        print(
            f"  - {collection['name']}: {collection['description']} "
            f"[layout=flat, table={collection['table']}, "
            f"env={collection['database_url_env']}]"
        )
        problems.extend(collection["problems"])

    for name, table_info in info["plugin_tables"].items():
        print(f"Plugin table: {table_info['name']}")
        problems.extend(_check_table(f"plugin table {name}", table_info, expected_dim))
    return problems


def run_write_test() -> list[str]:
    """Dev database only: insert/search round-trip per collection, rolled back."""
    print("WARNING: --write-test is for a dev database only (all writes roll back).")
    store = get_store()
    write_test = getattr(store, "write_test", None)
    if write_test is None:
        raise ValueError("The selected storage adapter does not support --write-test.")
    results = write_test()
    for item in results:
        print(f"Wrote and found id={item['id']} in collection {item['collection']!r}; rolled back.")
    return []


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if any(arg not in ("--write-test",) for arg in args):
        print("Usage: python -m server.check [--write-test]")
        raise SystemExit(2)
    try:
        problems = run_check()
        if not problems and "--write-test" in args:
            problems = run_write_test()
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
    if "--write-test" in args:
        print("OK: check and insert/search round-trip passed (rolled back).")
    else:
        print("OK: connection, collections, tables, columns and vector dimension match.")


if __name__ == "__main__":
    main()
