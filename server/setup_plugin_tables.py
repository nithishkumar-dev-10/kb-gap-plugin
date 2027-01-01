"""Create the plugin-owned tables once (writes DDL; never called by check).

Run with: uv run python -m server.setup_plugin_tables
"""

from __future__ import annotations

from server.store import get_store


def main() -> None:
    store = get_store()
    create = getattr(store, "create_plugin_tables", None)
    if create is None:
        raise ValueError("The selected storage adapter has no plugin table setup.")
    tables = create()
    print(f"Plugin tables ready: {', '.join(tables)}")


if __name__ == "__main__":
    main()
