"""Settings and structured schema.yaml loading (sections 5.2, 5.3).

.env and schema.yaml live in KB_CONFIG_DIR (default ~/.kb-gap-plugin/), outside
the plugin, so the same code works on every machine. Shell environment
variables always win over .env. For local development this module also falls
back to the repo's .env and schema.example.yaml when the config folder has
none; no machine-specific path is hardcoded.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_DIR = Path.home() / ".kb-gap-plugin"
DEFAULT_STORAGE_ADAPTER = "postgres_pgvector"
IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
VALID_PROVIDERS = ("openai", "ollama")
REQUIRED_COLLECTION_KEYS = ("name", "description", "layout", "table")
REQUIRED_FLAT_COLUMNS = ("id", "text", "vector", "source")
OPTIONAL_VALUE_FIELDS = (
    "topic", "content", "source", "tax_year", "score", "added_by", "notes", "reason",
)


def validate_identifier(name: Any, label: str) -> str:
    """Allowlist plain SQL identifiers so config values cannot inject SQL."""
    if not isinstance(name, str) or not IDENTIFIER_RE.fullmatch(name):
        raise ValueError(f"Unsafe {label} in schema.yaml: {name!r}.")
    return name


@dataclass(frozen=True)
class CollectionConfig:
    """One flat collection from schema.yaml (section 5.2).

    ``columns`` maps the logical fields id, text, vector and source to physical
    column names. ``fixed_values`` are set on every insert and used as the
    search filter. ``optional_columns`` maps extra physical columns to
    EntryInput field names. The adapter builds all SQL from these fields.
    """

    name: str
    description: str
    layout: str
    table: str
    columns: dict[str, str]
    fixed_values: dict[str, Any] = field(default_factory=dict)
    optional_columns: dict[str, str] = field(default_factory=dict)
    database_url_env: str = "DATABASE_URL"

    def database_url(self) -> str:
        """Resolve this collection's connection from its configured env var."""
        url = os.getenv(self.database_url_env, "").strip()
        if not url:
            raise ValueError(
                f"Collection {self.name!r}: {self.database_url_env} is not set "
                "in .env (see section 5.2)."
            )
        return url


@dataclass(frozen=True)
class Settings:
    database_url: str
    embedding_provider: str
    embedding_dim: int
    openai_api_key: str
    tavily_api_key: str
    ollama_base_url: str
    storage_adapter: str
    config_dir: Path
    schema_path: Path


def load_settings() -> Settings:
    config_dir = Path(
        os.getenv("KB_CONFIG_DIR", str(DEFAULT_CONFIG_DIR))
    ).expanduser()
    # Config folder wins; repo-root .env is a convenience fallback for local dev.
    load_dotenv(config_dir / ".env", override=False)
    load_dotenv(ROOT / ".env", override=False)

    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise ValueError("DATABASE_URL is required (copy .env.example to your config folder).")

    provider = os.getenv("EMBEDDING_PROVIDER", "openai").strip().lower()
    if provider not in VALID_PROVIDERS:
        raise ValueError(
            f"EMBEDDING_PROVIDER must be one of {VALID_PROVIDERS}, got {provider!r}."
        )

    raw_dim = os.getenv("EMBEDDING_DIM", "1536").strip()
    try:
        dim = int(raw_dim)
    except ValueError as exc:
        raise ValueError(f"EMBEDDING_DIM must be a positive integer, got {raw_dim!r}.") from exc
    if dim <= 0:
        raise ValueError(f"EMBEDDING_DIM must be a positive integer, got {dim}.")

    storage_adapter = os.getenv("STORAGE_ADAPTER", DEFAULT_STORAGE_ADAPTER).strip().lower()
    if not storage_adapter:
        raise ValueError("STORAGE_ADAPTER must not be empty.")

    schema_path = config_dir / "schema.yaml"
    if not schema_path.is_file():
        schema_path = ROOT / "schema.example.yaml"

    return Settings(
        database_url=database_url,
        embedding_provider=provider,
        embedding_dim=dim,
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/"),
        storage_adapter=storage_adapter,
        config_dir=config_dir,
        schema_path=schema_path,
    )


def _parse_mapping(value: Any, label: str, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label}: {field_name!r} must be a mapping.")
    return value


def load_schema_config(schema_path: Path | str | None = None) -> list[CollectionConfig]:
    """Read and validate the structured collections list from schema.yaml."""
    path = Path(schema_path) if schema_path is not None else settings.schema_path
    if not path.is_file():
        raise FileNotFoundError(
            f"schema.yaml not found at {path}; copy schema.example.yaml into "
            f"{settings.config_dir} and edit it for your collections."
        )

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level of schema.yaml must be a mapping.")
    items = raw.get("collections")
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: 'collections' must be a non-empty list.")

    collections: list[CollectionConfig] = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        label = f"{path}: collections[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{label} must be a mapping.")
        name = item.get("name")
        if isinstance(name, str) and name.strip():
            label = f"{path}: collection {name.strip()!r}"
        layout = item.get("layout")
        layout = layout.strip() if isinstance(layout, str) else ""
        if "documents" in item or "chunks" in item or layout == "documents_chunks":
            raise ValueError(
                f"{label}: layout 'documents_chunks' is Phase 3B and is not supported "
                "yet; use 'flat'."
            )
        if layout and layout != "flat":
            raise ValueError(
                f"{label}: unsupported layout {layout!r}; only 'flat' is supported "
                "in Phase 3A."
            )

        for key in REQUIRED_COLLECTION_KEYS:
            value = item.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label}: missing or empty required field {key!r}.")
        if "columns" not in item:
            raise ValueError(f"{label}: missing or empty required field 'columns'.")

        if "search_sql" in item or "insert_sql" in item:
            raise ValueError(
                f"{label}: 'search_sql' and 'insert_sql' are no longer used; "
                "describe the table and columns instead (section 5.2)."
            )

        table = validate_identifier(item["table"].strip(), f"table in {label}")
        raw_columns = _parse_mapping(item["columns"], label, "columns")
        missing_columns = [key for key in REQUIRED_FLAT_COLUMNS if key not in raw_columns]
        if missing_columns:
            raise ValueError(
                f"{label}: columns must define {', '.join(REQUIRED_FLAT_COLUMNS)}; "
                f"missing {', '.join(missing_columns)}."
            )
        unknown_columns = [key for key in raw_columns if key not in REQUIRED_FLAT_COLUMNS]
        if unknown_columns:
            raise ValueError(
                f"{label}: unknown logical column(s) {', '.join(map(str, unknown_columns))}; "
                f"allowed: {', '.join(REQUIRED_FLAT_COLUMNS)}."
            )
        columns = {
            key: validate_identifier(value, f"column {key!r} in {label}")
            for key, value in raw_columns.items()
        }
        if len(set(columns.values())) != len(columns):
            raise ValueError(f"{label}: mapped physical column names must be distinct.")

        raw_fixed = _parse_mapping(item.get("fixed_values", {}), label, "fixed_values")
        fixed_values: dict[str, Any] = {}
        for key, value in raw_fixed.items():
            column = validate_identifier(key, f"fixed_values column in {label}")
            if value is None or isinstance(value, (dict, list)):
                raise ValueError(
                    f"{label}: fixed_values[{column!r}] must be a scalar value."
                )
            fixed_values[column] = value

        raw_optional = _parse_mapping(item.get("optional_columns", {}), label, "optional_columns")
        optional_columns: dict[str, str] = {}
        for key, value in raw_optional.items():
            column = validate_identifier(key, f"optional_columns column in {label}")
            if not isinstance(value, str) or value.strip() not in OPTIONAL_VALUE_FIELDS:
                raise ValueError(
                    f"{label}: optional_columns[{column!r}] must name one of "
                    f"{', '.join(OPTIONAL_VALUE_FIELDS)}."
                )
            optional_columns[column] = value.strip()

        db_env = item.get("database_url_env", "DATABASE_URL")
        if not isinstance(db_env, str) or not db_env.strip():
            raise ValueError(f"{label}: 'database_url_env' must not be empty.")
        database_url_env = validate_identifier(db_env.strip(), "database_url_env in " + label)

        collection = CollectionConfig(
            name=validate_identifier(name.strip(), f"collection name in {label}"),
            description=item["description"].strip(),
            layout=layout,
            table=table,
            columns=columns,
            fixed_values=fixed_values,
            optional_columns=optional_columns,
            database_url_env=database_url_env,
        )
        if collection.name in seen:
            raise ValueError(f"{label}: duplicate collection name {collection.name!r}.")
        seen.add(collection.name)
        collections.append(collection)
    return collections


settings = load_settings()
