"""Settings and schema.yaml loading.

.env and schema.yaml live in KB_CONFIG_DIR (default ~/.kb-gap-plugin/), outside
the plugin, so the same code works on every machine (section 5.3). Shell
environment variables always win over .env. For local development this module
also falls back to the repo's .env and schema.example.yaml when the config
folder has none; no machine-specific path is hardcoded.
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
REQUIRED_COLUMN_KEYS = ("id", "text", "vector", "source")


def validate_identifier(name: Any, label: str) -> str:
    """Allowlist plain SQL identifiers so schema.yaml cannot inject SQL."""
    if not isinstance(name, str) or not IDENTIFIER_RE.fullmatch(name):
        raise ValueError(f"Unsafe {label} in schema.yaml: {name!r}.")
    return name


@dataclass(frozen=True)
class KnowledgeTableMap:
    """One mapped knowledge table from schema.yaml (section 5.2)."""

    name: str
    columns: dict[str, str]
    fixed_values: dict[str, Any] = field(default_factory=dict)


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


VALID_PROVIDERS = ("openai", "ollama")


def load_schema_config(schema_path: Path | str | None = None) -> list[KnowledgeTableMap]:
    """Read and validate knowledge_tables from schema.yaml.

    Exactly one knowledge table is supported now (section 5.2); zero or several
    raise a clear error instead of guessing.
    """
    path = Path(schema_path) if schema_path is not None else settings.schema_path
    if not path.is_file():
        raise FileNotFoundError(
            f"schema.yaml not found at {path}; copy schema.example.yaml into "
            f"{settings.config_dir} and edit the table and column names."
        )

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: top level of schema.yaml must be a mapping.")
    tables = raw.get("knowledge_tables")
    if not isinstance(tables, list):
        raise ValueError(f"{path}: knowledge_tables must be a list.")
    if len(tables) != 1:
        raise ValueError(
            f"{path}: knowledge_tables must contain exactly 1 item for now "
            f"(got {len(tables)}). Multi-table layouts need adapter changes (section 5.2)."
        )

    item = tables[0]
    if not isinstance(item, dict):
        raise ValueError(f"{path}: each knowledge_tables item must be a mapping.")

    name = validate_identifier(item.get("name"), "table name")
    raw_columns = item.get("columns")
    if isinstance(raw_columns, dict):
        columns = {
            key: validate_identifier(raw_columns.get(key), f"column {key}")
            for key in REQUIRED_COLUMN_KEYS
        }
    elif isinstance(raw_columns, list) and len(raw_columns) == len(REQUIRED_COLUMN_KEYS):
        columns = {
            key: validate_identifier(value, f"column {key}")
            for key, value in zip(REQUIRED_COLUMN_KEYS, raw_columns)
        }
    else:
        raise ValueError(
            f"{path}: columns must be a mapping with {', '.join(REQUIRED_COLUMN_KEYS)} "
            "or a list in that order."
        )

    raw_fixed = item.get("fixed_values", {})
    if raw_fixed is None:
        raw_fixed = {}
    if not isinstance(raw_fixed, dict):
        raise ValueError(f"{path}: fixed_values must be a mapping.")
    fixed_values = {
        validate_identifier(key, "fixed_values column"): value
        for key, value in raw_fixed.items()
    }
    for key, value in fixed_values.items():
        if isinstance(value, (dict, list)):
            raise ValueError(f"{path}: fixed_values[{key!r}] must be a scalar.")

    return [KnowledgeTableMap(name=name, columns=columns, fixed_values=fixed_values)]


settings = load_settings()
