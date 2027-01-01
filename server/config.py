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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_DIR = Path.home() / ".kb-gap-plugin"
DEFAULT_STORAGE_ADAPTER = "postgres_pgvector"
IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
VALID_PROVIDERS = ("openai", "ollama")
REQUIRED_COLLECTION_KEYS = ("name", "description", "search_sql", "insert_sql")


def validate_identifier(name: Any, label: str) -> str:
    """Allowlist plain SQL identifiers so config values cannot inject SQL."""
    if not isinstance(name, str) or not IDENTIFIER_RE.fullmatch(name):
        raise ValueError(f"Unsafe {label} in schema.yaml: {name!r}.")
    return name


@dataclass(frozen=True)
class CollectionConfig:
    """One collection from schema.yaml (section 5.2).

    search_sql takes named parameters ``vector`` and ``limit`` and returns
    id, content, source, similarity. insert_sql takes any of ``topic``,
    ``content``, ``source``, ``tax_year``, ``score``, ``added_by``, ``vector``
    and returns the new id as text. Write a literal percent sign as ``%%``.
    """

    name: str
    description: str
    search_sql: str
    insert_sql: str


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


def load_schema_config(schema_path: Path | str | None = None) -> list[CollectionConfig]:
    """Read and validate the collections list from schema.yaml (section 5.2)."""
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
        for key in REQUIRED_COLLECTION_KEYS:
            value = item.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label}: missing or empty required field {key!r}.")
        collection = CollectionConfig(
            name=validate_identifier(name.strip(), f"collection name in {label}"),
            description=item["description"].strip(),
            search_sql=item["search_sql"].strip(),
            insert_sql=item["insert_sql"].strip(),
        )
        if collection.name in seen:
            raise ValueError(f"{label}: duplicate collection name {collection.name!r}.")
        seen.add(collection.name)
        collections.append(collection)
    return collections


settings = load_settings()
