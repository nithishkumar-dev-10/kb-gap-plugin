"""Load settings from the shell environment and .env (shell wins)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=False)

VALID_PROVIDERS = ("openai", "ollama")
DEFAULT_STORAGE_ADAPTER = "postgres_pgvector"


@dataclass(frozen=True)
class Settings:
    database_url: str
    embedding_provider: str
    embedding_dim: int
    openai_api_key: str
    tavily_api_key: str
    ollama_base_url: str
    storage_adapter: str


def load_settings() -> Settings:
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise ValueError("DATABASE_URL is required (copy .env.example to .env).")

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

    return Settings(
        database_url=database_url,
        embedding_provider=provider,
        embedding_dim=dim,
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/"),
        storage_adapter=storage_adapter,
    )


settings = load_settings()
