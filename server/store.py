"""KnowledgeStore Protocol, plain record types, and adapter selection.

The MCP server, rules, skills and agents use only this interface. All storage
details (table names and SQL) live inside server/adapters/ and schema.yaml.
Adapters never call models or apply the decision rules: embeddings are created
outside them and passed in.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Protocol, Sequence, runtime_checkable

from server.config import settings

# Add one line here when a new database adapter is introduced (section 14).
ADAPTERS: dict[str, str] = {
    "postgres_pgvector": "server.adapters.postgres_pgvector:PostgresPgVectorStore",
}


@dataclass(frozen=True)
class GapInput:
    question: str
    clean_question: str | None = None
    fallback_reply: str | None = None


@dataclass(frozen=True)
class GapQuestion:
    id: int
    question: str
    clean_question: str | None
    fallback_reply: str | None
    status: str
    reason: str | None = None
    created_at: str | None = None


@dataclass(frozen=True)
class EntryInput:
    topic: str
    content: str
    source_urls: Sequence[str] = field(default_factory=tuple)
    evidence: Sequence[str] = field(default_factory=tuple)
    tax_year: int | None = None
    score: float | None = None
    status: str = "pending"
    added_by: str | None = None
    notes: str | None = None
    reason: str | None = None
    collection: str | None = None
    embedding: Sequence[float] | None = None


@dataclass(frozen=True)
class KBEntry:
    id: str | int
    topic: str
    content: str
    source_urls: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    tax_year: int | None = None
    status: str = "pending"
    score: float | None = None
    added_by: str | None = None
    notes: str | None = None
    reason: str | None = None
    collection: str | None = None
    created_at: str | None = None
    similarity: float | None = None


@dataclass(frozen=True)
class RunStep:
    id: int
    run_id: str
    gap_id: int | None
    step: str
    result: str
    detail: str | None = None
    created_at: str | None = None


@runtime_checkable
class KnowledgeStore(Protocol):
    """Every storage operation the server is allowed to use."""

    def add_gaps(self, gaps: Sequence[GapInput]) -> list[GapQuestion]: ...

    def list_open_gaps(self, limit: int = 5) -> list[GapQuestion]: ...

    def mark_gap(self, gap_id: int, status: str, reason: str | None = None) -> None: ...

    def save_page(self, url: str, text: str) -> None: ...

    def get_page(self, url: str) -> str | None: ...

    def search_similar(
        self,
        embedding: Sequence[float],
        top_k: int = 5,
        min_similarity: float = 0.0,
        collection: str | None = None,
    ) -> list[KBEntry]: ...

    def save_entry(self, entry: EntryInput) -> KBEntry: ...

    def list_pending(self, limit: int = 20) -> list[KBEntry]: ...

    def review_entry(
        self,
        entry_id: int | str,
        status: str,
        added_by: str | None = None,
        notes: str | None = None,
        embedding: Sequence[float] | None = None,
    ) -> KBEntry: ...

    def log_step(
        self,
        run_id: str,
        step: str,
        result: str,
        detail: str = "",
        gap_id: int | None = None,
    ) -> int: ...

    def get_run(self, run_id: str) -> list[RunStep]: ...


def get_store(adapter_name: str | None = None) -> KnowledgeStore:
    """Return the store selected by STORAGE_ADAPTER (or an explicit override)."""
    name = (adapter_name or settings.storage_adapter).strip().lower()
    target = ADAPTERS.get(name)
    if target is None:
        raise ValueError(
            f"Unknown STORAGE_ADAPTER {name!r}. Available: {', '.join(sorted(ADAPTERS))}."
        )
    module_name, class_name = target.split(":", 1)
    adapter_class = getattr(importlib.import_module(module_name), class_name)
    return adapter_class()
