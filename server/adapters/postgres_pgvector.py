"""Postgres + pgvector KnowledgeStore adapter (sections 5.1, 5.2, 5.4).

All SQL for collections lives in schema.yaml (name, description, search_sql,
insert_sql); plugin-owned tables live in the kb_gap schema. No model calls and
no decision rules here: embeddings are created outside the adapter and passed
in. Searches run in read-only transactions and all values are named parameters.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Sequence

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from server.config import CollectionConfig, load_schema_config, settings, validate_identifier
from server.store import EntryInput, GapInput, GapQuestion, KBEntry, RunStep

PLUGIN_SCHEMA = "kb_gap"
PLUGIN_TABLES = ("pending_entries", "gap_questions", "source_pages", "run_log")

PLUGIN_REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "pending_entries": (
        "id", "collection", "topic", "content", "source_urls", "evidence",
        "tax_year", "status", "score", "added_by", "notes", "reason",
        "embedding", "created_at",
    ),
    "gap_questions": (
        "id", "question", "clean_question", "fallback_reply",
        "status", "reason", "created_at",
    ),
    "source_pages": ("url", "text", "fetched_at"),
    "run_log": (
        "id", "run_id", "gap_id", "step", "result", "detail", "created_at",
    ),
}

SEARCH_RESULT_COLUMNS = ("id", "content", "source", "similarity")
INSERT_PARAM_KEYS = ("topic", "content", "source", "tax_year", "score", "added_by", "vector")

_PENDING_COLUMNS = (
    "id, collection, topic, content, source_urls, evidence, tax_year, "
    "status, score, added_by, notes, reason, created_at"
)
_GAP_COLUMNS = (
    "id, question, clean_question, fallback_reply, status, reason, created_at"
)
_STEP_COLUMNS = "id, run_id, gap_id, step, result, detail, created_at"
_VECTOR_DIM_RE = re.compile(r"^vector\(\s*(\d+)\s*\)$", re.IGNORECASE)


def q(identifier: Any) -> str:
    """Validate and double-quote a SQL identifier."""
    return '"' + validate_identifier(identifier, "SQL identifier") + '"'


def plugin_table(name: str) -> str:
    """Qualified name of a plugin-owned table in the kb_gap schema."""
    return f"{q(PLUGIN_SCHEMA)}.{q(name)}"


def _iso(value: Any) -> str | None:
    return (
        value.isoformat()
        if isinstance(value, datetime)
        else (None if value is None else str(value))
    )


def _sources(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]


def _entry_row(row: tuple[Any, ...], similarity: float | None = None) -> KBEntry:
    return KBEntry(
        id=int(row[0]),
        topic=row[2],
        content=row[3],
        source_urls=_sources(row[4]),
        evidence=_sources(row[5]),
        tax_year=row[6],
        status=row[7],
        score=float(row[8]) if row[8] is not None else None,
        added_by=row[9],
        notes=row[10],
        reason=row[11],
        collection=row[1] or None,
        created_at=_iso(row[12]),
        similarity=similarity,
    )


def _gap_row(row: tuple[Any, ...]) -> GapQuestion:
    return GapQuestion(
        id=int(row[0]),
        question=row[1],
        clean_question=row[2],
        fallback_reply=row[3],
        status=row[4],
        reason=row[5],
        created_at=_iso(row[6]),
    )


def _step_row(row: tuple[Any, ...]) -> RunStep:
    return RunStep(
        id=int(row[0]),
        run_id=row[1],
        gap_id=row[2],
        step=row[3],
        result=row[4],
        detail=row[5],
        created_at=_iso(row[6]),
    )


def plugin_table_statements(embedding_dim: int) -> list[str]:
    """DDL for the kb_gap schema only (run only by setup_plugin_tables)."""
    if not isinstance(embedding_dim, int) or embedding_dim <= 0:
        raise ValueError(f"EMBEDDING_DIM must be a positive integer, got {embedding_dim!r}.")
    return [
        "CREATE EXTENSION IF NOT EXISTS vector",
        f"CREATE SCHEMA IF NOT EXISTS {q(PLUGIN_SCHEMA)}",
        f"""
        CREATE TABLE IF NOT EXISTS {plugin_table('pending_entries')} (
            id BIGSERIAL PRIMARY KEY,
            collection TEXT NOT NULL,
            topic TEXT NOT NULL,
            content TEXT NOT NULL,
            source_urls TEXT[] NOT NULL DEFAULT '{{}}',
            evidence TEXT[] NOT NULL DEFAULT '{{}}',
            tax_year INTEGER,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('live', 'pending', 'rejected')),
            score REAL,
            added_by TEXT CHECK (added_by IN ('seed', 'auto', 'human')),
            notes TEXT,
            reason TEXT,
            embedding vector({embedding_dim}),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_pending_entries_status
            ON {plugin_table('pending_entries')} (status)
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {plugin_table('gap_questions')} (
            id BIGSERIAL PRIMARY KEY,
            question TEXT NOT NULL,
            clean_question TEXT,
            fallback_reply TEXT,
            status TEXT NOT NULL DEFAULT 'open'
                CHECK (status IN ('open', 'processed', 'skipped', 'deferred_deadline')),
            reason TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_gap_questions_status
            ON {plugin_table('gap_questions')} (status)
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {plugin_table('source_pages')} (
            url TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            fetched_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {plugin_table('run_log')} (
            id BIGSERIAL PRIMARY KEY,
            run_id TEXT NOT NULL,
            gap_id BIGINT,
            step TEXT NOT NULL,
            result TEXT NOT NULL,
            detail TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
        f"""
        CREATE INDEX IF NOT EXISTS idx_run_log_run_id
            ON {plugin_table('run_log')} (run_id)
        """,
    ]


class PostgresPgVectorStore:
    """KnowledgeStore backed by Postgres + pgvector and schema.yaml collections."""

    def __init__(
        self,
        database_url: str | None = None,
        schema_path: Path | str | None = None,
        embedding_dim: int | None = None,
    ) -> None:
        self.database_url = database_url or settings.database_url
        self.schema_path = Path(schema_path) if schema_path is not None else settings.schema_path
        self.embedding_dim = embedding_dim or settings.embedding_dim
        # Validates schema.yaml at construction; no DB I/O here.
        self.collections: dict[str, CollectionConfig] = {
            item.name: item for item in load_schema_config(self.schema_path)
        }

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self.database_url)
        register_vector(conn)
        return conn

    @contextmanager
    def _readonly(self) -> Iterator[psycopg.Connection]:
        with self._connect() as conn:
            with conn.transaction():
                conn.execute("SET TRANSACTION READ ONLY")
                yield conn

    def _collection(self, name: str | None) -> CollectionConfig:
        if name is None:
            if len(self.collections) == 1:
                return next(iter(self.collections.values()))
            raise ValueError(
                "A collection name is required when schema.yaml has multiple collections."
            )
        try:
            return self.collections[name]
        except KeyError as exc:
            raise ValueError(
                f"Collection {name!r} is not in schema.yaml. "
                f"Available: {', '.join(sorted(self.collections))}."
            ) from exc

    def list_collections(self) -> list[CollectionConfig]:
        return list(self.collections.values())

    def create_plugin_tables(self) -> list[str]:
        """Explicitly create only the kb_gap tables (never touches collections)."""
        with self._connect() as conn:
            for statement in plugin_table_statements(self.embedding_dim):
                conn.execute(statement)
        return [f"{PLUGIN_SCHEMA}.{name}" for name in PLUGIN_TABLES]

    def _table_info(self, conn: psycopg.Connection, schema: str, name: str) -> dict[str, Any]:
        exists = bool(
            conn.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE n.nspname = %s AND c.relname = %s
                )
                """,
                (schema, name),
            ).fetchone()[0]
        )
        columns: dict[str, str] = {}
        if exists:
            rows = conn.execute(
                """
                SELECT a.attname, format_type(a.atttypid, a.atttypmod)
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = %s
                  AND c.relname = %s
                  AND a.attnum > 0
                  AND NOT a.attisdropped
                """,
                (schema, name),
            ).fetchall()
            columns = {str(row[0]): str(row[1]) for row in rows}
        return {"name": f"{schema}.{name}", "exists": exists, "columns": columns}

    def inspect_schema(self) -> dict[str, Any]:
        """Read-only check: connection, every search_sql, columns and vector dim."""
        zero = Vector([0.0] * self.embedding_dim)
        with self._readonly() as conn:
            vector_installed = bool(
                conn.execute(
                    "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
                ).fetchone()[0]
            )
            collections: list[dict[str, Any]] = []
            for collection in self.collections.values():
                info: dict[str, Any] = {
                    "name": collection.name,
                    "description": collection.description,
                    "problems": [],
                }
                try:
                    cur = conn.execute(
                        collection.search_sql, {"vector": zero, "limit": 1}
                    )
                    columns = tuple(desc.name for desc in (cur.description or ()))
                    cur.fetchall()
                    if columns[: len(SEARCH_RESULT_COLUMNS)] != SEARCH_RESULT_COLUMNS:
                        info["problems"].append(
                            f"collection {collection.name!r}: search_sql must return "
                            f"{', '.join(SEARCH_RESULT_COLUMNS)}; got {', '.join(columns) or 'no columns'}."
                        )
                except Exception as exc:
                    info["problems"].append(
                        f"collection {collection.name!r}: search_sql failed: {exc}"
                    )
                collections.append(info)

            plugin_tables: dict[str, Any] = {}
            for name in PLUGIN_TABLES:
                info = self._table_info(conn, PLUGIN_SCHEMA, name)
                info["required_columns"] = list(PLUGIN_REQUIRED_COLUMNS[name])
                info["vector_columns"] = ["embedding"] if name == "pending_entries" else []
                plugin_tables[name] = info

            return {
                "vector_installed": vector_installed,
                "expected_dim": self.embedding_dim,
                "schema_file": str(self.schema_path),
                "collections": collections,
                "plugin_tables": plugin_tables,
            }

    def write_test(self) -> list[dict[str, Any]]:
        """Run every insert_sql and confirm search_sql finds the row, then roll back.

        Dev database only. Nothing is committed.
        """
        vector = Vector([0.0] * self.embedding_dim)
        results: list[dict[str, Any]] = []
        with self._connect() as conn:
            with conn.transaction():
                for collection in self.collections.values():
                    params = {
                        "topic": "KB GAP WRITE TEST (rolled back)",
                        "content": "KB GAP WRITE TEST (rolled back)",
                        "source": "https://www.irs.gov/forms-pubs/about-form-1099-nec",
                        "tax_year": None,
                        "score": 0.95,
                        "added_by": "auto",
                        "vector": vector,
                    }
                    row = conn.execute(collection.insert_sql, params).fetchone()
                    if row is None:
                        raise ValueError(
                            f"collection {collection.name!r}: insert_sql returned no id."
                        )
                    new_id = str(row[0])
                    found = conn.execute(
                        collection.search_sql, {"vector": vector, "limit": 10}
                    ).fetchall()
                    ids = [str(item[0]) for item in found]
                    if new_id not in ids:
                        raise ValueError(
                            f"collection {collection.name!r}: search_sql did not find "
                            f"the inserted id {new_id!r}."
                        )
                    results.append({"collection": collection.name, "id": new_id})
                # psycopg3 forbids explicit rollback() inside a Transaction
                # context; Rollback tells it to roll back cleanly.
                raise psycopg.Rollback()
        return results

    def search_similar(
        self,
        embedding: Sequence[float],
        top_k: int = 5,
        min_similarity: float = 0.0,
        collection: str | None = None,
    ) -> list[KBEntry]:
        """Search one collection or all collections; duplicate checks search all."""
        vector = Vector(list(embedding))
        selected = (
            [self._collection(collection)]
            if collection is not None
            else list(self.collections.values())
        )
        matches: list[KBEntry] = []
        with self._readonly() as conn:
            for item in selected:
                try:
                    rows = conn.execute(
                        item.search_sql, {"vector": vector, "limit": int(top_k)}
                    ).fetchall()
                except Exception as exc:
                    raise ValueError(f"Collection {item.name!r}: search_sql failed: {exc}") from exc
                # search_sql returns id, content, source, similarity.
                for row in rows:
                    similarity = float(row[3])
                    if similarity < min_similarity:
                        continue
                    matches.append(
                        KBEntry(
                            id=str(row[0]),
                            topic="",
                            content=str(row[1]),
                            source_urls=_sources(row[2]),
                            status="live",
                            collection=item.name,
                            similarity=similarity,
                        )
                    )
        matches.sort(key=lambda entry: entry.similarity or 0.0, reverse=True)
        return matches[:top_k]

    def _knowledge_insert(self, conn: psycopg.Connection, entry: EntryInput) -> str:
        if entry.embedding is None:
            raise ValueError("A live knowledge entry requires an embedding.")
        collection = self._collection(entry.collection)
        params = {
            "topic": entry.topic,
            "content": entry.content,
            "source": entry.source_urls[0] if entry.source_urls else None,
            "tax_year": entry.tax_year,
            "score": entry.score,
            "added_by": entry.added_by or "auto",
            "vector": Vector(list(entry.embedding)),
        }
        row = conn.execute(collection.insert_sql, params).fetchone()
        if row is None:
            raise ValueError(f"Collection {collection.name!r}: insert_sql returned no id.")
        return str(row[0])

    # --- KnowledgeStore operations -----------------------------------------

    def add_gaps(self, gaps: Sequence[GapInput]) -> list[GapQuestion]:
        if not gaps:
            return []
        created: list[GapQuestion] = []
        with self._connect() as conn:
            for gap in gaps:
                row = conn.execute(
                    f"""
                    INSERT INTO {plugin_table('gap_questions')}
                        (question, clean_question, fallback_reply)
                    VALUES (%s, %s, %s)
                    RETURNING {_GAP_COLUMNS}
                    """,
                    (gap.question, gap.clean_question, gap.fallback_reply),
                ).fetchone()
                created.append(_gap_row(row))
        return created

    def list_open_gaps(self, limit: int = 5) -> list[GapQuestion]:
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_GAP_COLUMNS} FROM {plugin_table('gap_questions')}
                WHERE status = 'open' ORDER BY id LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [_gap_row(row) for row in rows]

    def mark_gap(self, gap_id: int, status: str, reason: str | None = None) -> None:
        with self._connect() as conn:
            conn.execute(
                f"UPDATE {plugin_table('gap_questions')} SET status = %s, reason = %s "
                "WHERE id = %s",
                (status, reason, gap_id),
            )

    def save_page(self, url: str, text: str) -> None:
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO {plugin_table('source_pages')} (url, text)
                VALUES (%s, %s)
                ON CONFLICT (url) DO UPDATE
                    SET text = EXCLUDED.text, fetched_at = now()
                """,
                (url, text),
            )

    def get_page(self, url: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT text FROM {plugin_table('source_pages')} WHERE url = %s", (url,)
            ).fetchone()
        return row[0] if row is not None else None

    def save_entry(self, entry: EntryInput) -> KBEntry:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                INSERT INTO {plugin_table('pending_entries')}
                    (collection, topic, content, source_urls, evidence, tax_year,
                     status, score, added_by, notes, reason, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING {_PENDING_COLUMNS}
                """,
                (
                    entry.collection or "",
                    entry.topic,
                    entry.content,
                    list(entry.source_urls),
                    list(entry.evidence),
                    entry.tax_year,
                    entry.status,
                    entry.score,
                    entry.added_by or "auto",
                    entry.notes,
                    entry.reason,
                    entry.embedding,
                ),
            ).fetchone()
            saved = _entry_row(row)
            if entry.status == "live":
                # §5.2: insert_sql returns the live id as text, matching search_sql.
                saved = replace(saved, id=self._knowledge_insert(conn, entry))
            return saved

    def list_pending(self, limit: int = 20) -> list[KBEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_PENDING_COLUMNS} FROM {plugin_table('pending_entries')} "
                "WHERE status = 'pending' ORDER BY id LIMIT %s",
                (limit,),
            ).fetchall()
        return [_entry_row(row) for row in rows]

    def review_entry(
        self,
        entry_id: int | str,
        status: str,
        added_by: str | None = None,
        notes: str | None = None,
        embedding: Sequence[float] | None = None,
    ) -> KBEntry:
        assignments = ["status = %s"]
        values: list[Any] = [status]
        if added_by is not None:
            assignments.append("added_by = %s")
            values.append(added_by)
        if notes is not None:
            assignments.append("notes = %s")
            values.append(notes)
        if embedding is not None:
            assignments.append("embedding = %s")
            values.append(embedding)
        values.append(int(entry_id))
        with self._connect() as conn:
            current = conn.execute(
                f"SELECT status, collection, embedding FROM {plugin_table('pending_entries')} "
                "WHERE id = %s",
                (int(entry_id),),
            ).fetchone()
            if current is None or current[0] != "pending":
                raise ValueError(f"Pending entry {entry_id} does not exist.")
            row = conn.execute(
                f"UPDATE {plugin_table('pending_entries')} SET {', '.join(assignments)} "
                f"WHERE id = %s AND status = 'pending' RETURNING {_PENDING_COLUMNS}",
                values,
            ).fetchone()
            if status == "live":
                effective_embedding = embedding if embedding is not None else current[2]
                entry = EntryInput(
                    topic=row[2],
                    content=row[3],
                    source_urls=_sources(row[4]),
                    evidence=_sources(row[5]),
                    tax_year=row[6],
                    score=float(row[8]) if row[8] is not None else None,
                    status="live",
                    added_by=row[9],
                    notes=row[10],
                    reason=row[11],
                    collection=row[1] or None,
                    embedding=effective_embedding,
                )
                self._knowledge_insert(conn, entry)
        return _entry_row(row)

    def log_step(
        self,
        run_id: str,
        step: str,
        result: str,
        detail: str = "",
        gap_id: int | None = None,
    ) -> int:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                INSERT INTO {plugin_table('run_log')} (run_id, gap_id, step, result, detail)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
                """,
                (run_id, gap_id, step, result, detail),
            ).fetchone()
        return int(row[0])

    def get_run(self, run_id: str) -> list[RunStep]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_STEP_COLUMNS} FROM {plugin_table('run_log')} "
                "WHERE run_id = %s ORDER BY id",
                (run_id,),
            ).fetchall()
        return [_step_row(row) for row in rows]


def vector_dimension(format_type: str | None) -> int | None:
    """Return the dimension from format_type() output such as 'vector(768)'."""
    if not format_type:
        return None
    match = _VECTOR_DIM_RE.fullmatch(format_type.strip())
    return int(match.group(1)) if match else None
