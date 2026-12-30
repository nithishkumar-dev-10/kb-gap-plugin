"""Postgres + pgvector KnowledgeStore adapter (sections 5.1, 5.2, 5.4).

All SQL for the server lives in this file. The mapped knowledge table and its
columns come from schema.yaml; plugin-owned kb_gap_* tables hold gap questions,
fetched pages, audit logs and pending/rejected entries so unapproved text never
reaches the chatbot. No model calls and no decision rules here: embeddings are
created outside the adapter and passed in.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import psycopg
from pgvector.psycopg import register_vector

from server.config import load_schema_config, settings, validate_identifier
from server.store import EntryInput, GapInput, GapQuestion, KBEntry, RunStep

PLUGIN_TABLES = (
    "kb_gap_entries",
    "kb_gap_questions",
    "kb_gap_source_pages",
    "kb_gap_run_log",
)

PLUGIN_REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "kb_gap_entries": (
        "id", "topic", "content", "source_urls", "evidence", "tax_year",
        "status", "score", "added_by", "notes", "embedding", "knowledge_id", "created_at",
    ),
    "kb_gap_questions": (
        "id", "question", "clean_question", "fallback_reply",
        "status", "reason", "created_at",
    ),
    "kb_gap_source_pages": ("url", "text", "fetched_at"),
    "kb_gap_run_log": (
        "id", "run_id", "gap_id", "step", "result", "detail", "created_at",
    ),
}

_ENTRY_COLUMNS = (
    "id, topic, content, source_urls, evidence, tax_year, status, score, "
    "added_by, notes, created_at"
)
_GAP_COLUMNS = (
    "id, question, clean_question, fallback_reply, status, reason, created_at"
)
_STEP_COLUMNS = "id, run_id, gap_id, step, result, detail, created_at"
_VECTOR_DIM_RE = re.compile(r"^vector\(\s*(\d+)\s*\)$", re.IGNORECASE)


def q(identifier: Any) -> str:
    """Validate and double-quote a SQL identifier from schema.yaml or code."""
    return '"' + validate_identifier(identifier, "SQL identifier") + '"'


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
        topic=row[1],
        content=row[2],
        source_urls=_sources(row[3]),
        evidence=_sources(row[4]),
        tax_year=row[5],
        status=row[6],
        score=float(row[7]) if row[7] is not None else None,
        added_by=row[8],
        notes=row[9],
        created_at=_iso(row[10]),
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
    """DDL for the plugin-owned tables (run only by setup_plugin_tables)."""
    if not isinstance(embedding_dim, int) or embedding_dim <= 0:
        raise ValueError(f"EMBEDDING_DIM must be a positive integer, got {embedding_dim!r}.")
    return [
        "CREATE EXTENSION IF NOT EXISTS vector",
        f"""
        CREATE TABLE IF NOT EXISTS {q('kb_gap_entries')} (
            id BIGSERIAL PRIMARY KEY,
            topic TEXT NOT NULL,
            content TEXT NOT NULL,
            source_urls TEXT[] DEFAULT '{{}}',
            evidence TEXT[] DEFAULT '{{}}',
            tax_year INTEGER,
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('live', 'pending', 'rejected')),
            score REAL,
            added_by TEXT NOT NULL CHECK (added_by IN ('seed', 'auto', 'human')),
            notes TEXT,
            embedding vector({embedding_dim}),
            knowledge_id BIGINT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {q('kb_gap_questions')} (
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
        CREATE TABLE IF NOT EXISTS {q('kb_gap_source_pages')} (
            url TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            fetched_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS {q('kb_gap_run_log')} (
            id BIGSERIAL PRIMARY KEY,
            run_id TEXT NOT NULL,
            gap_id BIGINT,
            step TEXT NOT NULL,
            result TEXT NOT NULL,
            detail TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
    ]


class PostgresPgVectorStore:
    """KnowledgeStore backed by Postgres + pgvector and schema.yaml."""

    def __init__(
        self,
        database_url: str | None = None,
        schema_path: Path | str | None = None,
        embedding_dim: int | None = None,
    ) -> None:
        self.database_url = database_url or settings.database_url
        self.schema_path = Path(schema_path) if schema_path is not None else settings.schema_path
        self.embedding_dim = embedding_dim or settings.embedding_dim
        # Validates exactly one knowledge table at construction; no DB I/O here.
        self.knowledge = load_schema_config(self.schema_path)[0]

    @property
    def table(self) -> str:
        return q(self.knowledge.name)

    @property
    def columns(self) -> dict[str, str]:
        return {key: q(value) for key, value in self.knowledge.columns.items()}

    @property
    def fixed_values(self) -> dict[str, Any]:
        return dict(self.knowledge.fixed_values)

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self.database_url)
        register_vector(conn)
        return conn

    def create_plugin_tables(self) -> list[str]:
        """Explicitly create the plugin-owned tables (never called by check)."""
        with self._connect() as conn:
            for statement in plugin_table_statements(self.embedding_dim):
                conn.execute(statement)
        return list(PLUGIN_TABLES)

    def inspect_schema(self) -> dict[str, Any]:
        """Read-only inspection of the knowledge table and plugin-owned tables."""
        with self._connect() as conn:
            conn.execute("SELECT 1").fetchone()
            vector_installed = bool(
                conn.execute(
                    "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
                ).fetchone()[0]
            )

            def table_info(name: str) -> dict[str, Any]:
                exists = bool(
                    conn.execute(
                        """
                        SELECT EXISTS (
                            SELECT 1 FROM pg_class c
                            JOIN pg_namespace n ON n.oid = c.relnamespace
                            WHERE n.nspname = current_schema() AND c.relname = %s
                        )
                        """,
                        (name,),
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
                        WHERE n.nspname = current_schema()
                          AND c.relname = %s
                          AND a.attnum > 0
                          AND NOT a.attisdropped
                        """,
                        (name,),
                    ).fetchall()
                    columns = {str(row[0]): str(row[1]) for row in rows}
                return {"name": name, "exists": exists, "columns": columns}

            knowledge = table_info(self.knowledge.name)
            knowledge["required_columns"] = sorted(
                set(self.knowledge.columns.values()) | set(self.knowledge.fixed_values.keys())
            )
            knowledge["vector_column"] = self.knowledge.columns["vector"]
            knowledge["vector_columns"] = [self.knowledge.columns["vector"]]

            plugin_tables = {}
            for name in PLUGIN_TABLES:
                info = table_info(name)
                info["required_columns"] = list(PLUGIN_REQUIRED_COLUMNS[name])
                info["vector_columns"] = (
                    ["embedding"] if name == "kb_gap_entries" else []
                )
                plugin_tables[name] = info

            return {
                "vector_installed": vector_installed,
                "expected_dim": self.embedding_dim,
                "schema_file": str(self.schema_path),
                "knowledge": knowledge,
                "plugin_tables": plugin_tables,
            }

    def _knowledge_insert(self, conn: psycopg.Connection, entry: EntryInput) -> int:
        if entry.embedding is None:
            raise ValueError("A live knowledge entry requires an embedding.")
        cols = self.columns
        fixed = self.fixed_values
        skip = {cols["text"], cols["source"], cols["vector"]}
        insert_cols = [cols["text"], cols["source"], cols["vector"]]
        values: list[Any] = [entry.content, list(entry.source_urls), entry.embedding]
        for key, value in fixed.items():
            quoted = q(key)
            if quoted not in skip:
                insert_cols.append(quoted)
                values.append(value)
        # A TEXT[] mapped source column takes a list; a plain TEXT column takes a scalar.
        source_type = conn.execute(
            """
            SELECT format_type(a.atttypid, a.atttypmod)
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = current_schema()
              AND c.relname = %s
              AND a.attname = %s
            """,
            (self.knowledge.name, self.knowledge.columns["source"]),
        ).fetchone()[0]
        if source_type.endswith("[]"):
            values[1] = list(entry.source_urls)
        else:
            values[1] = entry.source_urls[0] if entry.source_urls else None

        columns_sql = ", ".join(insert_cols)
        placeholders = ", ".join(["%s"] * len(insert_cols))
        row = conn.execute(
            f"INSERT INTO {self.table} ({columns_sql}) VALUES ({placeholders}) "
            f"RETURNING {cols['id']}",
            values,
        ).fetchone()
        return int(row[0])

    # --- KnowledgeStore operations -----------------------------------------

    def add_gaps(self, gaps: Sequence[GapInput]) -> list[GapQuestion]:
        if not gaps:
            return []
        created: list[GapQuestion] = []
        with self._connect() as conn:
            for gap in gaps:
                row = conn.execute(
                    f"""
                    INSERT INTO {q('kb_gap_questions')}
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
                SELECT {_GAP_COLUMNS} FROM {q('kb_gap_questions')}
                WHERE status = 'open' ORDER BY id LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [_gap_row(row) for row in rows]

    def mark_gap(self, gap_id: int, status: str, reason: str | None = None) -> None:
        with self._connect() as conn:
            conn.execute(
                f"UPDATE {q('kb_gap_questions')} SET status = %s, reason = %s WHERE id = %s",
                (status, reason, gap_id),
            )

    def save_page(self, url: str, text: str) -> None:
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO {q('kb_gap_source_pages')} (url, text)
                VALUES (%s, %s)
                ON CONFLICT (url) DO UPDATE
                    SET text = EXCLUDED.text, fetched_at = now()
                """,
                (url, text),
            )

    def get_page(self, url: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT text FROM {q('kb_gap_source_pages')} WHERE url = %s", (url,)
            ).fetchone()
        return row[0] if row is not None else None

    def search_similar(
        self,
        embedding: Sequence[float],
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[KBEntry]:
        cols = self.columns
        where = [f"{cols['vector']} IS NOT NULL"]
        params: list[Any] = [embedding]  # SELECT similarity
        for key, value in self.fixed_values.items():
            where.append(f"{q(key)} = %s")
            params.append(value)
        where.append(f"(1 - ({cols['vector']} <=> %s::vector)) >= %s")
        params.extend([embedding, min_similarity, embedding, top_k])
        sql = f"""
            SELECT {cols['id']}, {cols['text']}, {cols['source']},
                   1 - ({cols['vector']} <=> %s::vector) AS similarity
            FROM {self.table}
            WHERE {' AND '.join(where)}
            ORDER BY {cols['vector']} <=> %s::vector
            LIMIT %s
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        status = str(self.fixed_values.get("status", "live"))
        return [
            KBEntry(
                id=int(row[0]),
                topic="",
                content=row[1],
                source_urls=_sources(row[2]),
                status=status,
                similarity=float(row[3]),
            )
            for row in rows
        ]

    def save_entry(self, entry: EntryInput) -> KBEntry:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                INSERT INTO {q('kb_gap_entries')}
                    (topic, content, source_urls, evidence, tax_year, score,
                     status, added_by, notes, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING {_ENTRY_COLUMNS}
                """,
                (
                    entry.topic,
                    entry.content,
                    list(entry.source_urls),
                    list(entry.evidence),
                    entry.tax_year,
                    entry.score,
                    entry.status,
                    entry.added_by or "auto",
                    entry.notes,
                    entry.embedding,
                ),
            ).fetchone()
            plugin_id = int(row[0])
            knowledge_id: int | None = None
            if entry.status == "live":
                knowledge_id = self._knowledge_insert(conn, entry)
                conn.execute(
                    f"UPDATE {q('kb_gap_entries')} SET knowledge_id = %s WHERE id = %s",
                    (knowledge_id, plugin_id),
                )
        return _entry_row(row)

    def list_pending(self, limit: int = 20) -> list[KBEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_ENTRY_COLUMNS} FROM {q('kb_gap_entries')} "
                "WHERE status = 'pending' ORDER BY id LIMIT %s",
                (limit,),
            ).fetchall()
        return [_entry_row(row) for row in rows]

    def review_entry(
        self,
        entry_id: int,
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
        values.append(entry_id)
        with self._connect() as conn:
            current = conn.execute(
                f"SELECT status, knowledge_id, embedding FROM {q('kb_gap_entries')} "
                "WHERE id = %s",
                (entry_id,),
            ).fetchone()
            if current is None or current[0] != "pending":
                raise ValueError(f"Pending entry {entry_id} does not exist.")
            row = conn.execute(
                f"UPDATE {q('kb_gap_entries')} SET {', '.join(assignments)} "
                f"WHERE id = %s AND status = 'pending' RETURNING {_ENTRY_COLUMNS}",
                values,
            ).fetchone()
            if status == "live":
                effective_embedding = embedding if embedding is not None else current[2]
                entry = EntryInput(
                    topic=row[1],
                    content=row[2],
                    source_urls=_sources(row[3]),
                    evidence=_sources(row[4]),
                    tax_year=row[5],
                    score=row[7],
                    status="live",
                    added_by=row[8],
                    notes=row[9],
                    embedding=effective_embedding,
                )
                if current[1] is None:
                    knowledge_id = self._knowledge_insert(conn, entry)
                    conn.execute(
                        f"UPDATE {q('kb_gap_entries')} SET knowledge_id = %s WHERE id = %s",
                        (knowledge_id, entry_id),
                    )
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
                INSERT INTO {q('kb_gap_run_log')} (run_id, gap_id, step, result, detail)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
                """,
                (run_id, gap_id, step, result, detail),
            ).fetchone()
        return int(row[0])

    def get_run(self, run_id: str) -> list[RunStep]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_STEP_COLUMNS} FROM {q('kb_gap_run_log')} "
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
