"""Postgres + pgvector adapter for the mock 4-table schema (section 5.2).

All SQL for the MCP server lives in this file. No model calls and no decision
rules here: embeddings are passed in by the caller.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Sequence

import psycopg
from pgvector.psycopg import register_vector

from server.config import settings
from server.store import EntryInput, GapInput, GapQuestion, KBEntry, RunStep

ENTRY_COLUMNS = (
    "id, topic, content, source_urls, evidence, tax_year, status, score, "
    "added_by, notes, created_at"
)


def _iso(value: Any) -> str | None:
    return value.isoformat() if isinstance(value, datetime) else (None if value is None else str(value))


def _entry_row(row: tuple[Any, ...], similarity: float | None = None) -> KBEntry:
    return KBEntry(
        id=int(row[0]),
        topic=row[1],
        content=row[2],
        source_urls=list(row[3] or ()),
        evidence=list(row[4] or ()),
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


class PostgresPgVectorStore:
    """KnowledgeStore backed by the local Postgres + pgvector database."""

    def __init__(self, database_url: str | None = None) -> None:
        self.database_url = database_url or settings.database_url

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self.database_url)
        register_vector(conn)
        return conn

    def add_gaps(self, gaps: Sequence[GapInput]) -> list[GapQuestion]:
        if not gaps:
            return []
        created: list[GapQuestion] = []
        with self._connect() as conn:
            for gap in gaps:
                row = conn.execute(
                    """
                    INSERT INTO gap_questions (question, clean_question, fallback_reply)
                    VALUES (%s, %s, %s)
                    RETURNING id, question, clean_question, fallback_reply,
                              status, reason, created_at
                    """,
                    (gap.question, gap.clean_question, gap.fallback_reply),
                ).fetchone()
                created.append(_gap_row(row))
        return created

    def list_open_gaps(self, limit: int = 5) -> list[GapQuestion]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, question, clean_question, fallback_reply,
                       status, reason, created_at
                FROM gap_questions
                WHERE status = 'open'
                ORDER BY id
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [_gap_row(row) for row in rows]

    def mark_gap(self, gap_id: int, status: str, reason: str | None = None) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE gap_questions SET status = %s, reason = %s WHERE id = %s",
                (status, reason, gap_id),
            )

    def save_page(self, url: str, text: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO source_pages (url, text)
                VALUES (%s, %s)
                ON CONFLICT (url) DO UPDATE
                    SET text = EXCLUDED.text, fetched_at = now()
                """,
                (url, text),
            )

    def get_page(self, url: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT text FROM source_pages WHERE url = %s", (url,)
            ).fetchone()
        return row[0] if row is not None else None

    def search_similar(
        self,
        embedding: Sequence[float],
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[KBEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {ENTRY_COLUMNS},
                       1 - (embedding <=> %s::vector) AS similarity
                FROM kb_entries
                WHERE status = 'live'
                  AND embedding IS NOT NULL
                  AND 1 - (embedding <=> %s::vector) >= %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (embedding, embedding, min_similarity, embedding, top_k),
            ).fetchall()
        return [_entry_row(row[:11], similarity=1.0 - float(row[11])) for row in rows]

    def save_entry(self, entry: EntryInput) -> KBEntry:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                INSERT INTO kb_entries
                    (topic, content, source_urls, evidence, tax_year, score,
                     status, added_by, notes, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING {ENTRY_COLUMNS}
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
        return _entry_row(row)

    def list_pending(self, limit: int = 20) -> list[KBEntry]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {ENTRY_COLUMNS} FROM kb_entries "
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
            row = conn.execute(
                f"UPDATE kb_entries SET {', '.join(assignments)} "
                f"WHERE id = %s AND status = 'pending' RETURNING {ENTRY_COLUMNS}",
                values,
            ).fetchone()
        if row is None:
            raise ValueError(f"Pending entry {entry_id} does not exist.")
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
                """
                INSERT INTO run_log (run_id, gap_id, step, result, detail)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
                """,
                (run_id, gap_id, step, result, detail),
            ).fetchone()
        return int(row[0])

    def get_run(self, run_id: str) -> list[RunStep]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, run_id, gap_id, step, result, detail, created_at
                FROM run_log
                WHERE run_id = %s
                ORDER BY id
                """,
                (run_id,),
            ).fetchall()
        return [_step_row(row) for row in rows]
