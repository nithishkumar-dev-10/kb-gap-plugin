"""Parameterized Postgres + pgvector helpers for the MCP server."""

from __future__ import annotations

from typing import Any

import psycopg
from pgvector.psycopg import register_vector

from server.config import settings
from server.embeddings import embed_text

ENTRY_COLUMNS = (
    "id, topic, content, source_urls, evidence, tax_year, status, score, "
    "added_by, notes, created_at"
)


def connect() -> psycopg.Connection:
    """Open a connection with pgvector support registered."""
    conn = psycopg.connect(settings.database_url)
    register_vector(conn)
    return conn


def _iso(value: Any) -> str | None:
    return value.isoformat() if value is not None else None


def _entry_row(row: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "id": row[0],
        "topic": row[1],
        "content": row[2],
        "source_urls": list(row[3] or ()),
        "evidence": list(row[4] or ()),
        "tax_year": row[5],
        "status": row[6],
        "score": float(row[7]) if row[7] is not None else None,
        "added_by": row[8],
        "notes": row[9],
        "created_at": _iso(row[10]),
    }


def search_kb(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Return the closest live entries by cosine similarity (1 - distance)."""
    vector = embed_text(query)
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT id, topic, content, source_urls, evidence, tax_year, status,
                   score, added_by, notes, created_at,
                   embedding <=> %s::vector AS distance
            FROM kb_entries
            WHERE status = 'live' AND embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (vector, vector, top_k),
        ).fetchall()
    return [
        {
            **_entry_row(row[:11]),
            "distance": float(row[11]),
            "similarity": 1.0 - float(row[11]),
        }
        for row in rows
    ]


def find_nearest_live_similarity(embedding: list[float]) -> float | None:
    """Return the highest cosine similarity to a live entry, or None if none exist."""
    with connect() as conn:
        row = conn.execute(
            """
            SELECT MIN(embedding <=> %s::vector) AS distance
            FROM kb_entries
            WHERE status = 'live' AND embedding IS NOT NULL
            """,
            (embedding,),
        ).fetchone()
    if row is None or row[0] is None:
        return None
    return 1.0 - float(row[0])


def insert_kb_entry(
    topic: str,
    content: str,
    source_urls: list[str],
    evidence: list[str],
    tax_year: int | None,
    score: float | None,
    status: str,
    added_by: str,
    notes: str | None = None,
    embedding: list[float] | None = None,
) -> int:
    """Insert one kb_entries row and return its id."""
    with connect() as conn:
        row = conn.execute(
            """
            INSERT INTO kb_entries
                (topic, content, source_urls, evidence, tax_year, score,
                 status, added_by, notes, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                topic,
                content,
                list(source_urls),
                list(evidence),
                tax_year,
                score,
                status,
                added_by,
                notes,
                embedding,
            ),
        ).fetchone()
    return int(row[0])


def get_kb_entry(entry_id: int) -> dict[str, Any] | None:
    """Return one kb_entries row as a dict, or None."""
    with connect() as conn:
        row = conn.execute(
            f"SELECT {ENTRY_COLUMNS} FROM kb_entries WHERE id = %s",
            (entry_id,),
        ).fetchone()
    return _entry_row(row) if row is not None else None


def update_kb_entry(
    entry_id: int,
    status: str,
    added_by: str | None = None,
    notes: str | None = None,
    embedding: list[float] | None = None,
) -> dict[str, Any] | None:
    """Update selected fields of a kb_entries row and return the updated row."""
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
    with connect() as conn:
        row = conn.execute(
            f"UPDATE kb_entries SET {', '.join(assignments)} WHERE id = %s RETURNING {ENTRY_COLUMNS}",
            values,
        ).fetchone()
    return _entry_row(row) if row is not None else None


def list_pending(limit: int = 20) -> list[dict[str, Any]]:
    """Return pending kb_entries for human review, oldest first."""
    with connect() as conn:
        rows = conn.execute(
            f"SELECT {ENTRY_COLUMNS} FROM kb_entries WHERE status = 'pending' "
            "ORDER BY id LIMIT %s",
            (limit,),
        ).fetchall()
    return [_entry_row(row) for row in rows]


def get_source_page(url: str) -> str | None:
    """Return cached text for a fetched irs.gov page, or None."""
    with connect() as conn:
        row = conn.execute(
            "SELECT text FROM source_pages WHERE url = %s", (url,)
        ).fetchone()
    return row[0] if row is not None else None


def get_fetched_pages(urls: list[str]) -> dict[str, str]:
    """Return cached page text keyed by URL for the URLs that were fetched."""
    if not urls:
        return {}
    with connect() as conn:
        rows = conn.execute(
            "SELECT url, text FROM source_pages WHERE url = ANY(%s)", (list(urls),)
        ).fetchall()
    return {row[0]: row[1] for row in rows}


def cache_source_page(url: str, text: str) -> None:
    """Insert or refresh the cached text of a fetched page."""
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO source_pages (url, text)
            VALUES (%s, %s)
            ON CONFLICT (url) DO UPDATE
                SET text = EXCLUDED.text, fetched_at = now()
            """,
            (url, text),
        )


def insert_gap_question(
    question: str,
    clean_question: str | None = None,
    fallback_reply: str | None = None,
) -> int:
    """Insert one unanswered question and return its id."""
    with connect() as conn:
        row = conn.execute(
            """
            INSERT INTO gap_questions (question, clean_question, fallback_reply)
            VALUES (%s, %s, %s)
            RETURNING id
            """,
            (question, clean_question, fallback_reply),
        ).fetchone()
    return int(row[0])


def mark_gap(gap_id: int, status: str, reason: str | None = None) -> None:
    """Record the outcome of a gap question."""
    with connect() as conn:
        conn.execute(
            "UPDATE gap_questions SET status = %s, reason = %s WHERE id = %s",
            (status, reason, gap_id),
        )


def log_run_step(
    run_id: str,
    step: str,
    result: str,
    detail: str = "",
    gap_id: int | None = None,
) -> int:
    """Append one audit entry to run_log and return its id."""
    with connect() as conn:
        row = conn.execute(
            """
            INSERT INTO run_log (run_id, gap_id, step, result, detail)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id
            """,
            (run_id, gap_id, step, result, detail),
        ).fetchone()
    return int(row[0])
