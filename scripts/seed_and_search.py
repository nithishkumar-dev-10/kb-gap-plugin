"""Embed and insert the 3 seed entries, then run one cosine similarity search."""

import json
import sys
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from server.config import settings
from server.embeddings import embed_text, embed_texts

SEED_FILE = ROOT / "data" / "seed_kb.json"
SAMPLE_QUERY = "When does a payer file Form 1099-NEC for nonemployee compensation?"


def main() -> None:
    entries = json.loads(SEED_FILE.read_text(encoding="utf-8"))
    vectors = embed_texts([entry["content"] for entry in entries])

    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("DELETE FROM kb_entries WHERE added_by = 'seed';")
            for entry, vector in zip(entries, vectors):
                cur.execute(
                    """
                    INSERT INTO kb_entries
                        (topic, content, source_urls, evidence, tax_year,
                         status, added_by, notes, embedding)
                    VALUES
                        (%s, %s, %s, %s, %s, 'live', 'seed', %s, %s);
                    """,
                    (
                        entry["topic"],
                        entry["content"],
                        entry["source_urls"],
                        entry["evidence"],
                        entry.get("tax_year"),
                        entry.get("notes"),
                        vector,
                    ),
                )

        query_vector = embed_text(SAMPLE_QUERY)
        with conn.cursor() as cur:
            cur.execute(
                """
                WITH q AS (SELECT %s::vector AS vec)
                SELECT k.id, k.topic,
                       k.embedding <=> q.vec AS distance,
                       1 - (k.embedding <=> q.vec) AS similarity
                FROM kb_entries AS k
                CROSS JOIN q
                WHERE k.status = 'live' AND k.embedding IS NOT NULL
                ORDER BY k.embedding <=> q.vec
                LIMIT 3;
                """,
                (query_vector,),
            )
            rows = cur.fetchall()

    print(f"Seeded {len(entries)} placeholder entries (status=live, added_by=seed).")
    print(f"Query: {SAMPLE_QUERY}")
    print("Top matches (cosine distance; similarity = 1 - distance):")
    for row_id, topic, distance, similarity in rows:
        print(f"  id={row_id}  distance={distance:.4f}  similarity={similarity:.4f}  {topic}")


if __name__ == "__main__":
    main()
