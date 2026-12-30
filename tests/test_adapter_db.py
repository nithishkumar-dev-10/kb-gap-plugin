"""One integration test for a renamed knowledge table via schema.yaml only.

Requires the local Postgres + pgvector container. Run the offline suite with
`uv run pytest -m "not db"`.
"""

from __future__ import annotations

import pytest

from server.adapters.postgres_pgvector import PostgresPgVectorStore
from server.config import settings
from server.store import EntryInput


@pytest.mark.db
def test_renamed_knowledge_table_and_columns_via_schema_yaml_only(tmp_path):
    table = "kb_renamed_docs_test"
    dim = settings.embedding_dim
    schema = tmp_path / "schema.yaml"
    schema.write_text(
        f"""
knowledge_tables:
  - name: {table}
    columns:
      id: doc_id
      text: body_text
      vector: vec_emb
      source: origin_url
    fixed_values:
      status: published
""",
        encoding="utf-8",
    )

    store = PostgresPgVectorStore(schema_path=schema)
    store.create_plugin_tables()
    with store._connect() as conn:
        conn.execute(f'DROP TABLE IF EXISTS "{table}"')
        conn.execute(
            f'CREATE TABLE "{table}" ('
            "doc_id BIGSERIAL PRIMARY KEY, body_text TEXT NOT NULL, "
            "origin_url TEXT, status TEXT NOT NULL DEFAULT 'published', "
            f"vec_emb vector({dim}))"
        )
    vector = [0.25] * dim
    try:
        saved = store.save_entry(
            EntryInput(
                topic="Renamed table entry",
                content="Renamed knowledge table works from schema.yaml only.",
                source_urls=["https://www.irs.gov/forms-pubs/about-form-1099-nec"],
                evidence=["Renamed knowledge table works from schema.yaml only."],
                score=0.95,
                status="live",
                added_by="auto",
                embedding=vector,
            )
        )
        assert saved.status == "live"

        matches = store.search_similar(vector, top_k=3)
        assert len(matches) == 1
        assert matches[0].content == saved.content
        assert matches[0].status == "published"
        assert matches[0].similarity >= 0.999
        assert matches[0].source_urls == ["https://www.irs.gov/forms-pubs/about-form-1099-nec"]

        # fixed_values is also the search filter.
        with store._connect() as conn:
            conn.execute(
                f'INSERT INTO "{table}" (body_text, origin_url, status, vec_emb) '
                "VALUES (%s, %s, %s, %s)",
                ("Unpublished draft", "https://www.irs.gov/x", "draft", vector),
            )
        assert len(store.search_similar(vector, top_k=5)) == 1

        # Pending entries stay in the plugin-owned table, never in the knowledge table.
        store.save_entry(
            EntryInput(
                topic="Needs review",
                content="Not approved yet.",
                status="pending",
                added_by="auto",
                embedding=vector,
            )
        )
        assert len(store.list_pending()) == 1
        with store._connect() as conn:
            count = conn.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
        assert count == 2

        # approve moves the entry into the mapped knowledge table.
        approved = store.review_entry(
            store.list_pending()[0].id, status="live", added_by="human", embedding=vector
        )
        assert approved.status == "live"
        assert len(store.search_similar(vector, top_k=5)) == 2
    finally:
        with store._connect() as conn:
            conn.execute(f'DROP TABLE IF EXISTS "{table}"')
