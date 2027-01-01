"""Tests for KB_CONFIG_DIR loading and schema.yaml collections (sections 5.2, 14)."""

from __future__ import annotations

import pytest

from server.config import (
    CollectionConfig,
    load_schema_config,
    load_settings,
)


def test_default_schema_example_is_valid():
    collections = load_schema_config()
    assert len(collections) == 1
    collection = collections[0]
    assert isinstance(collection, CollectionConfig)
    assert collection.name == "kb_entries"
    assert collection.description
    assert "%(vector)s" in collection.search_sql
    assert "%(limit)s" in collection.search_sql
    assert "similarity" in collection.search_sql
    assert "%(topic)s" in collection.insert_sql
    assert "%(vector)s" in collection.insert_sql


def test_renamed_table_and_columns_via_yaml_only(tmp_path):
    path = tmp_path / "schema.yaml"
    path.write_text(
        """
collections:
  - name: tax_docs
    description: renamed knowledge table with different column names
    search_sql: |
      SELECT doc_id::text AS id, body AS content, origin AS source,
             1 - (vec <=> %(vector)s::vector) AS similarity
      FROM tax_docs
      WHERE status = 'published'
      ORDER BY vec <=> %(vector)s::vector
      LIMIT %(limit)s
    insert_sql: |
      INSERT INTO tax_docs (doc_id, body, origin, vec)
      VALUES (%(topic)s, %(content)s, %(source)s, %(vector)s::vector)
      RETURNING doc_id::text
""",
        encoding="utf-8",
    )
    collection = load_schema_config(path)[0]
    assert collection.name == "tax_docs"
    assert "FROM tax_docs" in collection.search_sql
    assert "body AS content" in collection.search_sql
    assert "RETURNING doc_id::text" in collection.insert_sql


def test_documents_and_chunks_collections_via_yaml_only(tmp_path):
    path = tmp_path / "schema.yaml"
    path.write_text(
        """
collections:
  - name: irs_documents
    description: whole IRS form pages
    search_sql: |
      SELECT id::text AS id, content, source, 1 - (vector <=> %(vector)s::vector) AS similarity
      FROM irs_documents ORDER BY vector <=> %(vector)s::vector LIMIT %(limit)s
    insert_sql: |
      INSERT INTO irs_documents (topic, content, source, vector)
      VALUES (%(topic)s, %(content)s, %(source)s, %(vector)s::vector)
      RETURNING id::text
  - name: irs_chunks
    description: 100%% verbatim chunks of IRS pages
    search_sql: |
      SELECT id::text AS id, chunk AS content, source,
             1 - (embedding <=> %(vector)s::vector) AS similarity
      FROM irs_chunks ORDER BY embedding <=> %(vector)s::vector LIMIT %(limit)s
    insert_sql: |
      INSERT INTO irs_chunks (topic, chunk, source, embedding)
      VALUES (%(topic)s, %(content)s, %(source)s, %(vector)s::vector)
      RETURNING id::text
""",
        encoding="utf-8",
    )
    collections = load_schema_config(path)
    assert [item.name for item in collections] == ["irs_documents", "irs_chunks"]
    assert "100%%" in collections[1].description
    assert "chunk AS content" in collections[1].search_sql


@pytest.mark.parametrize(
    "content, match",
    [
        ("collections: []\n", "non-empty list"),
        (
            "collections:\n  - name: kb_entries\n    description: ok\n    search_sql: SELECT 1\n",
            "insert_sql",
        ),
        (
            "collections:\n"
            "  - name: kb_entries\n    description: a\n    search_sql: SELECT 1\n    insert_sql: SELECT 1\n"
            "  - name: kb_entries\n    description: b\n    search_sql: SELECT 1\n    insert_sql: SELECT 1\n",
            "duplicate",
        ),
        (
            "collections:\n"
            "  - name: 'kb_entries; DROP TABLE x'\n    description: a\n"
            "    search_sql: SELECT 1\n    insert_sql: SELECT 1\n",
            "Unsafe",
        ),
    ],
)
def test_schema_yaml_rejects_invalid_collections(tmp_path, content, match):
    path = tmp_path / "schema.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_schema_config(path)


def test_schema_yaml_missing_file_has_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="schema.example.yaml"):
        load_schema_config(tmp_path / "schema.yaml")


def test_load_settings_reads_config_dir(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text(
        "DATABASE_URL=dbms://user:pass@localhost:5432/db\n"
        "EMBEDDING_PROVIDER=ollama\n"
        "EMBEDDING_DIM=768\n",
        encoding="utf-8",
    )
    (tmp_path / "schema.yaml").write_text(
        "collections:\n"
        "  - name: custom_docs\n"
        "    description: custom\n"
        "    search_sql: SELECT 1\n"
        "    insert_sql: SELECT 1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("KB_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
    monkeypatch.delenv("EMBEDDING_DIM", raising=False)

    loaded = load_settings()
    assert loaded.config_dir == tmp_path
    assert loaded.schema_path == tmp_path / "schema.yaml"
    assert loaded.embedding_provider == "ollama"
    assert loaded.embedding_dim == 768
    assert load_schema_config(loaded.schema_path)[0].name == "custom_docs"
