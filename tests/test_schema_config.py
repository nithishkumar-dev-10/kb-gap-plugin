"""Tests for KB_CONFIG_DIR loading and structured schema.yaml (sections 5.2, 14)."""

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
    assert collection.name == "forms_1099"
    assert collection.description
    assert collection.layout == "flat"
    assert collection.table == "kb_entries"
    assert collection.columns == {
        "id": "id", "text": "content", "vector": "embedding", "source": "source_urls",
    }
    assert collection.fixed_values == {"status": "live"}
    assert collection.optional_columns == {
        "topic": "topic", "tax_year": "tax_year", "added_by": "added_by",
    }
    assert collection.database_url_env == "DATABASE_URL"


def test_renamed_table_and_columns_via_yaml_only(tmp_path):
    path = tmp_path / "schema.yaml"
    path.write_text(
        """
collections:
  - name: tax_docs
    description: renamed knowledge table with different column names
    database_url_env: DATABASE_URL
    layout: flat
    table: renamed_tax_docs
    columns: {id: doc_id, text: body, vector: vec, source: origin}
    fixed_values: {status: published}
    optional_columns: {title: topic, author: added_by}
""",
        encoding="utf-8",
    )
    collection = load_schema_config(path)[0]
    assert collection.name == "tax_docs"
    assert collection.table == "renamed_tax_docs"
    assert collection.columns == {
        "id": "doc_id", "text": "body", "vector": "vec", "source": "origin",
    }
    assert collection.fixed_values == {"status": "published"}
    assert collection.optional_columns == {"title": "topic", "author": "added_by"}
    assert collection.database_url()  # DATABASE_URL is configured locally


def test_two_flat_collections_via_yaml_only(tmp_path):
    path = tmp_path / "schema.yaml"
    path.write_text(
        """
collections:
  - name: irs_documents
    description: whole IRS form pages
    layout: flat
    table: irs_documents
    columns: {id: id, text: content, vector: embedding, source: source}
    fixed_values: {status: live}
  - name: irs_chunks
    description: 100% verbatim chunks of IRS pages
    layout: flat
    table: irs_chunks
    columns: {id: id, text: chunk, vector: body_vec, source: url}
""",
        encoding="utf-8",
    )
    collections = load_schema_config(path)
    assert [item.name for item in collections] == ["irs_documents", "irs_chunks"]
    assert collections[1].description == "100% verbatim chunks of IRS pages"
    assert collections[1].columns["text"] == "chunk"
    assert collections[1].fixed_values == {}


def test_documents_chunks_layout_is_rejected_with_clear_error(tmp_path):
    path = tmp_path / "schema.yaml"
    path.write_text(
        """
collections:
  - name: tax_guides
    description: Longer IRS guidance
    layout: documents_chunks
    documents:
      table: documents
      columns: {id: id, source: url}
    chunks:
      table: chunks
      columns: {id: id, document_id: doc_id, text: body, vector: body_vec}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Phase 3B"):
        load_schema_config(path)


@pytest.mark.parametrize(
    "content, match",
    [
        ("collections: []\n", "non-empty list"),
        (
            "collections:\n  - name: kb_entries\n    description: ok\n"
            "    table: kb_entries\n    columns: {id: id, text: content, vector: e, source: s}\n",
            "'layout'",
        ),
        (
            "collections:\n  - name: kb_entries\n    description: ok\n"
            "    layout: flat\n    columns: {id: id, text: content, vector: e, source: s}\n",
            "'table'",
        ),
        (
            "collections:\n  - name: kb_entries\n    description: ok\n"
            "    layout: flat\n    table: kb_entries\n    columns: {id: id}\n",
            "columns must define",
        ),
        (
            "collections:\n  - name: kb_entries\n    description: ok\n"
            "    layout: flat\n    table: kb_entries\n"
            "    columns: {id: id, text: content, vector: e, source: s, extra: x}\n",
            "unknown logical column",
        ),
        (
            "collections:\n  - name: kb_entries\n    description: ok\n"
            "    layout: flat\n    table: kb_entries; DROP TABLE x\n"
            "    columns: {id: id, text: content, vector: e, source: s}\n",
            "Unsafe",
        ),
        (
            "collections:\n  - name: kb_entries\n    description: ok\n"
            "    layout: flat\n    table: kb_entries\n"
            "    columns: {id: id, text: content; DROP TABLE x, vector: e, source: s}\n",
            "Unsafe",
        ),
        (
            "collections:\n  - name: kb_entries\n    description: ok\n"
            "    layout: arbitrary\n    table: kb_entries\n"
            "    columns: {id: id, text: content, vector: e, source: s}\n",
            "unsupported layout",
        ),
        (
            "collections:\n  - name: kb_entries\n    description: ok\n"
            "    layout: flat\n    table: kb_entries\n"
            "    columns: {id: id, text: content, vector: e, source: s}\n"
            "    search_sql: SELECT 1\n",
            "no longer used",
        ),
        (
            "collections:\n  - name: kb_entries\n    description: a\n"
            "    layout: flat\n    table: kb_entries\n"
            "    columns: {id: id, text: content, vector: e, source: s}\n"
            "  - name: kb_entries\n    description: b\n"
            "    layout: flat\n    table: kb_entries\n"
            "    columns: {id: id, text: content, vector: e, source: s}\n",
            "duplicate",
        ),
        (
            "collections:\n  - name: kb_entries\n    description: ok\n"
            "    layout: flat\n    table: kb_entries\n"
            "    columns: {id: id, text: content, vector: e, source: s}\n"
            "    optional_columns: {topic: evil_field}\n",
            "optional_columns",
        ),
        (
            "collections:\n  - name: kb_entries\n    description: ok\n"
            "    layout: flat\n    table: kb_entries\n"
            "    columns: {id: id, text: content, vector: e, source: s}\n"
            "    fixed_values: {status: [live]}\n",
            "scalar",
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
        "    layout: flat\n"
        "    table: custom_docs\n"
        "    columns: {id: id, text: content, vector: embedding, source: source}\n",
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
