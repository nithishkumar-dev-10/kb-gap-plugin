"""Tests for KB_CONFIG_DIR loading and schema.yaml validation."""

from __future__ import annotations

import pytest

from server.config import (
    KnowledgeTableMap,
    load_schema_config,
    load_settings,
)


def test_default_schema_example_is_valid():
    tables = load_schema_config()
    assert len(tables) == 1
    table = tables[0]
    assert isinstance(table, KnowledgeTableMap)
    assert table.name == "kb_entries"
    assert table.columns == {
        "id": "id",
        "text": "content",
        "vector": "embedding",
        "source": "source_urls",
    }
    assert table.fixed_values == {"status": "live"}


def test_schema_yaml_supports_mapping_and_list_columns(tmp_path):
    path = tmp_path / "schema.yaml"
    path.write_text(
        """
knowledge_tables:
  - name: tax_docs
    columns: [doc_id, body, vec, origin]
    fixed_values:
      status: published
      tenant: demo
""",
        encoding="utf-8",
    )
    table = load_schema_config(path)[0]
    assert table.name == "tax_docs"
    assert table.columns == {
        "id": "doc_id",
        "text": "body",
        "vector": "vec",
        "source": "origin",
    }
    assert table.fixed_values == {"status": "published", "tenant": "demo"}


@pytest.mark.parametrize("count", [0, 2])
def test_schema_yaml_requires_exactly_one_knowledge_table(tmp_path, count):
    path = tmp_path / "schema.yaml"
    items = (
        "- name: kb_entries\n  columns: {id: id, text: content, vector: embedding, source: source_urls}\n"
    )
    path.write_text(
        "knowledge_tables: []\n" if count == 0 else "knowledge_tables:\n" + items * count,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exactly 1 item"):
        load_schema_config(path)


@pytest.mark.parametrize(
    "content",
    [
        "knowledge_tables:\n  - name: kb_entries; DROP TABLE x\n    columns: {id: id, text: content, vector: embedding, source: source_urls}\n",
        "knowledge_tables:\n  - name: kb_entries\n    columns: {id: id, text: content, vector: 'embedding; --', source: source_urls}\n",
        "knowledge_tables:\n  - name: kb_entries\n    columns: {id: id, text: content, vector: embedding, source: source_urls}\n    fixed_values: {'status = 1': live}\n",
    ],
)
def test_schema_yaml_refuses_unsafe_identifiers(tmp_path, content):
    path = tmp_path / "schema.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe"):
        load_schema_config(path)


def test_schema_yaml_missing_file_has_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="schema.example.yaml"):
        load_schema_config(tmp_path / "schema.yaml")


def test_load_settings_reads_config_dir(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text(
        "DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/db\n"
        "EMBEDDING_PROVIDER=ollama\n"
        "EMBEDDING_DIM=768\n",
        encoding="utf-8",
    )
    (tmp_path / "schema.yaml").write_text(
        "knowledge_tables:\n"
        "  - name: custom_docs\n"
        "    columns: {id: doc_id, text: body, vector: vec, source: origin}\n",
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
