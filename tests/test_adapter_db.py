"""Integration tests for structured schema.yaml collections and kb_gap tables.

Requires the local Postgres + pgvector container. Run the offline suite with
`.venv/bin/pytest -m "not db"`.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import psycopg
import pytest
from pgvector import Vector

from server import check
from server.adapters.postgres_pgvector import (
    PostgresPgVectorStore,
    build_insert_sql,
    build_search_sql,
    insert_params,
    vector_dimension,
)
from server.config import settings
from server.store import EntryInput


def _drop_collection_tables(store: PostgresPgVectorStore, tables: list[str]) -> None:
    with store._connect() as conn:
        for table in tables:
            conn.execute(f'DROP TABLE IF EXISTS "{table}"')


def _flat_yaml(name: str, table: str, *, columns: str, fixed: str = "", optional: str = ""):
    return (
        "collections:\n"
        f"  - name: {name}\n"
        f"    description: flat collection {name}\n"
        "    layout: flat\n"
        f"    table: {table}\n"
        f"    columns: {{{columns}}}\n"
        f"{fixed}{optional}"
    )


@pytest.mark.db
def test_renamed_knowledge_table_and_columns_via_schema_yaml_only(tmp_path):
    table = "kb_renamed_docs_test"
    dim = settings.embedding_dim
    schema = tmp_path / "schema.yaml"
    schema.write_text(
        _flat_yaml(
            "renamed_docs",
            table,
            columns="id: doc_id, text: body_text, vector: vec_emb, source: origin_url",
            fixed="    fixed_values: {status: published}\n",
            optional="    optional_columns: {title: topic, author: added_by}\n",
        ),
        encoding="utf-8",
    )

    store = PostgresPgVectorStore(schema_path=schema)
    store.create_plugin_tables()
    with store._connect() as conn:
        conn.execute(f'DROP TABLE IF EXISTS "{table}"')
        conn.execute(
            f'CREATE TABLE "{table}" ('
            "doc_id BIGSERIAL PRIMARY KEY, title TEXT, body_text TEXT NOT NULL, "
            "origin_url TEXT, status TEXT NOT NULL DEFAULT 'published', "
            "author TEXT, vec_emb vector(" + str(dim) + "))"
        )
    vector = [0.25] * dim
    try:
        assert store.inspect_schema()["collections"][0]["problems"] == []

        saved = store.save_entry(
            EntryInput(
                topic="Renamed table entry",
                content="Renamed knowledge table works from schema.yaml only.",
                source_urls=["https://www.irs.gov/forms-pubs/about-form-1099-nec"],
                evidence=["Renamed knowledge table works from schema.yaml only."],
                score=0.95,
                status="live",
                added_by="auto",
                collection="renamed_docs",
                embedding=vector,
            )
        )
        assert saved.status == "live"
        assert saved.collection == "renamed_docs"

        matches = store.search_similar(vector, top_k=3, collection="renamed_docs")
        assert len(matches) == 1
        assert matches[0].id == str(saved.id)
        assert matches[0].content == saved.content
        assert matches[0].collection == "renamed_docs"
        assert matches[0].similarity >= 0.999
        assert matches[0].source_urls == ["https://www.irs.gov/forms-pubs/about-form-1099-nec"]
        with store._connect() as conn:
            row = conn.execute(
                f'SELECT title, author, status FROM "{table}" WHERE doc_id = %s',
                (int(saved.id),),
            ).fetchone()
        assert row == ("Renamed table entry", "auto", "published")

        # fixed_values status filter is respected.
        with store._connect() as conn:
            conn.execute(
                f'INSERT INTO "{table}" (body_text, origin_url, status, vec_emb) '
                "VALUES (%s, %s, %s, %s)",
                ("Unpublished draft", "https://www.irs.gov/x", "draft", vector),
            )
        assert len(store.search_similar(vector, top_k=5, collection="renamed_docs")) == 1

        # Pending entries stay in kb_gap.pending_entries, never in knowledge tables.
        store.save_entry(
            EntryInput(
                topic="Needs review",
                content="Not approved yet.",
                status="pending",
                added_by="auto",
                collection="renamed_docs",
                embedding=vector,
            )
        )
        assert len(store.list_pending()) == 1
        with store._connect() as conn:
            count = conn.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
        assert count == 2

        # Approving inserts through the generated SQL and updates the kb_gap row.
        approved = store.review_entry(
            store.list_pending()[0].id, status="live", added_by="human", embedding=vector
        )
        assert approved.status == "live"
        assert len(store.search_similar(vector, top_k=5, collection="renamed_docs")) == 2

        # check --write-test verifies insert + search and rolls back.
        assert len(store.write_test()) == 1
        with store._connect() as conn:
            count = conn.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
        assert count == 3
    finally:
        _drop_collection_tables(store, [table])


@pytest.mark.db
def test_two_tables_via_yaml_only(tmp_path):
    dim = settings.embedding_dim
    docs = "kb_docs_test"
    chunks = "kb_chunks_test"
    schema = tmp_path / "schema.yaml"
    first = _flat_yaml(
        "irs_documents", docs,
        columns="id: id, text: body, vector: embedding, source: source",
        fixed="    fixed_values: {status: live}\n",
    )
    second = _flat_yaml(
        "irs_chunks", chunks,
        columns="id: id, text: chunk, vector: embedding, source: source",
    )
    schema.write_text(first + second.split("collections:\n", 1)[1], encoding="utf-8")
    store = PostgresPgVectorStore(schema_path=schema)
    store.create_plugin_tables()
    with store._connect() as conn:
        for table in (docs, chunks):
            conn.execute(f'DROP TABLE IF EXISTS "{table}"')
            conn.execute(
                f'CREATE TABLE "{table}" ('
                "id BIGSERIAL PRIMARY KEY, body TEXT, chunk TEXT, source TEXT, "
                f"status TEXT DEFAULT 'live', embedding vector({dim}))"
            )
    vector = [0.1] * dim
    try:
        for name, content in (("irs_documents", "Whole document"), ("irs_chunks", "Single chunk")):
            saved = store.save_entry(
                EntryInput(
                    topic=name,
                    content=content,
                    source_urls=["https://www.irs.gov/forms-pubs/about-form-1099-k"],
                    score=0.95,
                    status="live",
                    added_by="auto",
                    collection=name,
                    embedding=vector,
                )
            )
            assert saved.status == "live"

        all_matches = store.search_similar(vector, top_k=5)
        assert {entry.collection for entry in all_matches} == {"irs_documents", "irs_chunks"}
        doc_matches = store.search_similar(vector, top_k=5, collection="irs_documents")
        assert [entry.content for entry in doc_matches] == ["Whole document"]
        chunk_matches = store.search_similar(vector, top_k=5, collection="irs_chunks")
        assert [entry.content for entry in chunk_matches] == ["Single chunk"]

        inspect = store.inspect_schema()
        assert len(inspect["collections"]) == 2
        assert all(not item["problems"] for item in inspect["collections"])
        assert len(store.write_test()) == 2
    finally:
        _drop_collection_tables(store, [docs, chunks])


@pytest.mark.db
def test_check_validates_table_columns_vector_dim_and_required_columns(tmp_path):
    dim = settings.embedding_dim
    schema = tmp_path / "schema.yaml"
    schema.write_text(
        _flat_yaml(
            "check_docs", "kb_check_test",
            columns="id: id, text: body, vector: embedding, source: source",
            fixed="    fixed_values: {status: live}\n",
            optional="    optional_columns: {topic: topic}\n",
        ),
        encoding="utf-8",
    )
    store = PostgresPgVectorStore(schema_path=schema)
    with store._connect() as conn:
        conn.execute('DROP TABLE IF EXISTS "kb_check_test"')
        conn.execute(
            'CREATE TABLE "kb_check_test" ('
            "id BIGSERIAL PRIMARY KEY, body TEXT NOT NULL, source TEXT, "
            "status TEXT DEFAULT 'live', topic TEXT, "
            "mandatory_unfilled TEXT NOT NULL, embedding vector(" + str(dim + 1) + "))"
        )
    try:
        problems = store.inspect_schema()["collections"][0]["problems"]
        assert any(f"expected vector({dim})" in p for p in problems)
        assert any("mandatory_unfilled" in p for p in problems)
    finally:
        _drop_collection_tables(store, ["kb_check_test"])


# --- Offline checks for generated SQL and check reporting ---------------------


@dataclass
class _Column:
    name: str


class _Result:
    def __init__(self, rows=None, columns=()):
        self._rows = rows or []
        self.description = tuple(_Column(name) for name in columns)

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._rows[0] if self._rows else None


class _FakeConnection:
    def __init__(self, handler=None):
        self.statements: list[tuple[str, dict | tuple | None]] = []
        self.rolled_back = False
        self.handler = handler

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def close(self):
        return None

    @contextmanager
    def transaction(self):
        try:
            yield self
        except psycopg.Rollback:
            self.rolled_back = True

    def execute(self, sql, params=None):
        self.statements.append((sql, params))
        if self.handler is not None:
            return self.handler(sql, params)
        return _Result()


def _schema_file(tmp_path, *, broken_columns: bool = False):
    path = tmp_path / "schema.yaml"
    columns = "id: id, text: bad_body, vector: embedding, source: source" if broken_columns else (
        "id: id, text: body, vector: embedding, source: source"
    )
    path.write_text(
        _flat_yaml("docs", "docs", columns=columns, fixed="    fixed_values: {status: live}\n"),
        encoding="utf-8",
    )
    return path


def test_generated_sql_quotes_names_and_parameterizes_values(tmp_path):
    from server.config import load_schema_config

    collection = load_schema_config(_schema_file(tmp_path))[0]
    search_sql, search_params = build_search_sql(collection)
    assert '"id"::text AS id' in search_sql
    assert '"body" AS content' in search_sql
    assert '"status" = %(fixed_0)s' in search_sql
    assert search_params == {"fixed_0": "live"}

    insert_sql, params, roles = build_insert_sql(collection)
    assert 'INSERT INTO "docs"' in insert_sql
    assert '"status"' in insert_sql and "%(fixed_0)s" in insert_sql
    assert params["fixed_0"] == "live"
    assert set(roles.values()) == {"content", "source", "vector"}
    entry = EntryInput(
        topic="t", content="c", source_urls=["https://www.irs.gov/x"],
        status="live", collection="docs", embedding=[0.1] * settings.embedding_dim,
    )
    bound = insert_params(params, roles, entry)
    assert bound["fixed_0"] == "live"
    assert bound["content"] == "c"
    assert bound["source"] == "https://www.irs.gov/x"
    assert isinstance(bound["vector"], Vector)

    array_sql, array_params, array_roles = build_insert_sql(collection, source_is_array=True)
    assert '"source"' in array_sql
    array_bound = insert_params(array_params, array_roles, entry)
    assert array_bound["source"] == ["https://www.irs.gov/x"]


def test_search_similar_uses_read_only_transaction_and_named_params(monkeypatch, tmp_path):
    dim = settings.embedding_dim
    conn = _FakeConnection(
        lambda sql, params: _Result(
            [("42", "Form 1099-NEC", "https://www.irs.gov/x", 0.91)],
            ("id", "content", "source", "similarity"),
        )
        if "SELECT" in sql and "pg_" not in sql
        else _Result()
    )
    store = PostgresPgVectorStore(schema_path=_schema_file(tmp_path))
    monkeypatch.setattr(store, "_connect", lambda collection=None: conn)

    matches = store.search_similar([0.1] * dim, top_k=3, collection="docs")
    assert len(matches) == 1
    assert matches[0].id == "42"
    assert matches[0].collection == "docs"
    assert matches[0].similarity == 0.91
    assert conn.statements[0][0] == "SET TRANSACTION READ ONLY"
    sql, params = conn.statements[1]
    assert '"body" AS content' in sql
    assert params == {"fixed_0": "live", "vector": Vector([0.1] * dim), "limit": 3}


def test_write_test_executes_insert_and_search_then_rolls_back(monkeypatch, tmp_path):
    conn = _FakeConnection(
        lambda sql, params: _Result([("99",)], ("id",))
        if "INSERT" in sql
        else _Result([("99", "content", "source", 0.5)], ("id", "content", "source", "similarity"))
    )
    store = PostgresPgVectorStore(schema_path=_schema_file(tmp_path))
    monkeypatch.setattr(store, "_connect", lambda collection=None: conn)

    assert store.write_test() == [{"collection": "docs", "id": "99"}]
    assert conn.rolled_back is True
    assert any("INSERT" in sql for sql, _ in conn.statements)
    assert any('"body" AS content' in sql for sql, _ in conn.statements)
    assert all(not sql.startswith("SET TRANSACTION READ ONLY") for sql, _ in conn.statements)


def test_check_reports_collection_name_on_broken_columns(monkeypatch, tmp_path):
    schema = _schema_file(tmp_path, broken_columns=True)
    conn = _FakeConnection()

    def handler(sql, params):
        if "pg_extension" in sql:
            return _Result([(True,)])
        if "pg_attribute" in sql:
            if params[0] == "kb_gap":
                return _Result([(col, "vector(768)" if col == "embedding" else "text") for col in (
                    "id", "collection", "topic", "content", "source_urls", "evidence",
                    "tax_year", "status", "score", "added_by", "notes", "reason",
                    "embedding", "created_at",
                )])
            return _Result([
                ("id", "bigint"), ("source", "text"), ("status", "text"),
                ("embedding", "vector(1536)"),
            ])
        if "pg_class" in sql:
            return _Result([(True,)])
        return _Result()

    conn.handler = handler
    store = PostgresPgVectorStore(schema_path=schema)
    monkeypatch.setattr(store, "_connect", lambda collection=None: conn)
    monkeypatch.setattr(check, "get_store", lambda: store)
    monkeypatch.setattr(check, "settings", type("S", (), {
        "config_dir": tmp_path, "schema_path": schema,
        "embedding_provider": "ollama", "embedding_dim": 768,
    })())

    problems = check.run_check()
    assert any("collection 'docs'" in p and "missing column(s): bad_body" in p for p in problems)
    assert any("vector(768)" in p for p in problems)


@pytest.mark.parametrize(("type_name", "expected"), [("vector(768)", 768), ("vector", None)])
def test_vector_dimension_parsing(type_name, expected):
    assert vector_dimension(type_name) == expected
