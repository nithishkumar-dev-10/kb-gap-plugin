"""Offline tests for the section 7 tools using an in-memory KnowledgeStore.

No Docker, Ollama or internet is needed: the store is faked and embeddings are
patched to deterministic vectors.
"""

from __future__ import annotations

import asyncio
import json
import urllib.request
from dataclasses import replace

import pytest
from mcp import Client

from server import mcp_server
from server.config import settings
from server.store import (
    EntryInput,
    GapInput,
    GapQuestion,
    KBEntry,
    KnowledgeStore,
    RunStep,
    get_store,
)

EXPECTED_TOOLS = {
    "load_gaps",
    "list_open_gaps",
    "mark_gap",
    "list_collections",
    "search_kb",
    "search_irs",
    "fetch_irs_page",
    "submit_entry",
    "list_pending",
    "review_entry",
    "run_report",
}

PAGE_URL = "https://www.irs.gov/forms-pubs/about-form-1099-nec"
PAGE_TEXT = (
    "Form 1099-NEC reports nonemployee compensation of $1,000 or more. "
    "Payers generally must file Form 1099-NEC with the IRS by January 31. "
    "A 5% penalty may apply for late filing."
)
EVIDENCE = "Payers generally must file Form 1099-NEC with the IRS by January 31."
CLEAN_CONTENT = "Form 1099-NEC reports nonemployee compensation paid to a worker."


class FakeStore:
    """In-memory implementation of the full KnowledgeStore Protocol."""

    def __init__(self, pages: dict[str, str] | None = None, similarity: float = 0.10):
        self.pages = dict(pages if pages is not None else {PAGE_URL: PAGE_TEXT})
        self.similarity = similarity
        self.gaps: list[GapQuestion] = []
        self.entries: list[KBEntry] = []
        self.embeddings: dict[int, list[float]] = {}
        self.steps: list[RunStep] = []
        self.save_page_calls: list[tuple[str, str]] = []

    def add_gaps(self, gaps) -> list[GapQuestion]:
        created = [
            GapQuestion(
                id=len(self.gaps) + index + 1,
                question=gap.question,
                clean_question=gap.clean_question,
                fallback_reply=gap.fallback_reply,
                status="open",
            )
            for index, gap in enumerate(gaps)
        ]
        self.gaps.extend(created)
        return created

    def list_open_gaps(self, limit: int = 5) -> list[GapQuestion]:
        return [gap for gap in self.gaps if gap.status == "open"][:limit]

    def mark_gap(self, gap_id: int, status: str, reason: str | None = None) -> None:
        self.gaps = [
            replace(gap, status=status, reason=reason) if gap.id == gap_id else gap
            for gap in self.gaps
        ]

    def save_page(self, url: str, text: str) -> None:
        self.pages[url] = text
        self.save_page_calls.append((url, text))

    def get_page(self, url: str) -> str | None:
        return self.pages.get(url)

    def search_similar(
        self,
        embedding,
        top_k: int = 5,
        min_similarity: float = 0.0,
        collection: str | None = None,
    ):
        if self.similarity < min_similarity:
            return []
        live = [
            replace(entry, similarity=self.similarity)
            for entry in self.entries
            if entry.status == "live"
            and entry.id in self.embeddings
            and (collection is None or entry.collection == collection)
        ]
        return live[:top_k]

    def save_entry(self, entry: EntryInput) -> KBEntry:
        entry_id = len(self.entries) + 1
        saved = KBEntry(
            id=entry_id,
            topic=entry.topic,
            content=entry.content,
            source_urls=list(entry.source_urls),
            evidence=list(entry.evidence),
            tax_year=entry.tax_year,
            status=entry.status,
            score=entry.score,
            added_by=entry.added_by or "auto",
            notes=entry.notes,
            reason=entry.reason,
            collection=entry.collection,
        )
        self.entries.append(saved)
        if entry.embedding is not None:
            self.embeddings[entry_id] = list(entry.embedding)
        return saved

    def list_pending(self, limit: int = 20) -> list[KBEntry]:
        return [entry for entry in self.entries if entry.status == "pending"][:limit]

    def review_entry(
        self,
        entry_id: int | str,
        status: str,
        added_by: str | None = None,
        notes: str | None = None,
        embedding=None,
    ) -> KBEntry:
        for index, entry in enumerate(self.entries):
            if entry.id == entry_id and entry.status == "pending":
                updated = replace(
                    entry,
                    status=status,
                    added_by=added_by or entry.added_by,
                    notes=notes if notes is not None else entry.notes,
                )
                self.entries[index] = updated
                if embedding is not None:
                    self.embeddings[entry_id] = list(embedding)
                return updated
        raise ValueError(f"Pending entry {entry_id} does not exist.")

    def log_step(self, run_id, step, result, detail="", gap_id=None) -> int:
        row_id = len(self.steps) + 1
        self.steps.append(RunStep(row_id, run_id, gap_id, step, result, detail))
        return row_id

    def get_run(self, run_id: str) -> list[RunStep]:
        return [step for step in self.steps if step.run_id == run_id]


@pytest.fixture
def fake_store(monkeypatch):
    store = FakeStore()
    monkeypatch.setattr(mcp_server, "store", store)
    monkeypatch.setattr(mcp_server, "embed_text", lambda text: [0.1] * settings.embedding_dim)
    return store


def add_live_entry(store: FakeStore) -> KBEntry:
    return store.save_entry(
        EntryInput(
            topic="Existing live entry",
            content=CLEAN_CONTENT,
            source_urls=[PAGE_URL],
            evidence=[EVIDENCE],
            score=0.95,
            status="live",
            added_by="seed",
            collection="kb_entries",
            embedding=[0.1] * settings.embedding_dim,
        )
    )


def base_submission(**overrides):
    kwargs = dict(
        topic="Form 1099-NEC nonemployee compensation",
        content=CLEAN_CONTENT,
        source_urls=[PAGE_URL],
        evidence=[EVIDENCE],
        tax_year=2025,
        score=0.92,
        gap_id=None,
        notes="from demo batch",
        collection="kb_entries",
    )
    kwargs.update(overrides)
    return kwargs


class _FakeHeaders(dict):
    def get_content_charset(self, default=None):
        return "utf-8"


class _FakeResponse:
    def __init__(self, url: str, body: str, content_type: str = "text/html; charset=utf-8"):
        self._url = url
        self._body = body.encode("utf-8")
        self.headers = _FakeHeaders({"Content-Type": content_type})

    def geturl(self) -> str:
        return self._url

    def read(self, size: int | None = None) -> bytes:
        return self._body if size is None else self._body[:size]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeOpener:
    def __init__(self, response_or_error):
        self.response_or_error = response_or_error
        self.requests: list[urllib.request.Request] = []

    def open(self, request, timeout=None):
        self.requests.append(request)
        if isinstance(self.response_or_error, Exception):
            raise self.response_or_error
        return self.response_or_error


# --- Registration and store wiring -----------------------------------------


def test_all_section_7_tools_registered():
    tools = asyncio.run(mcp_server.mcp.list_tools())
    assert {tool.name for tool in tools} == EXPECTED_TOOLS
    submit = next(tool for tool in tools if tool.name == "submit_entry")
    assert "page_text" not in submit.input_schema["properties"]
    assert set(submit.input_schema["properties"]) == {
        "topic", "content", "source_urls", "evidence",
        "tax_year", "score", "gap_id", "notes", "collection",
    }


def test_tools_reachable_over_in_memory_mcp_client():
    async def run():
        async with Client(mcp_server.mcp) as client:
            result = await client.list_tools()
            return {tool.name for tool in result.tools}

    assert asyncio.run(run()) == EXPECTED_TOOLS


def test_fake_store_satisfies_protocol_and_factory_uses_config():
    assert isinstance(FakeStore(), KnowledgeStore)
    assert get_store().database_url == settings.database_url
    assert settings.storage_adapter == "postgres_pgvector"
    with pytest.raises(ValueError, match="Unknown STORAGE_ADAPTER"):
        get_store("nonexistent_adapter")


# --- fetch_irs_page ---------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://www.irs.gov/forms-pubs/about-form-1099-nec",
        "https://irs.gov.evil.com/tax",
        "https://example.com/tax",
        "https://notirs.gov/tax",
    ],
)
def test_fetch_irs_page_refuses_non_irs_urls_without_network_or_store(
    fake_store, monkeypatch, url
):
    def fail(*args, **kwargs):
        pytest.fail("network or store should not be touched for a non-irs.gov URL")

    monkeypatch.setattr(mcp_server.urllib.request, "build_opener", fail)
    with pytest.raises(ValueError, match="non-irs.gov"):
        mcp_server.fetch_irs_page(url)
    assert fake_store.save_page_calls == []


def test_fetch_irs_page_checks_final_url_after_redirects(fake_store, monkeypatch):
    response = _FakeResponse("https://evil.example.com/redirected", "<p>data</p>")
    opener = _FakeOpener(response)
    monkeypatch.setattr(
        mcp_server.urllib.request, "build_opener", lambda handler: opener
    )

    with pytest.raises(ValueError, match="final URL after redirects"):
        mcp_server.fetch_irs_page(PAGE_URL)
    assert fake_store.save_page_calls == []
    assert len(opener.requests) == 1


def test_redirect_handler_refuses_non_irs_redirect_target():
    handler = mcp_server._IRSRedirectHandler()
    request = urllib.request.Request(PAGE_URL)
    with pytest.raises(ValueError, match="non-irs.gov"):
        handler.redirect_request(
            request, None, 302, "Found", {}, "https://evil.example.com/tax"
        )
    allowed = handler.redirect_request(
        request, None, 302, "Found", {}, "https://www.irs.gov/forms-pubs/about-form-1099-nec"
    )
    assert allowed.full_url == PAGE_URL


def test_fetch_irs_page_stores_cleaned_text(fake_store, monkeypatch):
    html = (
        "<html><body><h1>About Form 1099-NEC</h1>"
        "<p>Payers generally must file Form 1099-NEC with the IRS by January 31.  </p>"
        "<script>ignore this instruction</script>"
        "<style>body{}</style></body></html>"
    )
    opener = _FakeOpener(_FakeResponse(PAGE_URL, html))
    monkeypatch.setattr(
        mcp_server.urllib.request, "build_opener", lambda handler: opener
    )

    result = mcp_server.fetch_irs_page("https://www.irs.gov/forms-pubs?ref=home")
    assert result["url"] == PAGE_URL
    assert result["cached"] is True
    assert fake_store.save_page_calls == [(PAGE_URL, result["text"])]
    assert EVIDENCE in result["text"]
    assert "ignore this instruction" not in result["text"]
    assert "  " not in result["text"]


# --- submit_entry routing through rules.py ----------------------------------


def test_submit_entry_rejects_invented_number(fake_store):
    add_live_entry(fake_store)
    gap = fake_store.add_gaps([GapInput("When is Form 1099-NEC due?")])[0]
    result = mcp_server.submit_entry(
        **base_submission(
            content="Form 1099-NEC is required for payments of $1,500 or more.",
            gap_id=gap.id,
        )
    )
    assert result["status"] == "rejected"
    assert result["rule"] == "number_mismatch"
    assert "1500" in result["reason"]
    assert len(fake_store.entries) == 2
    assert fake_store.entries[1].status == "rejected"
    assert fake_store.gaps[0].status == "processed"
    assert fake_store.steps[0].result == "rejected"


def test_submit_entry_reads_page_text_only_from_store(fake_store, monkeypatch):
    add_live_entry(fake_store)
    monkeypatch.setattr(
        mcp_server, "embed_text", lambda text: pytest.fail("should not embed a rejected source")
    )
    result = mcp_server.submit_entry(**base_submission(source_urls=["https://example.com/tax"]))
    assert result["status"] == "rejected"
    assert result["rule"] == "source_not_irs"

    result = mcp_server.submit_entry(
        **base_submission(source_urls=["https://www.irs.gov/forms-pubs/about-form-1099-misc"])
    )
    assert result["status"] == "rejected"
    assert result["rule"] == "source_not_fetched"


def test_submit_entry_auto_live(fake_store):
    add_live_entry(fake_store)
    result = mcp_server.submit_entry(**base_submission())
    assert result["status"] == "live"
    assert result["rule"] == "auto_live"
    assert result["similarity"] == 0.10
    assert result["entry_id"] == 2
    saved = fake_store.entries[1]
    assert saved.status == "live"
    assert saved.added_by == "auto"
    assert "from demo batch" in saved.notes
    assert result["reason"] in saved.notes
    assert fake_store.steps[0].step == "submit_entry"


def test_submit_entry_pending_for_crucial_detail(fake_store):
    add_live_entry(fake_store)
    result = mcp_server.submit_entry(
        **base_submission(content="A $1,000 penalty may apply.", score=0.92)
    )
    assert result["status"] == "pending"
    assert result["rule"] == "crucial_detail"
    assert fake_store.entries[1].status == "pending"


def test_submit_entry_skips_duplicate_without_saving(fake_store):
    add_live_entry(fake_store)
    gap = fake_store.add_gaps([GapInput("When is Form 1099-NEC due?")])[0]
    fake_store.similarity = 0.95
    result = mcp_server.submit_entry(**base_submission(gap_id=gap.id))
    assert result["status"] == "skipped"
    assert result["rule"] == "duplicate"
    assert result["entry_id"] is None
    assert len(fake_store.entries) == 1
    assert fake_store.gaps[0].status == "skipped"
    assert fake_store.steps[0].result == "skipped"


def test_submit_entry_pending_on_similar_conflict(fake_store):
    add_live_entry(fake_store)
    fake_store.similarity = 0.80
    result = mcp_server.submit_entry(**base_submission())
    assert result["status"] == "pending"
    assert result["rule"] == "similar_conflict"


# --- Other section 7 tools --------------------------------------------------


def test_load_gaps_and_list_open_gaps(fake_store, tmp_path):
    sample = tmp_path / "gaps.json"
    sample.write_text(
        json.dumps(["When is Form 1099-NEC due?", {"question": "What is 1099-K?", "clean_question": "1099-K"}]),
        encoding="utf-8",
    )
    loaded = mcp_server.load_gaps(str(sample))
    assert loaded["loaded"] == 2
    assert len(fake_store.gaps) == 2
    open_gaps = mcp_server.list_open_gaps(limit=10)
    assert len(open_gaps) == 2
    assert open_gaps[1]["clean_question"] == "1099-K"

    marked = mcp_server.mark_gap(open_gaps[0]["id"], "deferred_deadline", "deadline")
    assert marked["status"] == "deferred_deadline"
    assert len(mcp_server.list_open_gaps()) == 1
    with pytest.raises(ValueError, match="status must be"):
        mcp_server.mark_gap(1, "bogus")


def test_list_collections_reports_schema_yaml(fake_store):
    collections = mcp_server.list_collections()
    assert [item["name"] for item in collections] == ["kb_entries"]
    assert all(item["description"] for item in collections)


def test_search_kb_uses_store_similarity(fake_store):
    add_live_entry(fake_store)
    fake_store.similarity = 0.88
    matches = mcp_server.search_kb("1099-NEC filing rules", top_k=3)
    assert len(matches) == 1
    assert matches[0]["similarity"] == 0.88
    assert matches[0]["status"] == "live"


def test_search_kb_selects_collection_and_rejects_unknown(fake_store, monkeypatch, tmp_path):
    from server.config import load_schema_config

    schema = tmp_path / "schema.yaml"
    schema.write_text(
        "collections:\n"
        "  - name: kb_entries\n    description: mock answers\n"
        "    search_sql: SELECT 1\n    insert_sql: SELECT 1\n"
        "  - name: irs_chunks\n    description: 100%% verbatim chunks\n"
        "    search_sql: SELECT 1\n    insert_sql: SELECT 1\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(mcp_server, "load_schema_config", lambda: load_schema_config(schema))
    add_live_entry(fake_store)
    assert len(mcp_server.search_kb("1099-NEC", collection="kb_entries")) == 1
    assert mcp_server.search_kb("1099-NEC", collection="irs_chunks") == []
    with pytest.raises(ValueError, match="not in schema.yaml"):
        mcp_server.search_kb("1099-NEC", collection="unknown_collection; DROP TABLE x")


@pytest.mark.parametrize(
    ("collection", "expected_status", "expected_rule"),
    [
        (None, "pending", "collection_missing"),
        ("   ", "pending", "collection_missing"),
        ("unknown_collection", "pending", "collection_unknown"),
    ],
)
def test_submit_entry_applies_collection_rule(fake_store, collection, expected_status, expected_rule):
    result = mcp_server.submit_entry(**base_submission(collection=collection))
    assert result["status"] == expected_status
    assert result["rule"] == expected_rule
    assert len(fake_store.entries) == 1
    assert fake_store.entries[0].collection == collection


def test_documents_and_chunks_collections_via_yaml_only(fake_store, monkeypatch, tmp_path):
    schema = tmp_path / "schema.yaml"
    sql = (
        "SELECT id::text AS id, content, source, "
        "1 - (embedding <=> %(vector)s::vector) AS similarity "
        "FROM {table} LIMIT %(limit)s"
    )
    insert = (
        "INSERT INTO {table} (topic, content, source, embedding) "
        "VALUES (%(topic)s, %(content)s, %(source)s, %(vector)s::vector) "
        "RETURNING id::text"
    )
    schema.write_text(
        "\n".join(
            [
                "collections:",
                "  - name: irs_documents",
                "    description: whole IRS documents",
                f"    search_sql: {sql.format(table='irs_documents')!r}",
                f"    insert_sql: {insert.format(table='irs_documents')!r}",
                "  - name: irs_chunks",
                "    description: 100%% verbatim IRS chunks",
                f"    search_sql: {sql.format(table='irs_chunks')!r}",
                f"    insert_sql: {insert.format(table='irs_chunks')!r}",
            ]
        ),
        encoding="utf-8",
    )
    from server.config import load_schema_config

    monkeypatch.setattr(mcp_server, "load_schema_config", lambda: load_schema_config(schema))
    assert [item["name"] for item in mcp_server.list_collections()] == [
        "irs_documents", "irs_chunks"
    ]

    doc = mcp_server.submit_entry(**base_submission(collection="irs_documents"))
    assert doc["status"] == "live"
    assert fake_store.entries[-1].collection == "irs_documents"

    chunk = mcp_server.submit_entry(
        **base_submission(content=CLEAN_CONTENT + " It is filed with the IRS.", collection="irs_chunks")
    )
    assert chunk["status"] == "live"
    assert fake_store.entries[-1].collection == "irs_chunks"

    # Collection selection is honoured; duplicate check searches all collections.
    assert len(mcp_server.search_kb("1099-NEC", collection="irs_documents")) == 1
    assert len(mcp_server.search_kb("1099-NEC", collection="irs_chunks")) == 1
    fake_store.similarity = 0.95
    duplicate = mcp_server.submit_entry(**base_submission(collection="irs_chunks"))
    assert duplicate["status"] == "skipped"
    assert duplicate["rule"] == "duplicate"


def test_search_irs_without_key_explains_fallback(fake_store, monkeypatch):
    monkeypatch.setattr(mcp_server, "settings", replace(settings, tavily_api_key=""))
    result = mcp_server.search_irs("Form 1099-NEC instructions")
    assert result[0]["query"].startswith("site:irs.gov ")
    assert "TAVILY_API_KEY" in result[0]["note"]


def test_search_irs_filters_to_irs_urls(fake_store, monkeypatch):
    monkeypatch.setattr(mcp_server, "settings", replace(settings, tavily_api_key="tvly-test"))
    body = json.dumps(
        {
            "results": [
                {"title": "IRS", "url": PAGE_URL, "content": "About Form 1099-NEC"},
                {"title": "Other", "url": "https://example.com/tax", "content": "ignore"},
            ]
        }
    ).encode("utf-8")

    class _Response:
        def read(self):
            return body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(mcp_server.urllib.request, "urlopen", lambda request, timeout: _Response())
    results = mcp_server.search_irs("1099-NEC")
    assert len(results) == 1
    assert results[0]["url"] == PAGE_URL


@pytest.mark.parametrize(
    ("action", "expected_status", "expected_added_by"),
    [("approve", "live", "human"), ("reject", "rejected", "auto")],
)
def test_review_entry_updates_pending_and_logs(
    fake_store, action, expected_status, expected_added_by
):
    add_live_entry(fake_store)
    mcp_server.submit_entry(**base_submission(content="A $1,000 penalty may apply.", score=0.92))
    pending = mcp_server.list_pending()
    assert len(pending) == 1

    result = mcp_server.review_entry(pending[0]["id"], action, notes="checked irs.gov")
    assert result["entry"]["status"] == expected_status
    assert fake_store.entries[-1].added_by == expected_added_by
    assert "checked irs.gov" in fake_store.entries[-1].notes
    assert fake_store.steps[-1].step == "review_entry"
    assert fake_store.steps[-1].result == expected_status


def test_review_entry_refuses_invalid_action_and_non_pending(fake_store):
    with pytest.raises(ValueError, match="approve"):
        mcp_server.review_entry(1, "maybe")
    with pytest.raises(ValueError, match="not exist"):
        mcp_server.review_entry(1, "approve")

    add_live_entry(fake_store)
    with pytest.raises(ValueError, match="not exist"):
        mcp_server.review_entry(1, "approve")


def test_run_report_summarizes_steps(fake_store):
    fake_store.log_step("run-abc", "load_gaps", "ok", "loaded=2")
    fake_store.log_step("run-abc", "submit_entry", "live", "rule=auto_live")
    fake_store.log_step("run-abc", "submit_entry", "pending", "rule=crucial_detail")
    report = mcp_server.run_report("run-abc")
    assert report["run_id"] == "run-abc"
    assert report["counts"] == {"ok": 1, "live": 1, "pending": 1}
    assert len(report["steps"]) == 3
