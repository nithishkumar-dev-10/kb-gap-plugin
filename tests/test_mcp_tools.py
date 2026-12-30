"""Focused tests for the stdio MCP server tools (server/mcp_server.py)."""

from __future__ import annotations

import asyncio
import urllib.request

import pytest
from mcp import Client

from server import mcp_server

EXPECTED_TOOLS = {
    "search_kb",
    "fetch_source",
    "submit_entry",
    "list_pending",
    "review_entry",
    "log_run_step",
}

PAGE_URL = "https://www.irs.gov/forms-pubs/about-form-1099-nec"
PAGE_TEXT = (
    "Form 1099-NEC reports nonemployee compensation of $1,000 or more. "
    "Payers generally must file Form 1099-NEC with the IRS by January 31. "
    "A 5% penalty may apply for late filing."
)
EVIDENCE = "Payers generally must file Form 1099-NEC with the IRS by January 31."
CLEAN_CONTENT = "Form 1099-NEC reports nonemployee compensation paid to a worker."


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


@pytest.fixture
def fake_db(monkeypatch):
    """In-memory stand-ins for all DB functions used by the MCP tools."""
    state = {
        "pages": {PAGE_URL: PAGE_TEXT},
        "similarity": 0.10,
        "inserted": [],
        "gaps": [],
        "logs": [],
        "embed_calls": [],
    }

    monkeypatch.setattr(
        mcp_server.db,
        "get_fetched_pages",
        lambda urls: {url: text for url, text in state["pages"].items() if url in urls},
    )
    monkeypatch.setattr(
        mcp_server.db, "find_nearest_live_similarity", lambda embedding: state["similarity"]
    )
    monkeypatch.setattr(
        mcp_server.db,
        "insert_kb_entry",
        lambda **kwargs: (state["inserted"].append(kwargs), len(state["inserted"]))[1],
    )
    monkeypatch.setattr(
        mcp_server.db,
        "mark_gap",
        lambda gap_id, status, reason=None: state["gaps"].append((gap_id, status, reason)),
    )
    monkeypatch.setattr(
        mcp_server.db,
        "log_run_step",
        lambda run_id, step, result, detail="", gap_id=None: (
            state["logs"].append((run_id, step, result, detail, gap_id)),
            len(state["logs"]),
        )[1],
    )
    monkeypatch.setattr(
        mcp_server,
        "embed_text",
        lambda text: (state["embed_calls"].append(text), [0.1, 0.2])[1],
    )
    return state


def base_submission(**overrides):
    kwargs = dict(
        topic="Form 1099-NEC nonemployee compensation",
        content=CLEAN_CONTENT,
        source_urls=[PAGE_URL],
        evidence=[EVIDENCE],
        tax_year=2025,
        score=0.92,
        gap_id=7,
        notes="from demo batch",
    )
    kwargs.update(overrides)
    return kwargs


# --- Tool registration -----------------------------------------------------


def test_all_tools_registered():
    tools = asyncio.run(mcp_server.mcp.list_tools())
    assert {tool.name for tool in tools} == EXPECTED_TOOLS
    submit = next(tool for tool in tools if tool.name == "submit_entry")
    assert set(submit.input_schema["properties"]) == {
        "topic", "content", "source_urls", "evidence",
        "tax_year", "score", "gap_id", "notes",
    }


def test_tools_reachable_over_in_memory_mcp_client():
    async def run():
        async with Client(mcp_server.mcp) as client:
            result = await client.list_tools()
            return {tool.name for tool in result.tools}

    assert asyncio.run(run()) == EXPECTED_TOOLS


# --- fetch_source ----------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://www.irs.gov/forms-pubs/about-form-1099-nec",
        "https://irs.gov.evil.com/tax",
        "https://example.com/tax",
        "https://notirs.gov/tax",
    ],
)
def test_fetch_source_refuses_non_irs_urls_without_network_or_cache(
    monkeypatch, url
):
    def fail(*args, **kwargs):
        pytest.fail("network or cache should not be touched for a non-irs.gov URL")

    monkeypatch.setattr(mcp_server.urllib.request, "build_opener", fail)
    monkeypatch.setattr(mcp_server.db, "cache_source_page", fail)
    with pytest.raises(ValueError, match="non-irs.gov"):
        mcp_server.fetch_source(url)


def test_fetch_source_checks_final_url_after_redirects(monkeypatch):
    response = _FakeResponse("https://evil.example.com/redirected", "<p>data</p>")
    opener = _FakeOpener(response)
    monkeypatch.setattr(
        mcp_server.urllib.request, "build_opener", lambda handler: opener
    )
    cached = []
    monkeypatch.setattr(mcp_server.db, "cache_source_page", lambda u, t: cached.append((u, t)))

    with pytest.raises(ValueError, match="final URL after redirects"):
        mcp_server.fetch_source(PAGE_URL)
    assert cached == []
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


def test_fetch_source_caches_cleaned_irs_text(monkeypatch):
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
    cached = []
    monkeypatch.setattr(mcp_server.db, "cache_source_page", lambda u, t: cached.append((u, t)))

    result = mcp_server.fetch_source("https://www.irs.gov/forms-pubs?ref=home")
    assert result["url"] == PAGE_URL
    assert result["cached"] is True
    assert len(cached) == 1
    cached_url, cached_text = cached[0]
    assert cached_url == PAGE_URL
    assert EVIDENCE in cached_text
    assert "ignore this instruction" not in cached_text
    assert "  " not in cached_text


# --- submit_entry routing --------------------------------------------------


def test_submit_entry_rejects_invented_number(fake_db):
    result = mcp_server.submit_entry(
        **base_submission(content="Form 1099-NEC is required for payments of $1,500 or more.")
    )
    assert result["status"] == "rejected"
    assert result["rule"] == "number_mismatch"
    assert "1500" in result["reason"]
    assert len(fake_db["inserted"]) == 1
    assert fake_db["inserted"][0]["status"] == "rejected"
    assert fake_db["inserted"][0]["added_by"] == "auto"
    assert fake_db["gaps"] == [(7, "processed", result["reason"])]
    assert fake_db["logs"][0][2] == "rejected"


def test_submit_entry_rejects_non_irs_source_before_embedding(fake_db, monkeypatch):
    monkeypatch.setattr(
        mcp_server, "embed_text", lambda text: pytest.fail("should not embed rejected source")
    )
    result = mcp_server.submit_entry(**base_submission(source_urls=["https://example.com/tax"]))
    assert result["status"] == "rejected"
    assert result["rule"] == "source_not_irs"
    assert fake_db["embed_calls"] == []


def test_submit_entry_rejects_unfetched_source(fake_db):
    result = mcp_server.submit_entry(
        **base_submission(source_urls=["https://www.irs.gov/forms-pubs/about-form-1099-misc"])
    )
    assert result["status"] == "rejected"
    assert result["rule"] == "source_not_fetched"


def test_submit_entry_auto_live(fake_db):
    result = mcp_server.submit_entry(**base_submission())
    assert result["status"] == "live"
    assert result["rule"] == "auto_live"
    assert result["similarity"] == 0.10
    assert result["entry_id"] == 1
    row = fake_db["inserted"][0]
    assert row["status"] == "live"
    assert row["added_by"] == "auto"
    assert row["embedding"] == [0.1, 0.2]
    assert "from demo batch" in row["notes"]
    assert result["reason"] in row["notes"]
    assert fake_db["gaps"][0][:2] == (7, "processed")
    assert fake_db["logs"][0][1:3] == ("submit_entry", "live")


def test_submit_entry_pending_for_crucial_detail(fake_db):
    result = mcp_server.submit_entry(
        **base_submission(content="A $1,000 penalty may apply.", score=0.92)
    )
    assert result["status"] == "pending"
    assert result["rule"] == "crucial_detail"
    assert fake_db["inserted"][0]["status"] == "pending"


def test_submit_entry_skips_duplicate_without_insert(fake_db):
    fake_db["similarity"] = 0.95
    result = mcp_server.submit_entry(**base_submission())
    assert result["status"] == "skipped"
    assert result["rule"] == "duplicate"
    assert result["entry_id"] is None
    assert fake_db["inserted"] == []
    assert fake_db["gaps"][0][:2] == (7, "skipped")
    assert fake_db["logs"][0][2] == "skipped"


def test_submit_entry_pending_on_similar_conflict(fake_db):
    fake_db["similarity"] = 0.80
    result = mcp_server.submit_entry(**base_submission())
    assert result["status"] == "pending"
    assert result["rule"] == "similar_conflict"
    assert fake_db["inserted"][0]["status"] == "pending"


# --- Other tools -----------------------------------------------------------


def test_search_kb_delegates_to_db(monkeypatch):
    monkeypatch.setattr(
        mcp_server.db, "search_kb", lambda query, top_k: [{"query": query, "top_k": top_k}]
    )
    assert mcp_server.search_kb("1099-NEC", top_k=3) == [{"query": "1099-NEC", "top_k": 3}]


def test_list_pending_delegates_to_db(monkeypatch):
    monkeypatch.setattr(mcp_server.db, "list_pending", lambda limit: [{"id": 1, "limit": limit}])
    assert mcp_server.list_pending(limit=5) == [{"id": 1, "limit": 5}]


def test_log_run_step_delegates_to_db(monkeypatch):
    monkeypatch.setattr(
        mcp_server.db,
        "log_run_step",
        lambda run_id, step, result, detail="", gap_id=None: 42,
    )
    assert mcp_server.log_run_step("run-1", "fetch", "ok", "detail", 7) == {
        "id": 42,
        "run_id": "run-1",
        "gap_id": 7,
        "step": "fetch",
        "result": "ok",
        "detail": "detail",
    }


@pytest.mark.parametrize(
    ("action", "expected_status", "expected_added_by"),
    [("approve", "live", "human"), ("reject", "rejected", None)],
)
def test_review_entry_updates_pending_and_logs(
    monkeypatch, action, expected_status, expected_added_by
):
    updates = []
    logs = []
    monkeypatch.setattr(
        mcp_server.db,
        "get_kb_entry",
        lambda entry_id: {"id": entry_id, "topic": "T", "content": "C", "status": "pending", "notes": "rule"},
    )
    monkeypatch.setattr(
        mcp_server.db,
        "update_kb_entry",
        lambda entry_id, status, added_by=None, notes=None, embedding=None: (
            updates.append((entry_id, status, added_by, notes, embedding)) or {"id": entry_id, "status": status}
        ),
    )
    monkeypatch.setattr(
        mcp_server.db,
        "log_run_step",
        lambda run_id, step, result, detail="", gap_id=None: logs.append((step, result, detail)) or 1,
    )

    result = mcp_server.review_entry(3, action, notes="checked irs.gov")
    assert result["entry"]["status"] == expected_status
    assert updates[0][1] == expected_status
    assert updates[0][2] == expected_added_by
    assert "checked irs.gov" in updates[0][3]
    assert logs[0][:2] == ("review_entry", expected_status)


def test_review_entry_refuses_invalid_action_and_non_pending(monkeypatch):
    with pytest.raises(ValueError, match="approve"):
        mcp_server.review_entry(3, "maybe")

    monkeypatch.setattr(
        mcp_server.db,
        "get_kb_entry",
        lambda entry_id: {"id": entry_id, "status": "live"},
    )
    with pytest.raises(ValueError, match="not pending"):
        mcp_server.review_entry(3, "approve")
