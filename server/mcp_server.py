"""Stdio MCP server for KB Gap Learner.

Run with: uv run python -m server.mcp_server
Only JSON-RPC is written to stdout; never print debug text here.
"""

from __future__ import annotations

import urllib.error
import urllib.request
import uuid
from dataclasses import replace
from html.parser import HTMLParser
from typing import Any

from mcp.server.mcpserver import MCPServer

from server import db
from server.embeddings import embed_text
from server.rules import Decision, EntryProposal, decide_entry, is_irs_url, normalize_text

mcp = MCPServer(
    "kb-gap-learner",
    instructions=(
        "irs.gov-backed knowledge base for unanswered 1099 tax questions. "
        "Fetch source pages with fetch_source before submitting entries; "
        "submit_entry applies the server-side safety rules before writing."
    ),
)

MAX_FETCH_BYTES = 2_000_000
USER_AGENT = "kb-gap-learner/0.1 (irs.gov research)"


class _IRSRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse any redirect that leaves irs.gov before requesting the next hop."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not is_irs_url(newurl):
            raise ValueError(f"Refused redirect to a non-irs.gov URL: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _TextExtractor(HTMLParser):
    """Strip HTML markup and script/style blocks into readable page text."""

    SKIP_TAGS = {"script", "style", "noscript", "template"}
    BLOCK_TAGS = {
        "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4",
        "section", "article", "td", "th",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
        elif tag in self.BLOCK_TAGS:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1
        elif tag in self.BLOCK_TAGS:
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.parts.append(data)

    def text(self) -> str:
        return normalize_text(" ".join(self.parts))


def clean_html(html: str) -> str:
    """Return normalized text from an irs.gov HTML page."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return parser.text()


@mcp.tool()
def search_kb(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Find the most similar live knowledge-base entries for a query."""
    return db.search_kb(query, top_k=top_k)


@mcp.tool()
def fetch_source(url: str) -> dict[str, Any]:
    """Fetch and cache text from an https irs.gov page; refuse all other domains."""
    if not is_irs_url(url):
        raise ValueError(f"Refused to fetch non-irs.gov URL: {url}")

    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    opener = urllib.request.build_opener(_IRSRedirectHandler())
    try:
        with opener.open(request, timeout=30) as response:
            final_url = response.geturl()
            if not is_irs_url(final_url):
                raise ValueError(f"Refused final URL after redirects: {final_url}")
            content_type = response.headers.get("Content-Type", "")
            if "html" not in content_type.lower() and "text" not in content_type.lower():
                raise ValueError(f"Unsupported content type: {content_type}")
            charset = response.headers.get_content_charset() or "utf-8"
            raw = response.read(MAX_FETCH_BYTES).decode(charset, errors="replace")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not fetch {url}: {exc}") from exc

    text = clean_html(raw)
    db.cache_source_page(final_url, text)
    return {
        "url": final_url,
        "requested_url": url,
        "text": text,
        "characters": len(text),
        "cached": True,
    }


def _combined_notes(notes: str | None, decision: Decision) -> str:
    parts = [part.strip() for part in (notes or "", decision.reason) if part and part.strip()]
    return " | ".join(parts)


@mcp.tool()
def submit_entry(
    topic: str,
    content: str,
    source_urls: list[str],
    evidence: list[str],
    tax_year: int | None = None,
    score: float = 0.0,
    gap_id: int | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Apply the Section 6 rules to a proposed entry and save the server's decision.

    Page text is read only from source_pages (populated by fetch_source); the
    caller cannot supply page text directly.
    """
    urls = [url.strip() for url in source_urls if isinstance(url, str) and url.strip()]
    fetched_pages = db.get_fetched_pages(urls)
    proposal = EntryProposal(
        content=content,
        source_urls=urls,
        evidence=list(evidence),
        score=score,
        fetched_pages=fetched_pages,
        best_similarity=None,
    )

    # Check source, numbers and evidence before spending an embedding call.
    preliminary = decide_entry(proposal)
    embedding: list[float] | None = None
    similarity: float | None = None
    if preliminary.status == "rejected":
        decision = preliminary
    else:
        embedding = embed_text(f"{topic}\n{content}")
        similarity = db.find_nearest_live_similarity(embedding)
        decision = decide_entry(replace(proposal, best_similarity=similarity))

    run_id = uuid.uuid4().hex[:12]
    entry_notes = _combined_notes(notes, decision)
    entry_id: int | None = None
    if decision.status in ("live", "pending", "rejected"):
        entry_id = db.insert_kb_entry(
            topic=topic,
            content=content,
            source_urls=urls,
            evidence=list(evidence),
            tax_year=tax_year,
            score=score,
            status=decision.status,
            added_by="auto",
            notes=entry_notes,
            embedding=embedding,
        )

    if gap_id is not None:
        gap_status = "skipped" if decision.status == "skipped" else "processed"
        db.mark_gap(gap_id, gap_status, decision.reason)

    detail = f"rule={decision.rule}; {decision.reason}"
    if similarity is not None:
        detail += f"; similarity={similarity:.4f}"
    db.log_run_step(run_id, "submit_entry", decision.status, detail, gap_id=gap_id)

    return {
        "status": decision.status,
        "rule": decision.rule,
        "reason": decision.reason,
        "entry_id": entry_id,
        "similarity": similarity,
        "gap_id": gap_id,
        "run_id": run_id,
    }


@mcp.tool()
def list_pending(limit: int = 20) -> list[dict[str, Any]]:
    """List pending entries awaiting human approval or rejection."""
    return db.list_pending(limit=limit)


@mcp.tool()
def review_entry(entry_id: int, action: str, notes: str = "") -> dict[str, Any]:
    """Approve or reject one pending entry on the user's instruction."""
    action = action.strip().lower()
    if action not in ("approve", "reject"):
        raise ValueError("action must be 'approve' or 'reject'.")

    entry = db.get_kb_entry(entry_id)
    if entry is None:
        raise ValueError(f"Entry {entry_id} does not exist.")
    if entry["status"] != "pending":
        raise ValueError(f"Entry {entry_id} is '{entry['status']}', not pending.")

    status = "live" if action == "approve" else "rejected"
    added_by = "human" if action == "approve" else None
    updated_notes = " | ".join(
        part.strip() for part in (entry.get("notes") or "", notes) if part and part.strip()
    )
    embedding = embed_text(f"{entry['topic']}\n{entry['content']}") if action == "approve" else None
    updated = db.update_kb_entry(
        entry_id,
        status=status,
        added_by=added_by,
        notes=updated_notes,
        embedding=embedding,
    )
    run_id = uuid.uuid4().hex[:12]
    db.log_run_step(run_id, "review_entry", status, f"action={action}; {notes}", gap_id=None)
    return {"entry": updated, "action": action, "run_id": run_id}


@mcp.tool()
def log_run_step(
    run_id: str,
    step: str,
    result: str,
    detail: str = "",
    gap_id: int | None = None,
) -> dict[str, Any]:
    """Append one audit row to run_log."""
    log_id = db.log_run_step(run_id, step, result, detail=detail, gap_id=gap_id)
    return {
        "id": log_id,
        "run_id": run_id,
        "gap_id": gap_id,
        "step": step,
        "result": result,
        "detail": detail,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
