"""Stdio MCP server for KB Gap Learner (section 7 tools).

Run with: uv run python -m server.mcp_server
Only JSON-RPC is written to stdout; never print debug text here. All storage
goes through the KnowledgeStore Protocol; rules come from server/rules.py.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, replace
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from server.config import ROOT, load_schema_config, settings
from server.embeddings import embed_text
from server.rules import Decision, EntryProposal, decide_entry, is_irs_url, normalize_text
from server.store import (
    EntryInput,
    GapInput,
    KnowledgeStore,
    get_store,
)

mcp = MCPServer(
    "kb-gap-learner",
    instructions=(
        "irs.gov-backed knowledge base for unanswered 1099 tax questions. "
        "Fetch source pages with fetch_irs_page before submitting entries; "
        "submit_entry applies the server-side safety rules before writing."
    ),
)

store: KnowledgeStore = get_store()

MAX_FETCH_BYTES = 2_000_000
USER_AGENT = "kb-gap-learner/0.1 (irs.gov research)"
TAVILY_URL = "https://api.tavily.com/search"
MAX_GAPS_PER_RUN = 5
VALID_GAP_STATUSES = ("open", "processed", "skipped", "deferred_deadline")


def _record(value: Any) -> dict[str, Any]:
    return asdict(value) if hasattr(value, "__dataclass_fields__") else value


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


def _run_id() -> str:
    return uuid.uuid4().hex[:12]


def _combined_notes(notes: str | None, decision: Decision) -> str:
    parts = [part.strip() for part in (notes or "", decision.reason) if part and part.strip()]
    return " | ".join(parts)


@mcp.tool()
def load_gaps(path: str = "data/sample_gaps.json") -> dict[str, Any]:
    """Import unanswered questions from a sample JSON file."""
    target = Path(path)
    if not target.is_absolute():
        target = ROOT / target
    if not target.is_file():
        raise FileNotFoundError(f"Sample gaps file not found: {target}")

    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Sample gaps file must contain a JSON list of questions.")

    gaps: list[GapInput] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            gaps.append(GapInput(question=item.strip()))
        elif isinstance(item, dict) and str(item.get("question", "")).strip():
            gaps.append(
                GapInput(
                    question=str(item["question"]).strip(),
                    clean_question=item.get("clean_question"),
                    fallback_reply=item.get("fallback_reply"),
                )
            )
    created = store.add_gaps(gaps)
    run_id = _run_id()
    store.log_step(run_id, "load_gaps", "ok", f"loaded={len(created)}; source={target.name}")
    return {"loaded": len(created), "gaps": [_record(gap) for gap in created], "run_id": run_id}


@mcp.tool()
def list_open_gaps(limit: int = MAX_GAPS_PER_RUN) -> list[dict[str, Any]]:
    """Return unprocessed questions (maximum 5 per run)."""
    capped = max(1, min(int(limit), MAX_GAPS_PER_RUN))
    return [_record(gap) for gap in store.list_open_gaps(limit=capped)]


@mcp.tool()
def mark_gap(gap_id: int, status: str, reason: str = "") -> dict[str, Any]:
    """Record a skip or outcome for one unanswered question."""
    status = status.strip().lower()
    if status not in VALID_GAP_STATUSES:
        raise ValueError(f"status must be one of {VALID_GAP_STATUSES}.")
    store.mark_gap(gap_id, status, reason.strip() or None)
    run_id = _run_id()
    store.log_step(run_id, "mark_gap", status, reason, gap_id=gap_id)
    return {"gap_id": gap_id, "status": status, "reason": reason, "run_id": run_id}


@mcp.tool()
def list_collections() -> list[dict[str, str]]:
    """List the collections configured in schema.yaml."""
    return [
        {"name": item.name, "description": item.description}
        for item in load_schema_config()
    ]


@mcp.tool()
def search_kb(
    query: str, top_k: int = 5, collection: str | None = None
) -> list[dict[str, Any]]:
    """Find the most similar live knowledge-base entries for a query."""
    known = {item.name for item in load_schema_config()}
    if collection is not None and collection not in known:
        raise ValueError(
            f"Collection {collection!r} is not in schema.yaml. "
            f"Available: {', '.join(sorted(known))}."
        )
    embedding = embed_text(query)
    return [
        _record(entry)
        for entry in store.search_similar(embedding, top_k=top_k, collection=collection)
    ]


@mcp.tool()
def search_irs(query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Search irs.gov with Tavily, or explain the fallback when no key is set."""
    if not settings.tavily_api_key:
        return [
            {
                "note": "TAVILY_API_KEY is not set; use the host's web search restricted to site:irs.gov.",
                "query": f"site:irs.gov {query}",
            }
        ]

    payload = json.dumps(
        {
            "api_key": settings.tavily_api_key,
            "query": f"site:irs.gov {query}",
            "include_domains": ["irs.gov"],
            "max_results": max(1, min(int(limit), 10)),
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        TAVILY_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Tavily search failed: {exc}") from exc

    results = []
    for item in body.get("results", []):
        url = str(item.get("url", ""))
        if is_irs_url(url):
            results.append({"title": item.get("title", ""), "url": url, "snippet": item.get("content", "")})
    return results


@mcp.tool()
def fetch_irs_page(url: str) -> dict[str, Any]:
    """Fetch and store text from an https irs.gov page; refuse other domains."""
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
    store.save_page(final_url, text)
    return {
        "url": final_url,
        "requested_url": url,
        "text": text,
        "characters": len(text),
        "cached": True,
    }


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
    collection: str | None = None,
) -> dict[str, Any]:
    """Apply section 6 rules and save the server's decision.

    Fetched page text is read only from the store (populated by fetch_irs_page);
    the caller cannot supply page text directly. Duplicate checks search all
    collections; the named collection must exist in schema.yaml.
    """
    known_collections = [item.name for item in load_schema_config()]
    name = collection.strip() if isinstance(collection, str) else ""
    if name not in known_collections:
        raise ValueError(
            f"Collection {collection!r} is not in schema.yaml. "
            f"Available: {', '.join(known_collections)}."
        )
    collection = name

    urls = [url.strip() for url in source_urls if isinstance(url, str) and url.strip()]
    fetched_pages = {
        url: text
        for url in urls
        if (text := store.get_page(url)) is not None
    }
    proposal = EntryProposal(
        content=content,
        source_urls=urls,
        evidence=list(evidence),
        score=score,
        fetched_pages=fetched_pages,
        best_similarity=None,
        collection=collection,
        known_collections=known_collections,
    )

    # Check source, numbers and evidence before spending an embedding call.
    preliminary = decide_entry(proposal)
    embedding: list[float] | None = None
    similarity: float | None = None
    if preliminary.status == "rejected":
        decision = preliminary
    else:
        embedding = embed_text(f"{topic}\n{content}")
        nearest = store.search_similar(embedding, top_k=1)
        similarity = nearest[0].similarity if nearest else None
        decision = decide_entry(replace(proposal, best_similarity=similarity))

    run_id = _run_id()
    entry_id: int | None = None
    if decision.status in ("live", "pending", "rejected"):
        saved = store.save_entry(
            EntryInput(
                topic=topic,
                content=content,
                source_urls=urls,
                evidence=list(evidence),
                tax_year=tax_year,
                score=score,
                status=decision.status,
                added_by="auto",
                notes=_combined_notes(notes, decision),
                reason=f"{decision.rule}: {decision.reason}",
                collection=collection,
                embedding=embedding,
            )
        )
        entry_id = saved.id

    if gap_id is not None:
        gap_status = "skipped" if decision.status == "skipped" else "processed"
        store.mark_gap(gap_id, gap_status, decision.reason)

    detail = f"rule={decision.rule}; {decision.reason}"
    if similarity is not None:
        detail += f"; similarity={similarity:.4f}"
    store.log_step(run_id, "submit_entry", decision.status, detail, gap_id=gap_id)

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
    """Show the review queue of pending entries."""
    return [_record(entry) for entry in store.list_pending(limit=limit)]


@mcp.tool()
def review_entry(entry_id: int, action: str, notes: str = "") -> dict[str, Any]:
    """Approve or reject one pending entry, only on the user's instruction."""
    action = action.strip().lower()
    if action not in ("approve", "reject"):
        raise ValueError("action must be 'approve' or 'reject'.")

    entry = next(
        (item for item in store.list_pending(limit=1000) if item.id == entry_id),
        None,
    )
    if entry is None:
        raise ValueError(f"Pending entry {entry_id} does not exist.")

    status = "live" if action == "approve" else "rejected"
    added_by = "human" if action == "approve" else "auto"
    combined = " | ".join(
        part.strip() for part in (entry.notes or "", notes) if part and part.strip()
    )
    embedding = embed_text(f"{entry.topic}\n{entry.content}") if action == "approve" else None
    updated = store.review_entry(
        entry_id, status=status, added_by=added_by, notes=combined, embedding=embedding
    )
    run_id = _run_id()
    store.log_step(run_id, "review_entry", status, f"action={action}; {notes}", gap_id=None)
    return {"entry": _record(updated), "action": action, "run_id": run_id}


@mcp.tool()
def run_report(run_id: str) -> dict[str, Any]:
    """Summarize the audit steps recorded for one run."""
    steps = store.get_run(run_id)
    counts: dict[str, int] = {}
    for step in steps:
        counts[step.result] = counts.get(step.result, 0) + 1
    return {
        "run_id": run_id,
        "steps": [_record(step) for step in steps],
        "counts": counts,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
