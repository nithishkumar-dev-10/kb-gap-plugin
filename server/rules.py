"""Section 6 decision rules from docs/BUILD_PLAN.md.

Pure and deterministic: no model calls, no database access, no network I/O.
The caller provides the fetched irs.gov page text and the best similarity to a
live KB entry; this module only decides what the server should do with a
proposed entry. Checks run in the exact order of Section 6; first match wins.

A "skipped" decision means the proposal is a duplicate and must not be written
as a knowledge entry; the caller marks the gap question skipped instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Mapping, Sequence
from urllib.parse import urlparse

IRS_HOST = "irs.gov"

SCORE_REJECT_BELOW = 0.60
SCORE_AUTO_FROM = 0.85
SIMILARITY_CONFLICT_FROM = 0.75
SIMILARITY_DUPLICATE_FROM = 0.90

# Unsigned numeric literals, including comma grouping and optional decimals.
# Commas, currency signs and percent signs are stripped by normalization below.
_NUMBER_RE = re.compile(
    r"(?<![0-9A-Za-z_.,])(\d+(?:,\d{3})*(?:\.\d+)?)(?![0-9A-Za-z_.]|,\d)"
)

_CRUCIAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "dollar amount",
        re.compile(
            r"(?:\$\s*\d|\bUSD\s*\d|\b\d[\d,]*(?:\.\d+)?\s*(?:dollars|USD)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "percentage",
        re.compile(
            r"(?:\d[\d,]*(?:\.\d+)?\s*%|\b\d[\d,]*(?:\.\d+)?\s*(?:percent|percentage)\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "threshold",
        re.compile(r"\bthresholds?\b|\bminimums?\b|\bcutoffs?\b", re.IGNORECASE),
    ),
    (
        "limit",
        re.compile(r"\blimits?\b|\bcaps?\b|\bmaximums?\b", re.IGNORECASE),
    ),
    (
        "penalty",
        re.compile(r"\bpenalt(?:y|ies)\b|\bfines?\b", re.IGNORECASE),
    ),
)


@dataclass(frozen=True)
class EntryProposal:
    """Everything the rules need to judge one proposed knowledge-base entry."""

    content: str
    source_urls: Sequence[str] = ()
    evidence: Sequence[str] = ()
    score: float = 0.0
    # Maps final URLs fetched by our server to their extracted page text.
    # A source URL must be a key here to count as "fetched by the server".
    fetched_pages: Mapping[str, str] = field(default_factory=dict)
    # Highest cosine similarity to an existing live knowledge entry, or None.
    best_similarity: float | None = None
    # Collection chosen by the caller and the collection names in schema.yaml.
    # A missing or unknown collection must wait for human review.
    collection: str | None = None
    known_collections: Sequence[str] = ()


@dataclass(frozen=True)
class Decision:
    """Outcome of applying the Section 6 rules."""

    status: str  # live | pending | rejected | skipped
    rule: str  # stable identifier of the first matching row
    reason: str
    added_by: str | None = None  # "auto" only for live


def normalize_text(text: str) -> str:
    """Collapse whitespace so HTML/text-extraction differences do not break checks."""
    return re.sub(r"\s+", " ", text.replace("\u00a0", " ")).strip()


def extract_numbers(text: str) -> set[str]:
    """Return canonical numeric values found in text.

    Commas, currency prefixes/suffixes and percent signs do not affect the
    canonical value, so "USD 1,000" and "$1000.00" both become "1000", and
    "5%" and "5" both become "5".
    """
    numbers: set[str] = set()
    for match in _NUMBER_RE.finditer(text):
        raw = match.group(1).replace(",", "")
        try:
            value = Decimal(raw)
        except InvalidOperation:
            continue
        numbers.add(format(value.normalize(), "f"))
    return numbers


def is_irs_url(url: str) -> bool:
    """Allow only https URLs on irs.gov or its subdomains."""
    try:
        parsed = urlparse(url.strip())
        host = (parsed.hostname or "").lower().rstrip(".")
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and (host == IRS_HOST or host.endswith("." + IRS_HOST))
        and port in (None, 443)
        and not parsed.username
        and not parsed.password
    )


def crucial_category(text: str) -> str | None:
    """Return the first crucial detail category found in text, or None."""
    for label, pattern in _CRUCIAL_PATTERNS:
        if pattern.search(text):
            return label
    return None


def _check_range(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}.")
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {number}.")
    return number


def decide_entry(proposal: EntryProposal) -> Decision:
    """Apply the Section 6 decision rules in order; the first match wins."""
    score = _check_range("score", proposal.score)
    similarity = (
        None
        if proposal.best_similarity is None
        else _check_range("best_similarity", proposal.best_similarity)
    )

    # 1. Source is not on irs.gov or was not fetched by the server.
    urls = [url.strip() for url in proposal.source_urls if isinstance(url, str) and url.strip()]
    if not urls:
        return Decision("rejected", "source_not_irs", "No source URL provided.")
    for url in urls:
        if not is_irs_url(url):
            return Decision(
                "rejected", "source_not_irs", f"Source is not an https irs.gov URL: {url}"
            )
    for url in urls:
        if url not in proposal.fetched_pages:
            return Decision(
                "rejected", "source_not_fetched", f"Source was not fetched by the server: {url}"
            )

    page_text = normalize_text(" ".join(proposal.fetched_pages[url] for url in urls))
    entry_text = normalize_text(" ".join([proposal.content, *proposal.evidence]))

    # 2. A number in the entry is not on the fetched page.
    missing_numbers = sorted(extract_numbers(entry_text) - extract_numbers(page_text))
    if missing_numbers:
        return Decision(
            "rejected",
            "number_mismatch",
            "Number(s) not on the fetched page: " + ", ".join(missing_numbers),
        )

    # 3. An evidence sentence is not on the fetched page.
    evidence_sentences = [normalize_text(s) for s in proposal.evidence]
    evidence_sentences = [s for s in evidence_sentences if s]
    if not evidence_sentences:
        return Decision("rejected", "evidence_mismatch", "No evidence sentences provided.")
    page_lower = page_text.lower()
    for sentence in evidence_sentences:
        if sentence.lower() not in page_lower:
            preview = sentence[:120] + ("..." if len(sentence) > 120 else "")
            return Decision(
                "rejected",
                "evidence_mismatch",
                f"Evidence sentence not on the fetched page: {preview}",
            )

    # 4. Score below 0.60.
    if score < SCORE_REJECT_BELOW:
        return Decision(
            "rejected",
            "score_too_low_reject",
            f"Score {score:.2f} is below {SCORE_REJECT_BELOW:.2f}.",
        )

    # 5. Collection missing or not in schema.yaml.
    chosen = proposal.collection.strip() if isinstance(proposal.collection, str) else ""
    if not chosen:
        return Decision("pending", "collection_missing", "No collection selected.")
    if chosen not in proposal.known_collections:
        return Decision(
            "pending",
            "collection_unknown",
            f"Collection {chosen!r} is not in schema.yaml.",
        )

    # 6. Nearly identical to a live entry (similarity >= 0.90).
    if similarity is not None and similarity >= SIMILARITY_DUPLICATE_FROM:
        return Decision(
            "skipped",
            "duplicate",
            f"Similarity {similarity:.2f} is at or above {SIMILARITY_DUPLICATE_FROM:.2f}.",
        )

    # 7. Similar to a live entry (0.75 <= similarity < 0.90), possible conflict.
    if similarity is not None and similarity >= SIMILARITY_CONFLICT_FROM:
        return Decision(
            "pending",
            "similar_conflict",
            f"Similarity {similarity:.2f} may conflict with a live entry.",
        )

    # 8. Crucial: dollar amount, percentage, threshold, limit or penalty.
    category = crucial_category(entry_text)
    if category:
        return Decision(
            "pending", "crucial_detail", f"Crucial {category} requires human review."
        )

    # 9. Score below 0.85.
    if score < SCORE_AUTO_FROM:
        return Decision(
            "pending",
            "score_needs_review",
            f"Score {score:.2f} is below {SCORE_AUTO_FROM:.2f}.",
        )

    # 10. Otherwise live, added_by auto.
    return Decision(
        "live", "auto_live", f"All checks passed with score {score:.2f}.", added_by="auto"
    )
