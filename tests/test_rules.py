"""Unit tests for the Section 6 decision rules (server/rules.py)."""

from dataclasses import replace

import pytest

from server.rules import (
    EntryProposal,
    crucial_category,
    decide_entry,
    extract_numbers,
    is_irs_url,
    normalize_text,
)

PAGE_URL = "https://www.irs.gov/forms-pubs/about-form-1099-nec"
PAGE_TEXT = (
    "Form 1099-NEC reports nonemployee compensation of $1,000 or more. "
    "Payers generally must file Form 1099-NEC with the IRS by January 31. "
    "A 5% penalty may apply for late filing. "
    "The reporting threshold applies to payments made during the calendar year. "
    "There is no limit on the number of forms a payer may file."
)
EVIDENCE = "Payers generally must file Form 1099-NEC with the IRS by January 31."
CLEAN_CONTENT = "Form 1099-NEC reports nonemployee compensation paid to a worker."


def proposal(**overrides) -> EntryProposal:
    defaults = dict(
        content=CLEAN_CONTENT,
        source_urls=[PAGE_URL],
        evidence=[EVIDENCE],
        score=0.92,
        fetched_pages={PAGE_URL: PAGE_TEXT},
        best_similarity=0.10,
        collection="kb_entries",
        known_collections=("kb_entries", "irs_1099_docs"),
    )
    defaults.update(overrides)
    return EntryProposal(**defaults)


# --- Helpers ---------------------------------------------------------------


def test_extract_numbers_normalizes_commas_currency_and_percent():
    assert extract_numbers("USD 1,000, $1000.00, 1,000.50, 5%, 5 percent") == {
        "1000",
        "1000.5",
        "5",
    }
    assert extract_numbers("Form 1099-NEC for tax year 2025") == {"1099", "2025"}


def test_normalize_text_collapses_whitespace():
    assert normalize_text("  Payers\u00a0generally\n file  by   January 31. ") == (
        "Payers generally file by January 31."
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://irs.gov/forms-pubs/about-form-1099-nec",
        "https://www.irs.gov/forms-pubs/about-form-1099-nec",
        "https://www.irs.gov:443/forms-pubs/about-form-1099-nec",
    ],
)
def test_is_irs_url_allows_irs_and_subdomains(url):
    assert is_irs_url(url) is True


@pytest.mark.parametrize(
    "url",
    [
        "http://www.irs.gov/forms-pubs/about-form-1099-nec",
        "https://irs.gov.evil.com/tax",
        "https://notirs.gov/tax",
        "https://irs.gov:8443/tax",
        "https://user:pass@irs.gov/tax",
        "ftp://irs.gov/tax",
        "www.irs.gov/tax",
        "",
    ],
)
def test_is_irs_url_refuses_other_schemes_hosts_and_credentials(url):
    assert is_irs_url(url) is False


# --- Rule 1: source --------------------------------------------------------


def test_rule1_non_irs_source_rejected_even_when_other_rules_would_fire():
    decision = decide_entry(
        proposal(
            source_urls=["https://example.com/tax"],
            content="A $9,999 penalty applies.",
            evidence=["Invented sentence."],
            score=0.10,
            best_similarity=0.99,
        )
    )
    assert decision.status == "rejected"
    assert decision.rule == "source_not_irs"


def test_rule1_missing_source_rejected():
    decision = decide_entry(proposal(source_urls=[]))
    assert decision.status == "rejected"
    assert decision.rule == "source_not_irs"


def test_rule1_unfetched_source_rejected():
    decision = decide_entry(proposal(fetched_pages={}))
    assert decision.status == "rejected"
    assert decision.rule == "source_not_fetched"


def test_rule1_all_sources_must_be_fetched():
    other_irs_url = "https://www.irs.gov/forms-pubs/about-form-1099-misc"
    decision = decide_entry(
        proposal(source_urls=[PAGE_URL, other_irs_url], fetched_pages={PAGE_URL: PAGE_TEXT})
    )
    assert decision.status == "rejected"
    assert decision.rule == "source_not_fetched"


# --- Rule 2: numbers -------------------------------------------------------


def test_invented_number_is_rejected():
    decision = decide_entry(
        proposal(content="Form 1099-NEC is required for payments of $1,500 or more.")
    )
    assert decision.status == "rejected"
    assert decision.rule == "number_mismatch"
    assert "1500" in decision.reason


def test_rule2_invented_number_beats_evidence_score_and_similarity_rules():
    decision = decide_entry(
        proposal(
            content="A $9,999 penalty applies.",
            evidence=["Invented sentence."],
            score=0.10,
            best_similarity=0.99,
        )
    )
    assert decision.status == "rejected"
    assert decision.rule == "number_mismatch"


@pytest.mark.parametrize(
    "content",
    [
        "The payer reports 1,000 records.",
        "The payer reports 1000 records.",
        "The payer reports 1,000.00 records.",
    ],
)
def test_rule2_number_formatting_differences_do_not_reject(content):
    page = "The payer reports 1,000 records in 2025."
    decision = decide_entry(
        proposal(
            content=content,
            evidence=["The payer reports 1,000 records in 2025."],
            fetched_pages={PAGE_URL: page},
        )
    )
    assert decision.status == "live"
    assert decision.rule == "auto_live"


def test_rule2_currency_format_difference_passes_number_check_but_triggers_crucial():
    page = "Payment of USD 1,000 is reported."
    decision = decide_entry(
        proposal(
            content="Payment of $1,000 is reported.",
            evidence=["Payment of USD 1,000 is reported."],
            fetched_pages={PAGE_URL: page},
            best_similarity=0.10,
        )
    )
    assert decision.status == "pending"
    assert decision.rule == "crucial_detail"


def test_rule2_percent_format_difference_passes_number_check_but_triggers_crucial():
    page = "A 5 percent penalty may apply."
    decision = decide_entry(
        proposal(
            content="A 5% penalty may apply.",
            evidence=["A 5 percent penalty may apply."],
            fetched_pages={PAGE_URL: page},
            best_similarity=0.10,
        )
    )
    assert decision.status == "pending"
    assert decision.rule == "crucial_detail"


# --- Rule 3: evidence ------------------------------------------------------


def test_rule3_fabricated_evidence_rejected_and_beats_later_rules():
    decision = decide_entry(
        proposal(
            evidence=["The IRS automatically waives all filing requirements for nonemployee compensation."],
            score=0.10,
            best_similarity=0.99,
        )
    )
    assert decision.status == "rejected"
    assert decision.rule == "evidence_mismatch"


def test_rule3_missing_evidence_rejected():
    decision = decide_entry(proposal(evidence=[]))
    assert decision.status == "rejected"
    assert decision.rule == "evidence_mismatch"


def test_rule3_whitespace_and_case_differences_in_evidence_pass():
    decision = decide_entry(
        proposal(evidence=[EVIDENCE.replace(" ", "  \n").lower()])
    )
    assert decision.status == "live"
    assert decision.rule == "auto_live"


# --- Rule 4: score < 0.60 --------------------------------------------------


def test_rule4_score_below_060_rejected_before_similarity_and_crucial():
    decision = decide_entry(
        proposal(
            content="A $1,000 penalty applies.",
            score=0.59,
            best_similarity=0.99,
        )
    )
    assert decision.status == "rejected"
    assert decision.rule == "score_too_low_reject"


def test_rule4_boundary_score_060_is_not_rejected():
    decision = decide_entry(proposal(score=0.60, best_similarity=0.10))
    assert decision.status == "pending"
    assert decision.rule == "score_needs_review"


# --- Rule 5: collection missing or not in schema.yaml ------------------------


@pytest.mark.parametrize("collection", [None, "", "   "])
def test_rule5_missing_collection_pending_before_duplicate_and_crucial(collection):
    decision = decide_entry(
        proposal(
            collection=collection,
            content="A $1,000 penalty applies.",
            score=0.70,
            best_similarity=0.99,
        )
    )
    assert decision.status == "pending"
    assert decision.rule == "collection_missing"


@pytest.mark.parametrize("collection", ["unknown", "kb_entries; DROP TABLE x"])
def test_rule5_unknown_collection_pending_before_duplicate_and_crucial(collection):
    decision = decide_entry(
        proposal(
            collection=collection,
            content="A $1,000 penalty applies.",
            score=0.70,
            best_similarity=0.99,
        )
    )
    assert decision.status == "pending"
    assert decision.rule == "collection_unknown"
    assert "schema.yaml" in decision.reason


@pytest.mark.parametrize("collection", ["kb_entries", "irs_1099_docs"])
def test_rule5_valid_collection_passes_to_later_rules(collection):
    decision = decide_entry(proposal(collection=collection))
    assert decision.status == "live"
    assert decision.rule == "auto_live"


def test_rule5_missing_collection_does_not_beat_score_reject():
    decision = decide_entry(proposal(collection=None, score=0.59, best_similarity=0.99))
    assert decision.status == "rejected"
    assert decision.rule == "score_too_low_reject"


# --- Rule 6: duplicate -----------------------------------------------------


@pytest.mark.parametrize("similarity", [0.90, 0.95, 1.00])
def test_rule5_duplicate_skipped_before_conflict_crucial_and_score(similarity):
    decision = decide_entry(
        proposal(
            content="A $1,000 penalty applies.",
            score=0.70,
            best_similarity=similarity,
        )
    )
    assert decision.status == "skipped"
    assert decision.rule == "duplicate"
    assert decision.added_by is None


def test_rule5_boundary_08999_is_not_duplicate():
    decision = decide_entry(
        proposal(score=0.92, best_similarity=0.8999)
    )
    assert decision.status == "pending"
    assert decision.rule == "similar_conflict"


# --- Rule 7: similar / possible conflict -----------------------------------


@pytest.mark.parametrize("similarity", [0.75, 0.80, 0.8999])
def test_rule6_similar_entry_pending_before_crucial_and_score(similarity):
    decision = decide_entry(
        proposal(
            content="A $1,000 penalty applies.",
            score=0.70,
            best_similarity=similarity,
        )
    )
    assert decision.status == "pending"
    assert decision.rule == "similar_conflict"


def test_rule6_boundary_07499_is_not_conflict():
    decision = decide_entry(
        proposal(score=0.92, best_similarity=0.7499)
    )
    assert decision.status == "live"
    assert decision.rule == "auto_live"


# --- Rule 8: crucial details -----------------------------------------------


@pytest.mark.parametrize(
    ("content", "expected_category"),
    [
        ("A $1,000 payment is reported.", "dollar amount"),
        ("A 5% penalty may apply.", "percentage"),
        ("The reporting threshold applies.", "threshold"),
        ("There is no limit on the number of forms.", "limit"),
        ("A penalty may apply for late filing.", "penalty"),
    ],
)
def test_rule7_crucial_detail_pending_before_score_review(content, expected_category):
    assert crucial_category(content) == expected_category
    decision = decide_entry(proposal(content=content, score=0.70, best_similarity=0.10))
    assert decision.status == "pending"
    assert decision.rule == "crucial_detail"
    assert expected_category in decision.reason


# --- Rule 9: score < 0.85 --------------------------------------------------


@pytest.mark.parametrize("score", [0.60, 0.84])
def test_rule8_score_below_085_pending(score):
    decision = decide_entry(proposal(score=score, best_similarity=0.10))
    assert decision.status == "pending"
    assert decision.rule == "score_needs_review"


# --- Rule 10: live ---------------------------------------------------------


@pytest.mark.parametrize("score", [0.85, 0.92, 1.00])
@pytest.mark.parametrize("similarity", [None, 0.10, 0.7499])
def test_rule9_auto_live(score, similarity):
    decision = decide_entry(proposal(score=score, best_similarity=similarity))
    assert decision.status == "live"
    assert decision.added_by == "auto"
    assert decision.rule == "auto_live"


# --- Ordering and input validation -----------------------------------------


def test_first_match_wins_follows_exact_section_6_order():
    current = proposal(
        source_urls=["https://example.com/tax"],
        content="A $9,999 penalty applies.",
        evidence=["Invented sentence."],
        score=0.10,
        fetched_pages={},
        best_similarity=0.99,
        collection=None,
    )
    assert decide_entry(current).rule == "source_not_irs"

    current = replace(current, source_urls=[PAGE_URL])
    assert decide_entry(current).rule == "source_not_fetched"

    current = replace(current, fetched_pages={PAGE_URL: PAGE_TEXT})
    assert decide_entry(current).rule == "number_mismatch"

    current = replace(current, content="A $1,000 penalty applies.")
    assert decide_entry(current).rule == "evidence_mismatch"

    current = replace(current, evidence=[EVIDENCE])
    assert decide_entry(current).rule == "score_too_low_reject"

    current = replace(current, score=0.70)
    assert decide_entry(current).rule == "collection_missing"

    current = replace(current, collection="not_in_schema")
    assert decide_entry(current).rule == "collection_unknown"

    current = replace(current, collection="kb_entries")
    assert decide_entry(current).rule == "duplicate"

    current = replace(current, best_similarity=0.80)
    assert decide_entry(current).rule == "similar_conflict"

    current = replace(current, best_similarity=0.10)
    assert decide_entry(current).rule == "crucial_detail"

    current = replace(current, content=CLEAN_CONTENT)
    assert decide_entry(current).rule == "score_needs_review"

    current = replace(current, score=0.90)
    assert decide_entry(current).status == "live"
    assert decide_entry(current).added_by == "auto"


@pytest.mark.parametrize("score", [-0.01, 1.01, True, "0.9"])
def test_invalid_score_raises(score):
    with pytest.raises(ValueError):
        decide_entry(proposal(score=score))


@pytest.mark.parametrize("similarity", [-0.01, 1.01, True, "0.9"])
def test_invalid_similarity_raises(similarity):
    with pytest.raises(ValueError):
        decide_entry(proposal(best_similarity=similarity))
