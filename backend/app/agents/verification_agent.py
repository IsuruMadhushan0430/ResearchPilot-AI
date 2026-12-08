import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from app.models import Paper, VerificationResult
from app.document_processing.extraction_storage import (
    EXTRACTION_DIR,
    load_extraction
)
from app.document_processing.chunk_storage import (
    CHUNK_DIR,
    load_chunks
)


CLAIM_FIELDS = [
    "similarities",
    "differences",
    "results_comparison",
    "contradictions",
    "common_limitations",
    "cross_study_research_gaps",
]


def normalize_text(value: str) -> str:
    """Normalize whitespace and case without changing wording."""
    return " ".join(value.casefold().split())


def load_json_file(path: Path) -> Any | None:
    """Safely load a JSON file."""
    if not path.exists():
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


def get_page_text(extraction: dict, page_number: int) -> str | None:
    """Return extracted text for a 1-based PDF page number."""
    pages = extraction.get("pages", [])

    for page in pages:
        if page.get("page_number") == page_number:
            return page.get("text", "")

    return None


def verify_quote_on_page(
    evidence_quote: str,
    page_text: str | None
) -> bool:
    """Check whether the normalized quotation occurs on its cited page."""
    if not evidence_quote or not page_text:
        return False

    return normalize_text(evidence_quote) in normalize_text(page_text)


def verify_quote_in_chunks(
    evidence_quote: str,
    page_number: int,
    chunks: list[dict] | None
) -> str:
    """
    Check whether the quotation occurs in a stored chunk on the cited page.

    This is an additional consistency check. Original extracted page text
    remains the primary source for quotation verification.
    """
    if chunks is None:
        return "not_available"

    matching_pages = [
        chunk for chunk in chunks
        if chunk.get("page_number") == page_number
    ]

    if not matching_pages:
        return "page_not_found_in_chunks"

    normalized_quote = normalize_text(evidence_quote)

    for chunk in matching_pages:
        chunk_text = normalize_text(chunk.get("text", ""))

        if normalized_quote and normalized_quote in chunk_text:
            return "verified"

    return "not_found_in_chunks"


def verify_paper_metadata(
    evidence: dict,
    paper: Paper | None
) -> dict:
    """Compare evidence metadata against the PostgreSQL paper record."""
    if paper is None:
        return {
            "status": "paper_not_found",
            "title_matches": False,
            "year_matches": False
        }

    evidence_title = evidence.get("paper_title") or ""
    database_title = paper.title or ""

    title_similarity = SequenceMatcher(
        None,
        normalize_text(evidence_title),
        normalize_text(database_title)
    ).ratio()

    evidence_year = evidence.get("publication_year")
    database_year = paper.publication_year

    title_matches = (
        bool(evidence_title)
        and title_similarity >= 0.90
    )

    year_matches = (
        evidence_year is None
        or database_year is None
        or evidence_year == database_year
    )

    verified = title_matches and year_matches

    return {
        "status": "verified" if verified else "mismatch",
        "title_matches": title_matches,
        "title_similarity": round(title_similarity, 3),
        "database_title": database_title,
        "evidence_title": evidence_title,
        "year_matches": year_matches,
        "database_year": database_year,
        "evidence_year": evidence_year
    }


def collect_comparative_claims(comparison: dict) -> list[dict]:
    """Collect claims from the structured comparison sections."""
    claims = []

    for field in CLAIM_FIELDS:
        items = comparison.get(field, [])

        if not isinstance(items, list):
            continue

        for index, item in enumerate(items):
            if isinstance(item, dict):
                claims.append({
                    "field": field,
                    "index": index,
                    "claim": item.get("claim", ""),
                    "evidence_ids": item.get("evidence_ids", []),
                    "citations": item.get("citations", [])
                })

            elif isinstance(item, str):
                claims.append({
                    "field": field,
                    "index": index,
                    "claim": item,
                    "evidence_ids": [],
                    "citations": []
                })

    conclusion = comparison.get("overall_conclusion")

    if isinstance(conclusion, dict):
        claims.append({
            "field": "overall_conclusion",
            "index": 0,
            "claim": conclusion.get("claim", ""),
            "evidence_ids": conclusion.get("evidence_ids", []),
            "citations": conclusion.get("citations", [])
        })

    elif isinstance(conclusion, str) and conclusion.strip():
        claims.append({
            "field": "overall_conclusion",
            "index": 0,
            "claim": conclusion,
            "evidence_ids": [],
            "citations": []
        })

    return claims


def verify_comparative_synthesis(
    synthesis_result: dict,
    db: Session,
    persist: bool = True,
    extraction_dir: Path | None = None,
    chunk_dir: Path | None = None
) -> dict:
    """
    Deterministically verify citations and evidence in Agent 5 output.

    Args:
        synthesis_result: Completed Comparative Synthesis Agent result.
        db: SQLAlchemy database session.
        persist: Whether to save per-paper verification reports.
        extraction_dir: Optional extraction directory override for testing.
        chunk_dir: Optional chunk directory override for testing.

    Semantic support is deliberately marked needs_review. Exact quotation
    matching does not establish that a quotation supports a claim.
    """

    if not isinstance(synthesis_result, dict):
        raise ValueError("Synthesis result must be a dictionary.")

    if synthesis_result.get("status") != "completed":
        raise ValueError(
            "Only completed Comparative Synthesis results can be verified."
        )

    sources = synthesis_result.get("sources")
    comparison = synthesis_result.get("comparison")

    if not isinstance(sources, list):
        raise ValueError("Synthesis result must contain a sources list.")

    if not isinstance(comparison, dict):
        raise ValueError("Synthesis result must contain a comparison object.")

    extraction_dir = extraction_dir or EXTRACTION_DIR
    chunk_dir = chunk_dir or CHUNK_DIR

    evidence_by_id = {}
    evidence_reports = []
    paper_reports = {}
    duplicate_evidence_ids = []

    # ---------------------------------------------------------
    # 1. Validate evidence IDs and evidence records
    # ---------------------------------------------------------

    for evidence in sources:
        if not isinstance(evidence, dict):
            continue

        evidence_id = evidence.get("evidence_id")

        if not isinstance(evidence_id, str) or not evidence_id.strip():
            evidence_reports.append({
                "evidence_id": None,
                "status": "invalid",
                "reason": "Missing or invalid evidence ID."
            })
            continue

        if evidence_id in evidence_by_id:
            duplicate_evidence_ids.append(evidence_id)
            continue

        evidence_by_id[evidence_id] = evidence

    # ---------------------------------------------------------
    # 2. Verify each evidence record against its original paper
    # ---------------------------------------------------------

    extraction_cache = {}
    chunk_cache = {}
    paper_cache = {}

    for evidence_id, evidence in evidence_by_id.items():
        paper_id = evidence.get("paper_id")
        page_number = evidence.get("page_number")
        evidence_quote = evidence.get("evidence_quote", "")

        record = {
            "evidence_id": evidence_id,
            "paper_id": paper_id,
            "page_number": page_number
        }

        reasons = []

        if not isinstance(paper_id, int):
            record["status"] = "invalid"
            record["reason"] = "Invalid or missing paper_id."
            evidence_reports.append(record)
            continue

        if paper_id not in paper_cache:
            paper_cache[paper_id] = (
                db.query(Paper)
                .filter(Paper.id == paper_id)
                .first()
            )

        paper = paper_cache[paper_id]

        metadata_result = verify_paper_metadata(evidence, paper)
        record["metadata_verification"] = metadata_result

        if metadata_result["status"] != "verified":
            reasons.append("Paper metadata could not be fully verified.")

        # Load original extraction.
        if paper_id not in extraction_cache:
            extraction_path = extraction_dir / f"{paper_id}.json"
            extraction_cache[paper_id] = load_json_file(extraction_path)

        extraction = extraction_cache[paper_id]

        page_text = None

        if not isinstance(page_number, int) or page_number < 1:
            record["page_verification"] = "invalid_page_number"
            reasons.append("Missing or invalid page number.")

        elif extraction is None:
            record["page_verification"] = "extraction_not_found"
            reasons.append("Original PDF extraction is unavailable.")

        else:
            page_text = get_page_text(extraction, page_number)

            if page_text is None:
                record["page_verification"] = "page_not_found"
                reasons.append("Cited page does not exist in the extraction.")
            else:
                record["page_verification"] = "verified"

        # Verify quotation against original extracted page.
        quote_verified = verify_quote_on_page(
            evidence_quote,
            page_text
        )

        record["quote_verified"] = quote_verified

        if not quote_verified:
            reasons.append(
                "Evidence quotation was not found on the cited PDF page."
            )

        # Check saved chunks independently.
        if paper_id not in chunk_cache:
            chunk_path = chunk_dir / f"{paper_id}.json"
            chunk_cache[paper_id] = load_json_file(chunk_path)

        chunks = chunk_cache[paper_id]

        chunk_status = verify_quote_in_chunks(
            evidence_quote,
            page_number if isinstance(page_number, int) else -1,
            chunks if isinstance(chunks, list) else None
        )

        record["chunk_verification"] = chunk_status

        if chunk_status not in ("verified", "not_available"):
            reasons.append(
                "Quotation was not confirmed in the stored chunks."
            )

        record["reasons"] = reasons

        if not reasons:
            record["status"] = "verified"
        elif quote_verified and record["page_verification"] == "verified":
            record["status"] = "partially_supported"
        else:
            record["status"] = "unsupported"

        evidence_reports.append(record)

        paper_report = paper_reports.setdefault(
            paper_id,
            {
                "paper_id": paper_id,
                "paper_title": paper.title if paper else None,
                "evidence": [],
                "claim_reports": [],
                "issues": []
            }
        )

        paper_report["evidence"].append(record)

    # ---------------------------------------------------------
    # 3. Validate citations and comparative claim references
    # ---------------------------------------------------------

    claim_reports = []

    for claim_record in collect_comparative_claims(comparison):
        evidence_ids = claim_record.get("evidence_ids") or []
        citations = claim_record.get("citations") or []

        if not isinstance(evidence_ids, list):
            evidence_ids = []

        if not isinstance(citations, list):
            citations = []

        valid_ids = [
            evidence_id for evidence_id in evidence_ids
            if evidence_id in evidence_by_id
        ]

        missing_ids = [
            evidence_id for evidence_id in evidence_ids
            if evidence_id not in evidence_by_id
        ]

        citation_issues = []

        for citation in citations:
            if not isinstance(citation, dict):
                citation_issues.append("Invalid citation object.")
                continue

            citation_evidence_id = citation.get("evidence_id")

            if citation_evidence_id not in evidence_by_id:
                citation_issues.append(
                    f"Unknown citation evidence ID: {citation_evidence_id}"
                )
                continue

            source = evidence_by_id[citation_evidence_id]

            if citation.get("paper_id") != source.get("paper_id"):
                citation_issues.append(
                    f"Paper ID mismatch for {citation_evidence_id}."
                )

            if (
                citation.get("page_number") is not None
                and citation.get("page_number") != source.get("page_number")
            ):
                citation_issues.append(
                    f"Page number mismatch for {citation_evidence_id}."
                )

        if not evidence_ids or not valid_ids:
            support_status = "unsupported"
            reason = "Claim has no valid evidence references."

        elif missing_ids or citation_issues:
            support_status = "unsupported"
            reason = "One or more evidence or citation references are invalid."

        else:
            support_status = "needs_review"
            reason = (
                "Citation references are structurally valid, but semantic "
                "claim support requires independent review."
            )

        claim_report = {
            "field": claim_record["field"],
            "index": claim_record["index"],
            "claim": claim_record["claim"],
            "evidence_ids": evidence_ids,
            "valid_evidence_ids": valid_ids,
            "missing_evidence_ids": missing_ids,
            "citation_issues": citation_issues,
            "claim_support_status": support_status,
            "reason": reason
        }

        claim_reports.append(claim_report)

        for evidence_id in valid_ids:
            paper_id = evidence_by_id[evidence_id].get("paper_id")

            if paper_id in paper_reports:
                paper_reports[paper_id]["claim_reports"].append(
                    claim_report
                )

    # ---------------------------------------------------------
    # 4. Attach duplicate ID and unreferenced evidence issues
    # ---------------------------------------------------------

    referenced_ids = {
        evidence_id
        for claim in claim_reports
        for evidence_id in claim["valid_evidence_ids"]
    }

    for paper_id, report in paper_reports.items():
        report["unreferenced_evidence_ids"] = [
            item["evidence_id"]
            for item in report["evidence"]
            if item["evidence_id"] not in referenced_ids
        ]

        if duplicate_evidence_ids:
            report["issues"].append({
                "type": "duplicate_evidence_ids",
                "evidence_ids": duplicate_evidence_ids
            })

    # ---------------------------------------------------------
    # 5. Calculate summary status
    # ---------------------------------------------------------

    evidence_verified = sum(
        item.get("status") == "verified"
        for item in evidence_reports
    )

    evidence_unsupported = sum(
        item.get("status") == "unsupported"
        for item in evidence_reports
    )

    claims_needing_review = sum(
        item["claim_support_status"] == "needs_review"
        for item in claim_reports
    )

    unsupported_claims = sum(
        item["claim_support_status"] == "unsupported"
        for item in claim_reports
    )

    if evidence_unsupported or unsupported_claims or duplicate_evidence_ids:
        overall_status = "partially_supported"
    elif claims_needing_review:
        overall_status = "needs_review"
    else:
        overall_status = "verified"

    # ---------------------------------------------------------
    # 6. Persist one verification report per paper
    # ---------------------------------------------------------

    persisted_count = 0

    if persist:
        try:
            for paper_id, report in paper_reports.items():
                evidence_items = report["evidence"]

                all_evidence_verified = all(
                    item["status"] == "verified"
                    for item in evidence_items
                )

                paper_has_unsupported_claim = any(
                    item["claim_support_status"] == "unsupported"
                    for item in report["claim_reports"]
                )

                paper_has_review_claim = any(
                    item["claim_support_status"] == "needs_review"
                    for item in report["claim_reports"]
                )

                if not all_evidence_verified or paper_has_unsupported_claim:
                    paper_status = "partially_supported"
                elif paper_has_review_claim:
                    paper_status = "needs_review"
                else:
                    paper_status = "verified"

                verification = VerificationResult(
                    paper_id=paper_id,
                    status=paper_status,
                    verified=(
                        paper_status == "verified"
                        and all_evidence_verified
                    ),
                    details=report
                )

                db.add(verification)
                persisted_count += 1

            db.commit()

        except Exception:
            db.rollback()
            raise

    return {
        "agent": "Citation & Evidence Verification Agent",
        "status": "completed",
        "overall_status": overall_status,
        "project_id": synthesis_result.get("project_id"),
        "research_question": synthesis_result.get("research_question"),
        "summary": {
            "total_evidence_records": len(evidence_reports),
            "verified_evidence_records": evidence_verified,
            "unsupported_evidence_records": evidence_unsupported,
            "duplicate_evidence_ids": duplicate_evidence_ids,
            "total_comparative_claims": len(claim_reports),
            "claims_needing_review": claims_needing_review,
            "unsupported_claims": unsupported_claims,
            "papers_processed": len(paper_reports),
            "reports_persisted": persisted_count
        },
        "evidence_reports": evidence_reports,
        "claim_reports": claim_reports,
        "paper_reports": list(paper_reports.values())
    }
