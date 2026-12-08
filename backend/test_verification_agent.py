from copy import deepcopy

from app.database.session import SessionLocal
from app.models import Paper
from app.document_processing.extraction_storage import load_extraction
from app.document_processing.chunk_storage import load_chunks
from app.agents.verification_agent import (
    verify_comparative_synthesis,
    normalize_text
)


PAPER_IDS = [2, 4, 5]


def create_real_evidence(db, paper_id):
    paper = db.query(Paper).filter(
        Paper.id == paper_id
    ).first()

    if not paper:
        raise RuntimeError(f"Paper {paper_id} not found.")

    extraction = load_extraction(paper_id)
    chunks = load_chunks(paper_id)

    if not extraction or not chunks:
        raise RuntimeError(
            f"Missing extraction or chunks for paper {paper_id}."
        )

    pages = {
        page["page_number"]: page.get("text", "")
        for page in extraction.get("pages", [])
    }

    selected_quote = None
    selected_page = None

    # Find an actual phrase shared by a stored chunk
    # and its corresponding original extracted page.
    for chunk in chunks:
        page_number = chunk.get("page_number")
        page_text = pages.get(page_number, "")
        chunk_words = chunk.get("text", "").split()

        for start in range(len(chunk_words)):
            quote = " ".join(chunk_words[start:start + 12])

            if len(quote.split()) < 8:
                continue

            if normalize_text(quote) in normalize_text(page_text):
                selected_quote = quote
                selected_page = page_number
                break

        if selected_quote:
            break

    if not selected_quote:
        raise RuntimeError(
            f"Could not find a matching quote for paper {paper_id}."
        )

    evidence_id = f"P{paper_id}_TEST001"

    return {
        "evidence_id": evidence_id,
        "paper_id": paper.id,
        "paper_title": paper.title,
        "publication_year": paper.publication_year,
        "category": "test_evidence",
        "claim": "Test evidence extracted from the original paper.",
        "evidence_quote": selected_quote,
        "evidence_origin": "test_fixture",
        "source_number": paper_id,
        "page_number": selected_page,
        "similarity_score": 0.95
    }


def create_test_synthesis(db):
    sources = [
        create_real_evidence(db, paper_id)
        for paper_id in PAPER_IDS
    ]

    evidence_ids = [
        item["evidence_id"]
        for item in sources
    ]

    citations = [
        {
            "evidence_id": item["evidence_id"],
            "paper_id": item["paper_id"],
            "paper_title": item["paper_title"],
            "publication_year": item["publication_year"],
            "page_number": item["page_number"]
        }
        for item in sources
    ]

    return {
        "agent": "Comparative Synthesis Agent",
        "status": "completed",
        "project_id": 1,
        "research_question": (
            "What deep learning techniques are used for "
            "workplace safety monitoring?"
        ),
        "papers_compared": len(sources),
        "sources": sources,
        "comparison": {
            "similarities": [
                {
                    "claim": (
                        "The studies investigate deep learning "
                        "approaches to workplace safety monitoring."
                    ),
                    "evidence_ids": evidence_ids,
                    "citations": citations
                }
            ],
            "differences": [],
            "results_comparison": [],
            "contradictions": [],
            "common_limitations": [],
            "cross_study_research_gaps": [],
            "overall_conclusion": "",
            "evidence_quality_notes": []
        }
    }


def main():
    db = SessionLocal()

    try:
        print("=" * 65)
        print("AGENT 6 - DETERMINISTIC VERIFICATION TESTS")
        print("=" * 65)

        synthesis = create_test_synthesis(db)

        # --------------------------------------------------
        # TEST 1: Valid evidence from all three real papers
        # --------------------------------------------------

        print("\nTEST 1: Valid original evidence")

        result = verify_comparative_synthesis(
            synthesis,
            db,
            persist=False
        )

        print("Overall status:", result["overall_status"])
        print("Summary:", result["summary"])

        for item in result["evidence_reports"]:
            print(
                item["evidence_id"],
                "| Status:", item["status"],
                "| Quote:", item["quote_verified"],
                "| Page:", item["page_verification"],
                "| Chunks:", item["chunk_verification"]
            )

        assert len(result["evidence_reports"]) == 3
        assert result["summary"]["verified_evidence_records"] == 3
        assert result["claim_reports"][0]["claim_support_status"] == "needs_review"

        print("TEST 1 PASSED")

        # --------------------------------------------------
        # TEST 2: Fabricated quotation
        # --------------------------------------------------

        print("\nTEST 2: Fabricated quotation")

        bad_quote_synthesis = deepcopy(synthesis)

        bad_quote_synthesis["sources"][0]["evidence_quote"] = (
            "This fabricated quotation does not exist "
            "in the original research paper."
        )

        result = verify_comparative_synthesis(
            bad_quote_synthesis,
            db,
            persist=False
        )

        bad_quote_report = result["evidence_reports"][0]

        print("Quote verified:", bad_quote_report["quote_verified"])
        print("Evidence status:", bad_quote_report["status"])
        print("Reasons:", bad_quote_report["reasons"])

        assert bad_quote_report["quote_verified"] is False
        assert bad_quote_report["status"] == "unsupported"

        print("TEST 2 PASSED")

        # --------------------------------------------------
        # TEST 3: Unknown citation evidence ID
        # --------------------------------------------------

        print("\nTEST 3: Unknown citation reference")

        bad_citation_synthesis = deepcopy(synthesis)

        bad_citation_synthesis["comparison"]["similarities"][0][
            "evidence_ids"
        ].append("UNKNOWN_EVIDENCE_999")

        bad_citation_synthesis["comparison"]["similarities"][0][
            "citations"
        ].append({
            "evidence_id": "UNKNOWN_EVIDENCE_999",
            "paper_id": 999,
            "page_number": 1
        })

        result = verify_comparative_synthesis(
            bad_citation_synthesis,
            db,
            persist=False
        )

        claim = result["claim_reports"][0]

        print("Claim status:", claim["claim_support_status"])
        print("Missing IDs:", claim["missing_evidence_ids"])
        print("Citation issues:", claim["citation_issues"])

        assert claim["claim_support_status"] == "unsupported"
        assert "UNKNOWN_EVIDENCE_999" in claim["missing_evidence_ids"]

        print("TEST 3 PASSED")

        # --------------------------------------------------
        # TEST 4: Duplicate evidence ID
        # --------------------------------------------------

        print("\nTEST 4: Duplicate evidence ID")

        duplicate_synthesis = deepcopy(synthesis)

        duplicate_synthesis["sources"].append(
            deepcopy(duplicate_synthesis["sources"][0])
        )

        result = verify_comparative_synthesis(
            duplicate_synthesis,
            db,
            persist=False
        )

        print(
            "Duplicate IDs:",
            result["summary"]["duplicate_evidence_ids"]
        )
        print("Overall status:", result["overall_status"])

        assert (
            result["summary"]["duplicate_evidence_ids"]
            == [synthesis["sources"][0]["evidence_id"]]
        )

        print("TEST 4 PASSED")

        # --------------------------------------------------
        # FINAL RESULT
        # --------------------------------------------------

        print("\n" + "=" * 65)
        print("ALL FOUR AGENT 6 TESTS PASSED")
        print("Database persistence: DISABLED")
        print("Ollama calls: NONE")
        print("=" * 65)

    finally:
        db.close()


if __name__ == "__main__":
    main()
