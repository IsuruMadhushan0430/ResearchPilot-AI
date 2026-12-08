from fastapi.testclient import TestClient

from app.main import app
from app.database.session import SessionLocal
from app.models import ResearchProject, VerificationResult
from test_verification_agent import create_test_synthesis


PAPER_IDS = [2, 4, 5]


def main():
    db = SessionLocal()

    try:
        project = db.query(ResearchProject).first()

        if not project:
            raise RuntimeError("No research project found.")

        project_id = project.id

        synthesis = create_test_synthesis(db)
        synthesis["project_id"] = project_id

        before_counts = {}

        for paper_id in PAPER_IDS:
            before_counts[paper_id] = (
                db.query(VerificationResult)
                .filter(VerificationResult.paper_id == paper_id)
                .count()
            )

        print("Project ID:", project_id)
        print("Project title:", project.title)
        print("Verification records before:", before_counts)

    finally:
        db.close()

    print("\nSending HTTP request to Agent 6 API...")

    with TestClient(app) as client:
        response = client.post(
            f"/api/research/{project_id}/verify-synthesis",
            json=synthesis
        )

    print("HTTP status:", response.status_code)

    if response.status_code != 200:
        print("API error:", response.text)
        raise RuntimeError("Agent 6 API request failed.")

    result = response.json()
    verification = result["verification"]

    print("Overall status:", verification["overall_status"])
    print("Summary:", verification["summary"])

    print("\nEvidence verification:")

    for item in verification["evidence_reports"]:
        print(
            item["evidence_id"],
            "|",
            item["status"],
            "| Quote verified:",
            item["quote_verified"]
        )

    print("\nChecking PostgreSQL persistence...")

    db = SessionLocal()

    try:
        after_counts = {}

        for paper_id in PAPER_IDS:
            after_counts[paper_id] = (
                db.query(VerificationResult)
                .filter(VerificationResult.paper_id == paper_id)
                .count()
            )

        print("Verification records after:", after_counts)

        for paper_id in PAPER_IDS:
            difference = (
                after_counts[paper_id] - before_counts[paper_id]
            )

            print(
                f"Paper {paper_id}: "
                f"{difference} new verification record(s)"
            )

            assert difference == 1, (
                f"Expected one new record for paper {paper_id}, "
                f"but found {difference}."
            )

    finally:
        db.close()

    assert verification["summary"]["reports_persisted"] == 3

    print("\n" + "=" * 60)
    print("AGENT 6 API AND POSTGRESQL PERSISTENCE TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
