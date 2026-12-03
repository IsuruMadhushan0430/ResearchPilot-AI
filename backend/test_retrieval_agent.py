from pprint import pprint

from app.agents.retrieval_agent import retrieve_research_papers
from app.database.session import SessionLocal

from app.research.paper_storage import (
    get_project_papers_with_ids
)


def main():

    project_id = 1

    print("=" * 65)
    print("RESEARCHPILOT AI - RETRIEVAL AGENT")
    print("=" * 65)

    db = SessionLocal()

    try:

        # Retrieve already-discovered papers from PostgreSQL.
        papers = get_project_papers_with_ids(
            db=db,
            project_id=project_id
        )

        print("\nPapers available:", len(papers))

        if not papers:
            print(
                "No papers found. Run the Discovery Agent "
                "and save its results first."
            )
            return

        # Process a maximum of 2 papers for this initial test.
        result = retrieve_research_papers(
            papers=papers,
            project_id=project_id,
            max_papers=2
        )

        print("\nRETRIEVAL SUMMARY")
        print("-" * 65)

        pprint(result, width=100)

        print("\nRETRIEVAL AGENT TEST COMPLETED!")

    finally:
        db.close()


if __name__ == "__main__":
    main()