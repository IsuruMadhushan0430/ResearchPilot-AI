from app.database.session import SessionLocal
from app.research.paper_discovery import discover_papers
from app.research.paper_storage import save_papers_to_project


def main():
    db = SessionLocal()

    try:
        project_id = 1
        query = "deep learning workplace safety monitoring"

        print("Discovering academic papers...")

        result = discover_papers(query, limit=10)

        print("Discovered:", result["returned_results"])

        print("\nSaving papers to PostgreSQL...")

        storage_result = save_papers_to_project(
            db=db,
            project_id=project_id,
            discovered_papers=result["papers"]
        )

        print("\nStorage results")
        print("-" * 40)
        print("New papers saved:", storage_result["saved"])
        print("Existing papers:", storage_result["duplicates"])
        print("New project links:", storage_result["linked_to_project"])

        print("\n[SUCCESS] Paper storage completed!")

    except Exception as error:
        print("\n[ERROR]", error)

    finally:
        db.close()


if __name__ == "__main__":
    main()