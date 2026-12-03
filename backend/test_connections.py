from app.database.postgres import test_postgres_connection
from app.vectorstore.qdrant_store import (
    initialize_qdrant,
    test_qdrant_connection
)


def main():
    print("\nTesting ResearchPilot AI database connections...\n")

    try:
        result = test_postgres_connection()
        print(f"[SUCCESS] PostgreSQL connected. Test result: {result}")
    except Exception as error:
        print(f"[FAILED] PostgreSQL: {error}")

    try:
        collections = test_qdrant_connection()
        print("[SUCCESS] Qdrant connected.")

        collection = initialize_qdrant()
        print("[SUCCESS] Qdrant collection initialized.")
        print(f"Collection: research_chunks")
        print(f"Points: {collection.points_count}")

    except Exception as error:
        print(f"[FAILED] Qdrant: {error}")


if __name__ == "__main__":
    main()