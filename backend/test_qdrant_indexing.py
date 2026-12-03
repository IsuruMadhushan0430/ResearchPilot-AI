from app.vectorstore.paper_indexer import index_paper_chunks
from app.vectorstore.qdrant_store import client
from app.core.config import QDRANT_COLLECTION


def main():

    print("Starting Qdrant indexing test...")

    result = index_paper_chunks(
        paper_id=1,
        project_id=1,
        chunks_file="storage/chunks/1.json",
        paper_title="Research Paper Test"
    )

    print("\nIndexing result:")
    print(result)

    print("\nChecking Qdrant collection...")

    collection = client.get_collection(
        collection_name=QDRANT_COLLECTION
    )

    print("Collection:", QDRANT_COLLECTION)
    print("Stored points:", collection.points_count)

    print("\nQdrant indexing test completed!")


if __name__ == "__main__":
    main()