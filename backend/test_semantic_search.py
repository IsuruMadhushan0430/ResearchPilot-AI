from pprint import pprint

from app.vectorstore.semantic_search import (
    search_relevant_chunks
)


def main():

    query = (
        "How can deep learning improve "
        "real-time workplace safety monitoring?"
    )

    print("ResearchPilot AI - Semantic Search")
    print("-----------------------------------")

    result = search_relevant_chunks(
        query=query,
        project_id=1,
        limit=5,
        score_threshold=0.30
    )

    print("\nSearch query:")
    print(result["query"])

    print("\nTotal results:")
    print(result["total_results"])

    for index, item in enumerate(result["results"], start=1):

        print(f"\n========== RESULT {index} ==========")

        print("Paper:", item["paper_title"])
        print("Paper ID:", item["paper_id"])
        print("Page:", item["page_number"])
        print("Chunk:", item["chunk_id"])
        print("Similarity:", item["similarity_score"])

        print("\nRelevant passage:")
        print(item["text"][:700])


if __name__ == "__main__":
    main()