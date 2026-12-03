from pprint import pprint

from app.research.rag_service import generate_research_answer


def main():

    query = (
        "How can deep learning and computer vision "
        "improve real-time workplace safety monitoring?"
    )

    print("=" * 60)
    print("RESEARCHPILOT AI - RAG TEST")
    print("=" * 60)

    result = generate_research_answer(
        query=query,
        project_id=1,
        top_k=5
    )

    print("\nRESEARCH QUESTION:")
    print(result["query"])

    print("\nRETRIEVED PASSAGES:")
    print(result["retrieved_count"])

    print("\nGENERATED RESEARCH ANSWER:")
    print("-" * 60)
    print(result["answer"])

    print("\nSOURCES:")
    print("-" * 60)

    pprint(result["sources"], width=100)

    print("\nRAG TEST COMPLETED!")


if __name__ == "__main__":
    main()