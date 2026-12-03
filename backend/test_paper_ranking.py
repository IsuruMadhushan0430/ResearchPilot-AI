from app.research.paper_discovery import discover_papers


def main():
    query = "deep learning workplace safety monitoring"

    print("\nResearchPilot AI - Paper Ranking Test")
    print("=" * 60)

    result = discover_papers(query, limit=10)

    print("Research query:", query)
    print("Papers retrieved:", result["returned_results"])

    for paper in result["papers"]:
        print("\n" + "-" * 60)
        print(f"Rank: {paper['rank']}")
        print(f"Title: {paper['title']}")
        print(f"Year: {paper['publication_year']}")
        print(f"Relevance score: {paper['relevance_score']}/100")
        print(f"DOI: {paper['doi']}")

    print("\n[SUCCESS] Paper ranking completed!")


if __name__ == "__main__":
    main()