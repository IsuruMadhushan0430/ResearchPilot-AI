from app.research.paper_discovery import discover_papers


def main():
    query = "deep learning workplace safety monitoring"

    print("\nSearching OpenAlex...")
    print("Research topic:", query)

    try:
        result = discover_papers(query, limit=10)

        print("\nTotal matching records:", result["total_results"])
        print("Papers returned:", result["returned_results"])

        for index, paper in enumerate(result["papers"], start=1):
            print("\n" + "=" * 60)
            print(f"Paper {index}")
            print("Title:", paper["title"])
            print("Authors:", paper["authors"])
            print("Year:", paper["publication_year"])
            print("DOI:", paper["doi"])
            print("Open access:", paper["is_open_access"])
            print("PDF:", paper["pdf_url"])

            if paper["abstract"]:
                print("Abstract:", paper["abstract"][:300], "...")

    except Exception as error:
        print("\nDiscovery failed:", error)


if __name__ == "__main__":
    main()