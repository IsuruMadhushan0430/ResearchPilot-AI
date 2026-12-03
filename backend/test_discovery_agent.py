from pprint import pprint

from app.agents.planning_agent import create_research_plan

from app.agents.discovery_agent import (
    discover_research_papers
)


def main():

    research_question = (
        "How can deep learning and computer vision "
        "improve real-time workplace safety monitoring?"
    )

    print("=" * 65)
    print("RESEARCHPILOT AI - DISCOVERY AGENT")
    print("=" * 65)

    # Step 1: Generate research plan.
    print("\nSTEP 1: Planning Agent")

    planning_result = create_research_plan(
        research_question
    )

    print("Planning completed!")

    print("\nGenerated search queries:")

    for query in planning_result["plan"]["search_queries"]:
        print("-", query)

    # Step 2: Discover academic papers.
    print("\nSTEP 2: Discovery Agent")

    discovery_result = discover_research_papers(
        planning_result=planning_result,
        limit_per_query=5,
        max_total_papers=25
    )

    print("\nDISCOVERY SUMMARY")
    print("-" * 65)

    print("Agent:", discovery_result["agent"])
    print("Status:", discovery_result["status"])

    print(
        "Successful searches:",
        discovery_result["successful_searches"]
    )

    print(
        "Failed searches:",
        discovery_result["failed_searches"]
    )

    print(
        "Unique papers:",
        discovery_result["unique_papers_found"]
    )

    # Step 3: Display discovered papers.
    print("\nDISCOVERED PAPERS")
    print("-" * 65)

    for index, paper in enumerate(
        discovery_result["papers"],
        start=1
    ):

        print(f"\nPaper {index}")

        print("Title:", paper.get("title"))
        print("Authors:", paper.get("authors"))
        print("Year:", paper.get("publication_year"))
        print("DOI:", paper.get("doi"))

        print(
            "Relevance:",
            paper.get("relevance_score")
        )

        print("PDF:", paper.get("pdf_url"))

    if discovery_result["errors"]:
        print("\nSEARCH ERRORS:")
        pprint(discovery_result["errors"])

    print("\nDISCOVERY AGENT TEST COMPLETED!")


if __name__ == "__main__":
    main()