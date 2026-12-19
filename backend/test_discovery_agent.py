
from pprint import pprint

from app.agents.planning_agent import create_research_plan
from app.agents.discovery_agent import discover_research_papers


def get_diagnostic_label(paper):
    """
    Preliminary diagnostic label based on ranking components.
    This is not an actual relevance classification.
    """

    core = paper.get("content_relevance", 0)
    supporting = paper.get("supporting_relevance", 0)

    if core >= 15:
        return "Strong core keyword match"

    if supporting > core:
        return "Mostly supporting-topic match"

    if core >= 8:
        return "Moderate core keyword match"

    return "Weak keyword match"


def main():

    research_question = (
        "How can deep learning and computer vision "
        "improve real-time workplace safety monitoring?"
    )

    print("=" * 75)
    print("RESEARCHPILOT AI - DISCOVERY DIAGNOSTIC TEST")
    print("=" * 75)

    # Step 1: Planning Agent.
    print("\nSTEP 1: Planning Agent")

    planning_result = create_research_plan(
        research_question
    )

    print("Planning completed!")

    print("\nGenerated research objective:")
    print(
        planning_result["plan"].get(
            "research_objective"
        )
    )

    print("\nGenerated search queries:")

    for query in planning_result["plan"]["search_queries"]:
        print("-", query)

    # Step 2: Discovery Agent.
    print("\nSTEP 2: Discovery Agent")

    discovery_result = discover_research_papers(
        planning_result=planning_result,
        limit_per_query=5,
        max_total_papers=25
    )

    print("\nDISCOVERY SUMMARY")
    print("-" * 75)

    print("Status:", discovery_result["status"])
    print("Successful searches:", discovery_result["successful_searches"])
    print("Failed searches:", discovery_result["failed_searches"])
    print("Unique papers:", discovery_result["unique_papers_found"])

    # Step 3: Display ranking diagnostics.
    print("\nRANKING DIAGNOSTICS")
    print("-" * 75)

    for index, paper in enumerate(
        discovery_result["papers"],
        start=1
    ):

        abstract = paper.get("abstract") or ""
        abstract_preview = abstract[:500].replace("\n", " ")

        print("\n" + "=" * 75)
        print(f"RANK: {index}")
        print("=" * 75)

        print("Title:", paper.get("title"))
        print("Year:", paper.get("publication_year"))
        print("DOI:", paper.get("doi"))

        print("\nRanking components:")

        print(
            "Final score:",
            paper.get("relevance_score")
        )

        print(
            "Core content relevance:",
            paper.get("content_relevance")
        )

        print(
            "Title relevance:",
            paper.get("title_relevance")
        )

        print(
            "Abstract relevance:",
            paper.get("abstract_relevance")
        )

        print(
            "Supporting relevance:",
            paper.get("supporting_relevance")
        )

        print(
            "Recency score:",
            paper.get("recency_score")
        )

        print(
            "Diagnostic:",
            get_diagnostic_label(paper)
        )

        print("\nAbstract preview:")
        print(
            abstract_preview
            if abstract_preview
            else "No abstract available"
        )

        print("\nPDF:", paper.get("pdf_url"))

    if discovery_result["errors"]:
        print("\nSEARCH ERRORS:")
        pprint(discovery_result["errors"])

    print("\nDISCOVERY DIAGNOSTIC TEST COMPLETED!")


if __name__ == "__main__":
    main()
