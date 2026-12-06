from app.research.paper_discovery import discover_papers


def normalize_title(title: str) -> str:
    return " ".join((title or "").lower().split())


def get_paper_identifier(paper: dict) -> str:

    doi = paper.get("doi")

    if doi:
        return doi.lower().strip()

    title = normalize_title(paper.get("title"))

    year = paper.get("publication_year")

    return f"{title}_{year}"


def discover_research_papers(
    planning_result: dict,
    limit_per_query: int = 5,
    max_total_papers: int = 25
) -> dict:

    if not planning_result:
        raise ValueError("Planning result is required.")

    plan = planning_result.get("plan", {})

    search_queries = plan.get("search_queries", [])

    if not search_queries:
        raise ValueError(
            "Planning Agent did not provide search queries."
        )

    if not 1 <= limit_per_query <= 10:
        raise ValueError("limit_per_query must be between 1 and 10.")

    if not 1 <= max_total_papers <= 25:
        raise ValueError("max_total_papers must be between 1 and 25.")

    discovered_papers = {}
    search_history = []
    errors = []

    for query in search_queries:

        print(f"\nSearching OpenAlex: {query}")

        try:

            result = discover_papers(
                query=query,
                limit=limit_per_query
            )

            papers = result.get("papers", [])

            search_history.append({
                "query": query,
                "total_results": result.get("total_results", 0),
                "returned_results": len(papers)
            })

            for paper in papers:

                identifier = get_paper_identifier(paper)

                if identifier not in discovered_papers:

                    discovered_papers[identifier] = paper

                else:

                    # Keep the higher-ranked duplicate.
                    existing = discovered_papers[identifier]

                    if paper.get("relevance_score", 0) > existing.get(
                        "relevance_score", 0
                    ):
                        discovered_papers[identifier] = paper

        except Exception as error:

            errors.append({
                "query": query,
                "error": str(error)
            })

            print(f"Search failed: {error}")

    final_papers = list(discovered_papers.values())

    final_papers.sort(
        key=lambda paper: paper.get("relevance_score", 0),
        reverse=True
    )

    final_papers = final_papers[:max_total_papers]

    return {
        "agent": "Discovery Agent",
        "status": (
            "completed" if final_papers
            else "failed"
        ),
        "research_domain": plan.get(
            "research_domain",
            "Not specified"
        ),
        "search_queries_used": len(search_history),
        "successful_searches": len(search_history),
        "failed_searches": len(errors),
        "unique_papers_found": len(final_papers),
        "search_history": search_history,
        "errors": errors,
        "papers": final_papers
    }