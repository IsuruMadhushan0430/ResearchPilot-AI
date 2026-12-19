
from app.research.paper_discovery import discover_papers
from app.research.paper_ranking import rank_papers


def normalize_title(title: str) -> str:
    return " ".join((title or "").lower().split())


def get_paper_identifier(paper: dict) -> str:
    doi = (paper.get("doi") or "").lower().strip()

    if doi:
        return doi

    title = normalize_title(paper.get("title"))
    year = paper.get("publication_year")

    return f"{title}_{year}"


def merge_paper_metadata(existing: dict, incoming: dict) -> dict:
    """
    Preserve available metadata and discovery provenance
    when the same paper is returned by multiple queries.
    """

    merged = existing.copy()

    for key, value in incoming.items():

        if key == "discovery_sources":
            existing_sources = merged.get(key, [])
            incoming_sources = value if isinstance(value, list) else []

            combined_sources = existing_sources.copy()

            for source in incoming_sources:
                if source not in combined_sources:
                    combined_sources.append(source)

            merged[key] = combined_sources
            continue

        if merged.get(key) in (None, "", [], {}):
            if value not in (None, "", [], {}):
                merged[key] = value

    return merged


def build_ranking_context(plan: dict) -> str:
    """Build the application/problem-focused ranking context."""

    parts = [
        plan.get("core_research_focus", ""),
        plan.get("research_objective", "")
    ]

    return " ".join(
        str(part).strip()
        for part in parts
        if part and str(part).strip()
    )


def build_technical_context(plan: dict) -> str:
    """Build the technical methods and concepts context."""

    concepts = plan.get("core_approaches_and_concepts", [])

    if isinstance(concepts, str):
        concepts = [concepts]

    return " ".join(
        str(item).strip()
        for item in concepts
        if item and str(item).strip()
    )

def build_supporting_context(plan: dict) -> str:
    """
    Build secondary ranking context from supporting topics
    and subtopics.
    """

    fields = []

    for field in ("supporting_topics", "subtopics"):

        values = plan.get(field, [])

        if isinstance(values, list):
            fields.extend(values)

    return " ".join(
        value.strip()
        for value in fields
        if isinstance(value, str) and value.strip()
    )


def build_search_tasks(plan: dict) -> list:
    """
    Create an ordered list of core and supporting searches.

    Supports both the new Planning Agent structure and
    older plans containing only search_queries.
    """

    core_queries = plan.get("core_search_queries", [])
    supporting_queries = plan.get("supporting_search_queries", [])

    if not isinstance(core_queries, list):
        core_queries = []

    if not isinstance(supporting_queries, list):
        supporting_queries = []

    # Backward compatibility:
    # Older plans have only search_queries.
    if not core_queries and not supporting_queries:

        legacy_queries = plan.get("search_queries", [])

        if not isinstance(legacy_queries, list):
            legacy_queries = []

        core_queries = legacy_queries

    tasks = []
    seen_queries = set()

    for query_type, queries in [
        ("core", core_queries),
        ("supporting", supporting_queries)
    ]:

        for query in queries:

            if not isinstance(query, str) or not query.strip():
                continue

            normalized_query = query.strip()

            query_key = normalized_query.lower()

            if query_key in seen_queries:
                continue

            seen_queries.add(query_key)

            tasks.append({
                "query": normalized_query,
                "query_type": query_type
            })

    return tasks


def discover_research_papers(
    planning_result: dict,
    limit_per_query: int = 5,
    max_total_papers: int = 25
) -> dict:

    if not planning_result:
        raise ValueError("Planning result is required.")

    plan = planning_result.get("plan", {})

    if not isinstance(plan, dict):
        raise ValueError("Invalid research plan.")

    if not 1 <= limit_per_query <= 10:
        raise ValueError(
            "limit_per_query must be between 1 and 10."
        )

    if not 1 <= max_total_papers <= 25:
        raise ValueError(
            "max_total_papers must be between 1 and 25."
        )

    search_tasks = build_search_tasks(plan)

    if not search_tasks:
        raise ValueError(
            "Planning Agent did not provide valid search queries."
        )

    ranking_context = build_ranking_context(plan)
    supporting_context = build_supporting_context(plan)

    if not ranking_context:
        raise ValueError(
            "Research plan does not contain a research objective "
            "or core research focus."
        )

    discovered_papers = {}
    search_history = []
    errors = []

    core_searches = 0
    supporting_searches = 0

    for task in search_tasks:

        query = task["query"]
        query_type = task["query_type"]

        print(
            f"\n[{query_type.upper()} SEARCH] "
            f"Searching OpenAlex: {query}"
        )

        try:

            result = discover_papers(
                query=query,
                limit=limit_per_query
            )

            papers = result.get("papers", [])

            search_history.append({
                "query": query,
                "query_type": query_type,
                "total_results": result.get("total_results", 0),
                "returned_results": len(papers)
            })

            if query_type == "core":
                core_searches += 1
            else:
                supporting_searches += 1

            for paper in papers:

                identifier = get_paper_identifier(paper)

                paper_with_source = paper.copy()

                paper_with_source["discovery_sources"] = [{
                    "query": query,
                    "query_type": query_type
                }]

                if identifier not in discovered_papers:

                    discovered_papers[identifier] = paper_with_source

                else:

                    discovered_papers[identifier] = (
                        merge_paper_metadata(
                            discovered_papers[identifier],
                            paper_with_source
                        )
                    )

        except Exception as error:

            errors.append({
                "query": query,
                "query_type": query_type,
                "error": str(error)
            })

            print(f"Search failed: {error}")

    candidate_papers = list(discovered_papers.values())

    print(
        f"\nUnique papers collected: {len(candidate_papers)}"
    )

    print("Ranking discovered papers...")

    technical_context = build_technical_context(planning_result)

    ranked_papers = rank_papers(
        query=ranking_context,
        papers=candidate_papers,
        technical_context=technical_context,
        supporting_context=supporting_context
    )

    final_papers = ranked_papers[:max_total_papers]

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
        "core_searches": core_searches,
        "supporting_searches": supporting_searches,
        "unique_papers_found": len(candidate_papers),
        "search_history": search_history,
        "errors": errors,
        "ranking_context": ranking_context,
        "supporting_context": supporting_context,
        "papers": final_papers
    }
