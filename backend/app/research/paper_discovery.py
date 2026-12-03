
from app.integrations.openalex import openalex_client
from app.research.paper_ranking import rank_papers


def reconstruct_abstract(inverted_index):
    """
    Convert OpenAlex's abstract inverted index
    into readable text.
    """
    if not inverted_index:
        return None

    words = {}

    for word, positions in inverted_index.items():
        for position in positions:
            words[position] = word

    if not words:
        return None

    return " ".join(
        words[position]
        for position in sorted(words)
    )


def normalize_paper(work):
    authorships = work.get("authorships") or []

    authors = [
        item.get("author", {}).get("display_name")
        for item in authorships
        if item.get("author", {}).get("display_name")
    ]

    best_location = work.get("best_oa_location") or {}
    primary_location = work.get("primary_location") or {}

    abstract = reconstruct_abstract(
        work.get("abstract_inverted_index")
    )

    return {
        "openalex_id": work.get("id"),
        "title": work.get("title") or "Untitled",
        "authors": ", ".join(authors) if authors else None,
        "abstract": abstract,
        "doi": work.get("doi"),
        "publication_year": work.get("publication_year"),
        "source": "OpenAlex",
        "paper_url": (
            primary_location.get("landing_page_url")
            or work.get("id")
        ),
        "pdf_url": best_location.get("pdf_url"),
        "is_open_access": (
            work.get("open_access", {}).get("is_oa", False)
        ),
    }


def discover_papers(query: str, limit: int = 10):
    response = openalex_client.search_works(
        search_query=query,
        per_page=limit
    )

    papers = [
        normalize_paper(work)
        for work in response["results"]
    ]

    ranked_papers = rank_papers(query, papers)

    return {
        "query": query,
        "total_results": response["total_results"],
        "returned_results": len(ranked_papers),
        "papers": ranked_papers
    }