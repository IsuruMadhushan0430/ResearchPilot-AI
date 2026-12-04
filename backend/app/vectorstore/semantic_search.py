from app.vectorstore.qdrant_store import client
from app.core.config import QDRANT_COLLECTION

from app.document_processing.embedding_generator import (
    embedding_generator
)



def search_relevant_chunks(
    query: str,
    project_id: int = None,
    limit: int = 5,
    score_threshold: float = 0.30,
    paper_ids: list[int] = None
):

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if limit < 1 or limit > 50:
        raise ValueError("Limit must be between 1 and 50.")

    query_vector = (
        embedding_generator.generate_query_embedding(query)
    )

    query_filter = None
    must_conditions = []

    from qdrant_client.models import (
        Filter,
        FieldCondition,
        MatchValue,
        MatchAny
    )

    if project_id is not None:
        must_conditions.append(
            FieldCondition(
                key="project_id",
                match=MatchValue(value=project_id)
            )
        )

    if paper_ids:
        must_conditions.append(
            FieldCondition(
                key="paper_id",
                match=MatchAny(any=paper_ids)
            )
        )

    if must_conditions:
        query_filter = Filter(must=must_conditions)

    response = client.query_points(
        collection_name=QDRANT_COLLECTION,
        query=query_vector,
        query_filter=query_filter,
        limit=limit,
        score_threshold=score_threshold,
        with_payload=True
    )

    results = []

    for point in response.points:
        payload = point.payload or {}

        results.append({
            "paper_id": payload.get("paper_id"),
            "paper_title": payload.get("paper_title"),
            "doi": payload.get("doi"),
            "chunk_id": payload.get("chunk_id"),
            "page_number": payload.get("page_number"),
            "text": payload.get("chunk_text"),
            "similarity_score": round(point.score, 4)
        })

    return {
        "query": query,
        "project_id": project_id,
        "total_results": len(results),
        "results": results
    }
