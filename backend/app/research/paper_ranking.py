
from datetime import date

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def calculate_text_relevance(
    context_vector,
    title_vectors,
    abstract_vectors,
    has_abstract
):
    """Calculate relevance using title and abstract similarity."""

    title_scores = cosine_similarity(
        context_vector,
        title_vectors
    ).flatten()

    abstract_scores = cosine_similarity(
        context_vector,
        abstract_vectors
    ).flatten()

    scores = []

    for index in range(len(title_scores)):
        if has_abstract[index]:
            score = (
                float(title_scores[index]) * 0.40
                + float(abstract_scores[index]) * 0.60
            )
        else:
            score = float(title_scores[index])

        scores.append(score)

    return scores


def rank_papers(
    query: str,
    papers: list[dict],
    supporting_context: str = "",
    technical_context: str = ""
) -> list[dict]:
    """
    Rank papers using:
    - Application/problem relevance: 65%
    - Technical relevance: 25%
    - Supporting relevance: 5%
    - Publication recency: 5%

    Existing calls using only query and papers remain supported.

    Scores are ranking scores, not calibrated probabilities.
    """

    if not papers:
        return []

    query = (query or "").strip()
    technical_context = (technical_context or "").strip()
    supporting_context = (supporting_context or "").strip()

    if not query:
        raise ValueError("A research query is required.")

    titles = [
        (paper.get("title") or "").strip()
        for paper in papers
    ]

    abstracts = [
        (paper.get("abstract") or "").strip()
        for paper in papers
    ]

    has_abstract = [bool(abstract) for abstract in abstracts]

    contexts = [
        query,
        technical_context,
        supporting_context
    ]

    documents = contexts + titles + abstracts

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000
        )

        matrix = vectorizer.fit_transform(documents)

        context_vectors = matrix[0:3]

        title_start = 3
        title_end = title_start + len(papers)

        title_vectors = matrix[title_start:title_end]
        abstract_vectors = matrix[title_end:]

        application_scores = calculate_text_relevance(
            context_vectors[0:1],
            title_vectors,
            abstract_vectors,
            has_abstract
        )

        if technical_context:
            technical_scores = calculate_text_relevance(
                context_vectors[1:2],
                title_vectors,
                abstract_vectors,
                has_abstract
            )
        else:
            technical_scores = [0.0] * len(papers)

        if supporting_context:
            supporting_scores = calculate_text_relevance(
                context_vectors[2:3],
                title_vectors,
                abstract_vectors,
                has_abstract
            )
        else:
            supporting_scores = [0.0] * len(papers)

    except ValueError:
        application_scores = [0.0] * len(papers)
        technical_scores = [0.0] * len(papers)
        supporting_scores = [0.0] * len(papers)

    current_year = date.today().year
    ranked_papers = []

    for index, paper in enumerate(papers):

        application_score = application_scores[index]
        technical_score = technical_scores[index]
        supporting_score = supporting_scores[index]

        year = paper.get("publication_year")

        if isinstance(year, int) and 1900 <= year <= current_year:
            age = current_year - year
            recency_score = max(0.0, 1.0 - age / 20)
        else:
            recency_score = 0.0

        # Preserve the original weighting when optional contexts
        # are not supplied by older callers.
        if technical_context and supporting_context:
            final_score = (
                application_score * 0.65
                + technical_score * 0.25
                + supporting_score * 0.05
                + recency_score * 0.05
            )
        elif technical_context:
            final_score = (
                application_score * 0.70
                + technical_score * 0.25
                + recency_score * 0.05
            )
        elif supporting_context:
            final_score = (
                application_score * 0.85
                + supporting_score * 0.10
                + recency_score * 0.05
            )
        else:
            final_score = (
                application_score * 0.95
                + recency_score * 0.05
            )

        ranked_paper = paper.copy()

        ranked_paper["application_relevance"] = round(
            application_score * 100, 2
        )

        ranked_paper["technical_relevance"] = round(
            technical_score * 100, 2
        )

        ranked_paper["content_relevance"] = round(
            application_score * 100, 2
        )

        ranked_paper["supporting_relevance"] = round(
            supporting_score * 100, 2
        )

        ranked_paper["recency_score"] = round(
            recency_score * 100, 2
        )

        ranked_paper["relevance_score"] = round(
            final_score * 100, 2
        )

        ranked_papers.append(ranked_paper)

    ranked_papers.sort(
        key=lambda item: item["relevance_score"],
        reverse=True
    )

    for position, paper in enumerate(ranked_papers, start=1):
        paper["rank"] = position

    return ranked_papers
