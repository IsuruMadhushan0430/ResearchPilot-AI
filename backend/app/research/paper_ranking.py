from datetime import date

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def rank_papers(query: str, papers: list[dict]) -> list[dict]:
    if not papers:
        return []

    documents = []

    for paper in papers:
        title = paper.get("title") or ""
        abstract = paper.get("abstract") or ""

        # Repeat the title to give it more importance.
        documents.append(f"{title} {title} {abstract}")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000
    )

    try:
        matrix = vectorizer.fit_transform([query] + documents)
        similarities = cosine_similarity(
            matrix[0:1],
            matrix[1:]
        ).flatten()

    except ValueError:
        similarities = [0.0] * len(papers)

    current_year = date.today().year
    ranked_papers = []

    for paper, similarity in zip(papers, similarities):
        year = paper.get("publication_year")

        if year:
            age = max(0, current_year - year)
            recency_score = max(0.0, 1.0 - age / 20)
        else:
            recency_score = 0.0

        # Relevance matters much more than publication recency.
        final_score = (
            float(similarity) * 0.90
            + recency_score * 0.10
        )

        ranked_paper = paper.copy()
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