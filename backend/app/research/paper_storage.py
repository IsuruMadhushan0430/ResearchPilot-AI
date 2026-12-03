from sqlalchemy.orm import Session
from sqlalchemy import func

from app.models import Paper, ProjectPaper, ResearchProject


def save_papers_to_project(
    db: Session,
    project_id: int,
    discovered_papers: list[dict]
):
    project = db.query(ResearchProject).filter(
        ResearchProject.id == project_id
    ).first()

    if not project:
        raise ValueError(f"Research project {project_id} not found.")

    saved_count = 0
    duplicate_count = 0
    linked_count = 0

    for item in discovered_papers:

        doi = item.get("doi")

        # Find an existing paper using its DOI.
        paper = None

        if doi:
            paper = db.query(Paper).filter(
                func.lower(Paper.doi) == doi.lower()
            ).first()

        # If DOI is unavailable, use title and publication year.
        if not paper:
            title = item.get("title", "").strip()

            query = db.query(Paper).filter(
                func.lower(Paper.title) == title.lower()
            )

            year = item.get("publication_year")

            if year is not None:
                query = query.filter(
                    Paper.publication_year == year
                )
            else:
                query = query.filter(
                    Paper.publication_year.is_(None)
                )

            paper = query.first()

        # Create a new paper if it does not exist.
        if not paper:
            paper = Paper(
                title=item.get("title") or "Untitled",
                authors=item.get("authors"),
                abstract=item.get("abstract"),
                doi=doi,
                publication_year=item.get("publication_year"),
                source=item.get("source"),
                paper_url=item.get("paper_url"),
                pdf_url=item.get("pdf_url")
            )

            db.add(paper)
            db.flush()

            saved_count += 1

        else:
            duplicate_count += 1

            # Fill missing metadata without replacing existing data.
            if not paper.abstract and item.get("abstract"):
                paper.abstract = item["abstract"]

            if not paper.authors and item.get("authors"):
                paper.authors = item["authors"]

            if not paper.pdf_url and item.get("pdf_url"):
                paper.pdf_url = item["pdf_url"]

        # Check whether this paper is already linked to this project.
        existing_link = db.query(ProjectPaper).filter(
            ProjectPaper.project_id == project_id,
            ProjectPaper.paper_id == paper.id
        ).first()

        if not existing_link:
            db.add(
                ProjectPaper(
                    project_id=project_id,
                    paper_id=paper.id,
                    relevance_score=item.get("relevance_score"),
                    status="discovered"
                )
            )
            linked_count += 1

        else:
            existing_link.relevance_score = item.get("relevance_score")

    try:
        db.commit()
    except Exception:
        db.rollback()
        raise

    return {
        "saved": saved_count,
        "duplicates": duplicate_count,
        "linked_to_project": linked_count
    }

def get_project_papers_with_ids(db, project_id: int):

    from app.models.paper import Paper
    from app.models.project_paper import ProjectPaper

    records = (
        db.query(Paper, ProjectPaper)
        .join(
            ProjectPaper,
            ProjectPaper.paper_id == Paper.id
        )
        .filter(ProjectPaper.project_id == project_id)
        .all()
    )

    results = []

    for paper, project_paper in records:

        results.append({
            "paper_id": paper.id,
            "title": paper.title,
            "authors": paper.authors,
            "abstract": paper.abstract,
            "doi": paper.doi,
            "publication_year": paper.publication_year,
            "source": paper.source,
            "paper_url": paper.paper_url,
            "pdf_url": paper.pdf_url,
            "is_open_access": (
                bool(paper.pdf_url)
            )
        })

    return results