from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload

from app.database.session import get_db
from app.models import Paper, ProjectPaper, ResearchProject

router = APIRouter(
    prefix="/api",
    tags=["Paper Library"]
)


@router.get("/projects/{project_id}/papers")
def get_project_papers(
    project_id: int,
    search: str | None = None,
    year: int | None = Query(default=None, ge=1900, le=2100),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    project = db.query(ResearchProject).filter(
        ResearchProject.id == project_id
    ).first()

    if not project:
        raise HTTPException(
            status_code=404,
            detail="Research project not found"
        )

    query = (
        db.query(Paper)
        .join(ProjectPaper)
        .filter(ProjectPaper.project_id == project_id)
    )

    if search:
        search_term = f"%{search.strip()}%"

        query = query.filter(
            (Paper.title.ilike(search_term)) |
            (Paper.authors.ilike(search_term))
        )

    if year is not None:
        query = query.filter(
            Paper.publication_year == year
        )

    total = query.count()

    papers = (
        query.order_by(Paper.publication_year.desc().nullslast())
        .offset(skip)
        .limit(limit)
        .all()
    )

    return {
        "project_id": project_id,
        "total": total,
        "skip": skip,
        "limit": limit,
        "papers": [
            {
                "id": paper.id,
                "title": paper.title,
                "authors": paper.authors,
                "abstract": paper.abstract,
                "doi": paper.doi,
                "publication_year": paper.publication_year,
                "source": paper.source,
                "paper_url": paper.paper_url,
                "pdf_url": paper.pdf_url
            }
            for paper in papers
        ]
    }


@router.get("/papers/{paper_id}")
def get_paper_details(
    paper_id: int,
    db: Session = Depends(get_db)
):
    paper = db.query(Paper).filter(
        Paper.id == paper_id
    ).first()

    if not paper:
        raise HTTPException(
            status_code=404,
            detail="Paper not found"
        )

    project_links = (
        db.query(ProjectPaper)
        .filter(ProjectPaper.paper_id == paper_id)
        .all()
    )

    return {
        "id": paper.id,
        "title": paper.title,
        "authors": paper.authors,
        "abstract": paper.abstract,
        "doi": paper.doi,
        "publication_year": paper.publication_year,
        "source": paper.source,
        "paper_url": paper.paper_url,
        "pdf_url": paper.pdf_url,
        "projects": [
            link.project_id for link in project_links
        ]
    }


@router.delete("/projects/{project_id}/papers/{paper_id}")
def remove_paper_from_project(
    project_id: int,
    paper_id: int,
    db: Session = Depends(get_db)
):
    link = db.query(ProjectPaper).filter(
        ProjectPaper.project_id == project_id,
        ProjectPaper.paper_id == paper_id
    ).first()

    if not link:
        raise HTTPException(
            status_code=404,
            detail="Paper is not linked to this project"
        )

    db.delete(link)
    db.commit()

    return {
        "success": True,
        "message": "Paper removed from project"
    }