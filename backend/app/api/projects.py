from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.models import ResearchProject, ProjectPaper, AgentExecution
from app.schemas.project import ProjectCreate, ProjectResponse

router = APIRouter(
    prefix="/api/projects",
    tags=["Research Projects"]
)


@router.post(
    "",
    response_model=ProjectResponse,
    status_code=status.HTTP_201_CREATED
)
def create_project(
    request: ProjectCreate,
    db: Session = Depends(get_db)
):
    project = ResearchProject(
        title=request.title,
        research_question=request.research_question,
        status="created"
    )

    db.add(project)
    db.commit()
    db.refresh(project)

    return project


@router.get("", response_model=list[ProjectResponse])
def get_projects(db: Session = Depends(get_db)):
    return (
        db.query(ResearchProject)
        .order_by(ResearchProject.created_at.desc())
        .all()
    )


@router.get("/{project_id}")
def get_project(
    project_id: int,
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

    paper_count = db.query(ProjectPaper).filter(
        ProjectPaper.project_id == project_id
    ).count()

    agent_count = db.query(AgentExecution).filter(
        AgentExecution.project_id == project_id
    ).count()

    return {
        "id": project.id,
        "title": project.title,
        "research_question": project.research_question,
        "status": project.status,
        "created_at": project.created_at,
        "papers_count": paper_count,
        "agent_executions_count": agent_count
    }


@router.delete("/{project_id}")
def delete_project(
    project_id: int,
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

    db.delete(project)
    db.commit()

    return {
        "success": True,
        "message": "Research project deleted successfully"
    }