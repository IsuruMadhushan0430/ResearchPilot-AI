from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.models import ResearchProject
from app.schemas.workflow import ResearchWorkflowRequest
from app.agents.workflow_orchestrator import run_research_workflow


router = APIRouter(
    prefix="/api/research",
    tags=["Research Workflow"]
)


@router.post("/{project_id}/run-workflow")
def run_project_research_workflow(
    project_id: int,
    request: ResearchWorkflowRequest,
    db: Session = Depends(get_db)
):
    project = db.query(ResearchProject).filter(
        ResearchProject.id == project_id
    ).first()

    if not project:
        raise HTTPException(
            status_code=404,
            detail="Research project not found."
        )

    try:
        result = run_research_workflow(
            research_question=request.research_question,
            project_id=project_id,
            db=db,
            max_discovered_papers=request.max_discovered_papers,
            max_retrieval_papers=request.max_retrieval_papers,
            analysis_max_chunks=request.analysis_max_chunks,
            synthesis_max_papers=request.synthesis_max_papers,
            synthesis_max_chunks_per_paper=(
                request.synthesis_max_chunks_per_paper
            ),
            persist_verification=request.persist_verification
        )

        return {
            "success": True,
            "project_id": project_id,
            "project_title": project.title,
            "workflow": result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Research workflow failed: {str(error)}"
        )
