from fastapi import APIRouter, Body, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.models import ResearchProject
from app.agents.verification_agent import verify_comparative_synthesis


router = APIRouter(
    prefix="/api/research",
    tags=["Synthesis Verification"]
)


@router.post("/{project_id}/verify-synthesis")
def verify_project_synthesis(
    project_id: int,
    synthesis_result: dict = Body(...),
    db: Session = Depends(get_db)
):
    """Verify citations and evidence in a completed synthesis."""

    project = db.query(ResearchProject).filter(
        ResearchProject.id == project_id
    ).first()

    if not project:
        raise HTTPException(
            status_code=404,
            detail="Research project not found."
        )

    if synthesis_result.get("status") != "completed":
        raise HTTPException(
            status_code=400,
            detail="Only completed synthesis results can be verified."
        )

    supplied_project_id = synthesis_result.get("project_id")

    if (
        supplied_project_id is not None
        and supplied_project_id != project_id
    ):
        raise HTTPException(
            status_code=400,
            detail="Synthesis project ID does not match the requested project."
        )

    payload = dict(synthesis_result)
    payload["project_id"] = project_id

    try:
        result = verify_comparative_synthesis(
            synthesis_result=payload,
            db=db,
            persist=True
        )

        return {
            "success": True,
            "project_id": project_id,
            "project_title": project.title,
            "verification": result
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
            detail=f"Synthesis verification failed: {str(error)}"
        )
