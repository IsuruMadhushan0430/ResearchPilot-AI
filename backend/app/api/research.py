from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.research.paper_discovery import discover_papers
from app.research.paper_storage import save_papers_to_project
from app.schemas.research import (
    PaperDiscoveryRequest,
    DiscoveredPaperResponse
)

router = APIRouter(
    prefix="/api/research",
    tags=["Research"]
)


@router.post("/{project_id}/discover")
def discover_project_papers(
    project_id: int,
    request: PaperDiscoveryRequest,
    db: Session = Depends(get_db)
):
    try:
        result = discover_papers(
            query=request.query,
            limit=request.limit
        )

        storage_result = save_papers_to_project(
            db=db,
            project_id=project_id,
            discovered_papers=result["papers"]
        )

        return {
            "success": True,
            "project_id": project_id,
            "query": result["query"],
            "total_results": result["total_results"],
            "returned_results": result["returned_results"],
            "storage": storage_result,
            "papers": result["papers"]
        }

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=502,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Paper discovery failed: {str(error)}"
        )