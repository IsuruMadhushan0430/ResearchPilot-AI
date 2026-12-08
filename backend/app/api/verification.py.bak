from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.models import Paper, VerificationResult
from app.research.metadata_verification import verify_paper_metadata


router = APIRouter(
    prefix="/api/papers",
    tags=["Paper Verification"]
)


@router.post("/{paper_id}/verify")
def verify_paper(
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

    paper_data = {
        "title": paper.title,
        "doi": paper.doi,
        "publication_year": paper.publication_year
    }

    try:
        result = verify_paper_metadata(paper_data)

        verification = VerificationResult(
            paper_id=paper.id,
            status=result["status"],
            verified=result["verified"],
            details=result
        )

        db.add(verification)
        db.commit()
        db.refresh(verification)

        return {
            "success": True,
            "paper_id": paper.id,
            "paper_title": paper.title,
            "verification": {
                "id": verification.id,
                "status": verification.status,
                "verified": verification.verified,
                "details": verification.details,
                "checked_at": verification.checked_at
            }
        }

    except RuntimeError as error:
        db.rollback()

        raise HTTPException(
            status_code=502,
            detail=str(error)
        )

    except Exception as error:
        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Verification failed: {str(error)}"
        )


@router.get("/{paper_id}/verification")
def get_verification_history(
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

    results = (
        db.query(VerificationResult)
        .filter(VerificationResult.paper_id == paper_id)
        .order_by(VerificationResult.checked_at.desc())
        .all()
    )

    return {
        "paper_id": paper_id,
        "verification_count": len(results),
        "results": [
            {
                "id": item.id,
                "status": item.status,
                "verified": item.verified,
                "details": item.details,
                "checked_at": item.checked_at
            }
            for item in results
        ]
    }
