from fastapi import APIRouter, HTTPException

from app.schemas.research import RAGRequest
from app.research.rag_service import generate_research_answer


router = APIRouter(
    prefix="/api/rag",
    tags=["RAG"]
)


@router.post("/ask")
def ask_research_question(request: RAGRequest):

    try:

        result = generate_research_answer(
            query=request.question,
            project_id=request.project_id,
            top_k=request.top_k
        )

        return {
            "success": True,
            "data": result
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error)
        )

    except Exception as error:

        print(f"RAG API error: {error}")

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during research generation."
        )