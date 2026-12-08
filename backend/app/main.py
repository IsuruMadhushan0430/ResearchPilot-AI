
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.research import router as research_router
from app.api.projects import router as projects_router
from app.api.papers import router as papers_router
from app.api.verification import router as verification_router
from app.api.rag import router as rag_router
from app.api.synthesis_verification import router as synthesis_verification_router
from app.api.workflow import router as workflow_router

from app.database.connection import test_postgres_connection
from app.vectorstore.qdrant_store import test_qdrant_connection

app = FastAPI(
    title="ResearchPilot AI",
    description="Autonomous Multi-Agent Research Assistant",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Welcome to ResearchPilot AI",
        "status": "Backend is running"
    }


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.get("/health/databases")
def database_health():

    results = {
        "postgresql": "disconnected",
        "qdrant": "disconnected"
    }

    try:
        test_postgres_connection()
        results["postgresql"] = "connected"
    except Exception as error:
        print(f"PostgreSQL error: {error}")

    try:
        test_qdrant_connection()
        results["qdrant"] = "connected"
    except Exception as error:
        print(f"Qdrant error: {error}")

    all_connected = all(
        value == "connected" for value in results.values()
    )

    return {
        "status": "healthy" if all_connected else "degraded",
        "databases": results
    }

app.include_router(research_router)
app.include_router(projects_router)
app.include_router(papers_router)
app.include_router(verification_router)
app.include_router(rag_router)
app.include_router(synthesis_verification_router)
app.include_router(workflow_router)