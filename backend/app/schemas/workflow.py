from pydantic import BaseModel, Field


class ResearchWorkflowRequest(BaseModel):

    research_question: str = Field(
        min_length=10,
        max_length=2000
    )

    max_discovered_papers: int = Field(
        default=10,
        ge=1,
        le=25
    )

    max_retrieval_papers: int = Field(
        default=5,
        ge=1,
        le=15
    )

    analysis_max_chunks: int = Field(
        default=10,
        ge=1,
        le=30
    )

    synthesis_max_papers: int = Field(
        default=5,
        ge=1,
        le=10
    )

    synthesis_max_chunks_per_paper: int = Field(
        default=5,
        ge=1,
        le=15
    )

    persist_verification: bool = True
