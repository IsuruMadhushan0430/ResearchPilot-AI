from pydantic import BaseModel, Field


class PaperDiscoveryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=500)
    limit: int = Field(default=10, ge=1, le=25)


class DiscoveredPaperResponse(BaseModel):
    title: str
    authors: str | None = None
    abstract: str | None = None
    doi: str | None = None
    publication_year: int | None = None
    source: str | None = None
    paper_url: str | None = None
    pdf_url: str | None = None
    is_open_access: bool = False


class RAGRequest(BaseModel):
    question: str = Field(
        min_length=10,
        max_length=2000
    )

    project_id: int = Field(
        gt=0
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=10
    )
