from datetime import datetime, timezone

from sqlalchemy import (
    ForeignKey,
    DateTime,
    Float,
    String
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base


class ProjectPaper(Base):
    __tablename__ = "project_papers"

    id: Mapped[int] = mapped_column(primary_key=True)

    project_id: Mapped[int] = mapped_column(
        ForeignKey("research_projects.id"),
        nullable=False
    )

    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id"),
        nullable=False
    )

    relevance_score: Mapped[float | None] = mapped_column(
        Float
    )

    status: Mapped[str] = mapped_column(
        String(50),
        default="discovered",
        nullable=False
    )

    added_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc)
    )

    project = relationship(
        "ResearchProject",
        back_populates="project_papers"
    )

    paper = relationship(
        "Paper",
        back_populates="project_papers"
    )