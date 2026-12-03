from datetime import datetime, timezone

from sqlalchemy import (
    String,
    Text,
    Integer,
    DateTime
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base


class Paper(Base):
    __tablename__ = "papers"

    id: Mapped[int] = mapped_column(primary_key=True)

    title: Mapped[str] = mapped_column(
        String(500),
        nullable=False
    )

    authors: Mapped[str | None] = mapped_column(Text)

    abstract: Mapped[str | None] = mapped_column(Text)

    doi: Mapped[str | None] = mapped_column(
        String(255),
        unique=True,
        index=True
    )

    publication_year: Mapped[int | None] = mapped_column(
        Integer
    )

    source: Mapped[str | None] = mapped_column(
        String(100)
    )

    paper_url: Mapped[str | None] = mapped_column(Text)

    pdf_url: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc)
    )

    project_papers = relationship(
        "ProjectPaper",
        back_populates="paper",
        cascade="all, delete-orphan"
    )