from app.models import Base
from app.database.postgres import engine


def create_tables():
    print("Creating ResearchPilot AI database tables...")

    Base.metadata.create_all(bind=engine)

    print("Database tables created successfully!")


if __name__ == "__main__":
    create_tables()