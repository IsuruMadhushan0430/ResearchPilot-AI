from app.database.session import SessionLocal
from app.models import ResearchProject


def test_create_project():
    db = SessionLocal()

    try:
        project = ResearchProject(
            title="Workplace Safety Monitoring",
            research_question=(
                "How can deep learning improve "
                "real-time workplace safety monitoring?"
            )
        )

        db.add(project)
        db.commit()
        db.refresh(project)

        print("\nProject successfully saved!")
        print("Project ID:", project.id)
        print("Project title:", project.title)
        print("Project status:", project.status)

    except Exception as error:
        db.rollback()
        print("Error:", error)

    finally:
        db.close()


if __name__ == "__main__":
    test_create_project()