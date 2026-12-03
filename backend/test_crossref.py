from app.research.metadata_verification import (
    verify_paper_metadata
)


def main():

    sample_paper = {
        "title": "Deep Residual Learning for Image Recognition",
        "doi": "10.1109/CVPR.2016.90",
        "publication_year": 2016
    }

    print("\nResearchPilot AI - Crossref Verification")
    print("=" * 55)

    try:
        result = verify_paper_metadata(sample_paper)

        for key, value in result.items():
            print(f"{key}: {value}")

        print("\nVerification test completed!")

    except Exception as error:
        print("\nVerification failed:", error)


if __name__ == "__main__":
    main()