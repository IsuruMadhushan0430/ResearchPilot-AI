from app.research.paper_discovery import discover_papers
from app.document_processing.pdf_retriever import (
    download_open_access_pdf
)


def main():

    query = "deep learning workplace safety monitoring"

    print("\nResearchPilot AI - PDF Retrieval Test")
    print("=" * 60)

    result = discover_papers(query, limit=10)

    downloaded_count = 0

    for index, paper in enumerate(
        result["papers"],
        start=1
    ):

        print("\n" + "-" * 60)
        print("Paper:", paper["title"])
        print("Open Access:", paper["is_open_access"])

        if not paper["is_open_access"]:
            print("Skipped: Not marked Open Access.")
            continue

        download_result = download_open_access_pdf(
            paper_id=index,
            paper=paper
        )

        print("Status:", download_result["status"])

        if download_result["success"]:
            downloaded_count += 1

            print("Filename:", download_result["filename"])
            print("Size:", download_result["file_size_bytes"], "bytes")

        else:
            print("Message:", download_result.get("message"))

    print("\n" + "=" * 60)
    print("Successfully downloaded:", downloaded_count)
    print("PDF retrieval test completed!")


if __name__ == "__main__":
    main()