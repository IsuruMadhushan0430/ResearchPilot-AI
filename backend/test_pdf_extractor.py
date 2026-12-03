from pathlib import Path

from app.document_processing.pdf_extractor import (
    extract_pdf_text
)

from app.document_processing.extraction_storage import (
    save_extraction
)


def main():

    pdf_directory = Path("storage/papers")

    pdf_files = list(
        pdf_directory.glob("*.pdf")
    )

    if not pdf_files:
        print("No PDF files found.")
        print("Run the PDF retrieval test first.")
        return

    pdf_path = pdf_files[0]

    print("\nResearchPilot AI - PDF Extraction Test")
    print("=" * 60)

    print("Processing:", pdf_path.name)

    try:
        result = extract_pdf_text(str(pdf_path))

        saved_path = save_extraction(
            paper_id=1,
            extraction=result
        )

        print("Extraction saved:", saved_path)

        print("\nPDF Information")
        print("-" * 40)

        print("Filename:", result["filename"])
        print("Total pages:", result["total_pages"])
        print("Total characters:", result["total_characters"])
        print("Scanned PDF:", result["is_scanned"])

        print("\nDocument Metadata")
        print(result["metadata"])

        print("\nExtracted Page Information")

        for page in result["pages"][:5]:

            print("\nPage:", page["page_number"])
            print("Characters:", page["character_count"])

            print(
                "Preview:",
                page["text"][:300]
            )

        print("\n[SUCCESS] PDF extraction completed!")

    except Exception as error:
        print("\n[ERROR]", error)


if __name__ == "__main__":
    main()