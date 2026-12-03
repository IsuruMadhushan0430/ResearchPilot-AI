import json
from pathlib import Path

from app.document_processing.chunking import (
    chunk_document
)

from app.document_processing.chunk_storage import (
    save_chunks
)


def main():

    extraction_path = Path(
        "storage/extracted/1.json"
    )

    if not extraction_path.exists():

        print("Extraction JSON not found.")
        print("Run test_pdf_extractor.py first.")
        return

    with open(
        extraction_path,
        "r",
        encoding="utf-8"
    ) as file:

        extraction = json.load(file)

    print("\nResearchPilot AI - Chunking Test")
    print("=" * 60)

    chunks = chunk_document(
        extraction,
        chunk_size=800,
        overlap=100
    )

    print("Source:", extraction["filename"])
    print("Total pages:", extraction["total_pages"])
    print("Generated chunks:", len(chunks))

    print("\nChunk details:")

    for chunk in chunks[:5]:

        print("\n" + "-" * 50)

        print("Chunk ID:", chunk["chunk_id"])
        print("Page:", chunk["page_number"])
        print("Word count:", chunk["word_count"])

        print(
            "Preview:",
            chunk["text"][:250]
        )

    saved_path = save_chunks(
        paper_id=1,
        chunks=chunks
    )

    print("\nChunks saved:", saved_path)

    print("\n[SUCCESS] Chunking completed!")


if __name__ == "__main__":
    main()