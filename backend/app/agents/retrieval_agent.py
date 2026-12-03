from pathlib import Path

from app.document_processing.pdf_retriever import download_open_access_pdf
from app.document_processing.pdf_extractor import extract_pdf_text
from app.document_processing.extraction_storage import save_extraction
from app.document_processing.chunking import chunk_document
from app.document_processing.chunk_storage import save_chunks

from app.vectorstore.paper_indexer import index_paper_chunks


def retrieve_and_process_paper(
    paper: dict,
    paper_id: int,
    project_id: int
) -> dict:

    title = paper.get("title", "Unknown")

    print(f"\nProcessing paper: {title}")

    try:

        # Step 1: Download permitted open-access PDF.
        download_result = download_open_access_pdf(
            paper_id=paper_id,
            paper=paper
        )

        if not download_result.get("success"):

            return {
                "paper_id": paper_id,
                "title": title,
                "status": "skipped",
                "reason": download_result.get(
                    "message",
                    download_result.get("status")
                )
            }

        pdf_path = download_result["file_path"]

        # Step 2: Extract PDF text.
        extraction = extract_pdf_text(pdf_path)

        if extraction["total_characters"] < 100:

            return {
                "paper_id": paper_id,
                "title": title,
                "status": "failed",
                "reason": "Insufficient extractable PDF text. OCR may be required."
            }

        # Step 3: Save extracted text.
        save_extraction(
            paper_id=paper_id,
            extraction=extraction
        )

        # Step 4: Divide extracted text into chunks.
        chunks = chunk_document(
            extraction,
            chunk_size=800,
            overlap=100
        )

        if not chunks:

            return {
                "paper_id": paper_id,
                "title": title,
                "status": "failed",
                "reason": "No text chunks generated."
            }

        # Step 5: Save chunks.
        save_chunks(
            paper_id=paper_id,
            chunks=chunks
        )

        # Step 6: Generate embeddings and index in Qdrant.
        indexing_result = index_paper_chunks(
            paper_id=paper_id,
            project_id=project_id,
            chunks_file=f"storage/chunks/{paper_id}.json",
            paper_title=title,
            doi=paper.get("doi")
        )

        return {
            "paper_id": paper_id,
            "title": title,
            "status": "completed",
            "total_pages": extraction["total_pages"],
            "total_chunks": len(chunks),
            "indexed_chunks": indexing_result["indexed_count"]
        }

    except Exception as error:

        return {
            "paper_id": paper_id,
            "title": title,
            "status": "failed",
            "reason": str(error)
        }


def retrieve_research_papers(
    papers: list,
    project_id: int,
    max_papers: int = 5
) -> dict:

    if not papers:
        raise ValueError("No papers supplied to Retrieval Agent.")

    if not 1 <= max_papers <= 10:
        raise ValueError("max_papers must be between 1 and 10.")

    results = []

    selected_papers = papers[:max_papers]

    for index, paper in enumerate(selected_papers, start=1):

        print(
            f"\nRetrieval progress: {index}/{len(selected_papers)}"
        )

        # The discovery results are expected to have been saved
        # to PostgreSQL. Use their actual database paper IDs.
        paper_id = paper.get("paper_id")

        if not paper_id:
            results.append({
                "title": paper.get("title", "Unknown"),
                "status": "failed",
                "reason": (
                    "Database paper_id missing. "
                    "Save the discovered paper before retrieval."
                )
            })
            continue

        result = retrieve_and_process_paper(
            paper=paper,
            paper_id=paper_id,
            project_id=project_id
        )

        results.append(result)

    completed = sum(
        1 for item in results
        if item["status"] == "completed"
    )

    return {
        "agent": "Retrieval Agent",
        "status": "completed" if completed else "failed",
        "total_processed": len(results),
        "successful": completed,
        "failed": sum(
            1 for item in results
            if item["status"] == "failed"
        ),
        "skipped": sum(
            1 for item in results
            if item["status"] == "skipped"
        ),
        "results": results
    }