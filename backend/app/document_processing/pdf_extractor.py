import fitz
from pathlib import Path


def extract_pdf_text(pdf_path: str) -> dict:

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    document = fitz.open(path)

    try:
        metadata = document.metadata or {}

        pages = []
        full_text = []

        for page_number, page in enumerate(
            document,
            start=1
        ):

            page_text = page.get_text("text").strip()

            pages.append({
                "page_number": page_number,
                "text": page_text,
                "character_count": len(page_text)
            })

            if page_text:
                full_text.append(page_text)

        extracted_text = "\n\n".join(full_text)

        total_characters = len(extracted_text)

        return {
            "filename": path.name,
            "total_pages": len(document),
            "total_characters": total_characters,
            "is_scanned": total_characters < 100,
            "metadata": {
                "title": metadata.get("title"),
                "author": metadata.get("author"),
                "subject": metadata.get("subject"),
                "keywords": metadata.get("keywords")
            },
            "pages": pages,
            "full_text": extracted_text
        }

    finally:
        document.close()