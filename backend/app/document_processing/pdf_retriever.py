import os
import re
from pathlib import Path
from urllib.parse import urlparse

import httpx


BASE_DIR = Path(__file__).resolve().parents[2]

PDF_STORAGE_DIR = BASE_DIR / "storage" / "papers"

MAX_PDF_SIZE = 25 * 1024 * 1024  # 25 MB

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/octet-stream"
}


def safe_filename(paper_id: int, title: str) -> str:
    clean_title = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        title
    )[:60]

    return f"{paper_id}_{clean_title}.pdf"


def download_open_access_pdf(
    paper_id: int,
    paper: dict
) -> dict:

    if not paper.get("is_open_access"):
        return {
            "success": False,
            "status": "not_open_access",
            "message": "This paper is not marked as Open Access."
        }

    pdf_url = paper.get("pdf_url")

    if not pdf_url:
        return {
            "success": False,
            "status": "pdf_unavailable",
            "message": "No PDF URL is available."
        }

    parsed_url = urlparse(pdf_url)

    if (
        parsed_url.scheme != "https"
        or not parsed_url.hostname
        or parsed_url.hostname in {
            "localhost",
            "127.0.0.1",
            "::1"
        }
    ):
        return {
            "success": False,
            "status": "invalid_url",
            "message": "Only valid HTTPS PDF URLs are accepted."
        }

    PDF_STORAGE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = safe_filename(
        paper_id,
        paper.get("title", "paper")
    )

    destination = PDF_STORAGE_DIR / filename
    temporary_path = destination.with_suffix(".part")

    try:
        with httpx.stream(
            "GET",
            pdf_url,
            timeout=60.0,
            follow_redirects=False,
            headers={
                "User-Agent": "ResearchPilotAI/1.0",
                "Accept": "application/pdf"
            }
        ) as response:

            response.raise_for_status()

            content_type = (
                response.headers.get(
                    "content-type", ""
                ).split(";")[0].strip().lower()
            )

            if content_type not in ALLOWED_CONTENT_TYPES:
                return {
                    "success": False,
                    "status": "invalid_content_type",
                    "message": f"Unexpected content type: {content_type}"
                }

            content_length = response.headers.get(
                "content-length"
            )

            if content_length:
                if int(content_length) > MAX_PDF_SIZE:
                    return {
                        "success": False,
                        "status": "file_too_large",
                        "message": "PDF exceeds the 25 MB limit."
                    }

            downloaded = 0
            first_chunk = True

            with open(temporary_path, "wb") as file:

                for chunk in response.iter_bytes(
                    chunk_size=8192
                ):

                    if not chunk:
                        continue

                    downloaded += len(chunk)

                    if downloaded > MAX_PDF_SIZE:
                        raise ValueError(
                            "PDF exceeds the 25 MB limit."
                        )

                    if first_chunk:
                        if not chunk.startswith(b"%PDF-"):
                            raise ValueError(
                                "Downloaded file is not a valid PDF."
                            )

                        first_chunk = False

                    file.write(chunk)

            if downloaded == 0:
                raise ValueError("Downloaded file is empty.")

        os.replace(temporary_path, destination)

        return {
            "success": True,
            "status": "downloaded",
            "filename": filename,
            "file_path": str(destination),
            "file_size_bytes": downloaded
        }

    except httpx.HTTPStatusError as error:
        return {
            "success": False,
            "status": "http_error",
            "message": f"HTTP {error.response.status_code}"
        }

    except Exception as error:
        return {
            "success": False,
            "status": "download_failed",
            "message": str(error)
        }

    finally:
        if temporary_path.exists():
            temporary_path.unlink()