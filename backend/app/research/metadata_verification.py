from difflib import SequenceMatcher

from app.integrations.crossref import crossref_client


def normalize_title(title: str) -> str:
    return " ".join(
        title.lower().strip().split()
    )


def verify_paper_metadata(paper: dict) -> dict:

    doi = paper.get("doi")

    if not doi:
        return {
            "status": "no_doi",
            "message": "Paper does not have a DOI.",
            "verified": False
        }

    crossref_record = crossref_client.get_work(doi)

    if not crossref_record:
        return {
            "status": "not_found",
            "message": "DOI was not found in Crossref.",
            "verified": False
        }

    crossref_titles = crossref_record.get("title") or []
    crossref_title = (
        crossref_titles[0] if crossref_titles else ""
    )

    original_title = paper.get("title") or ""

    title_similarity = SequenceMatcher(
        None,
        normalize_title(original_title),
        normalize_title(crossref_title)
    ).ratio()

    crossref_doi = crossref_record.get("DOI", "")

    original_doi = doi.lower().replace(
        "https://doi.org/", ""
    ).replace(
        "http://doi.org/", ""
    ).strip()

    doi_matches = original_doi == crossref_doi.lower()

    # Crossref publication year can be available in several fields.
    date_info = (
        crossref_record.get("published-print")
        or crossref_record.get("published-online")
        or crossref_record.get("created")
        or {}
    )

    date_parts = date_info.get("date-parts") or []

    crossref_year = (
        date_parts[0][0]
        if date_parts and date_parts[0]
        else None
    )

    original_year = paper.get("publication_year")

    year_matches = (
        original_year is None
        or crossref_year is None
        or original_year == crossref_year
    )

    verified = (
        doi_matches
        and title_similarity >= 0.90
        and year_matches
    )

    return {
        "status": "verified" if verified else "mismatch",
        "verified": verified,
        "doi_matches": doi_matches,
        "title_similarity": round(title_similarity, 3),
        "original_title": original_title,
        "crossref_title": crossref_title,
        "original_year": original_year,
        "crossref_year": crossref_year,
        "message": (
            "Metadata successfully matched."
            if verified
            else "Some metadata fields did not match."
        )
    }