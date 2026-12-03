import httpx
from urllib.parse import quote

CROSSREF_API_URL = "https://api.crossref.org/works/"


class CrossrefClient:

    def __init__(self):
        self.timeout = 20.0

    def get_work(self, doi: str):
        clean_doi = doi.strip()

        for prefix in (
            "https://doi.org/",
            "http://doi.org/",
            "https://dx.doi.org/",
            "http://dx.doi.org/"
        ):
            if clean_doi.lower().startswith(prefix):
                clean_doi = clean_doi[len(prefix):]
                break

        if not clean_doi:
            return None

        url = CROSSREF_API_URL + quote(clean_doi, safe="/")

        try:
            response = httpx.get(
                url,
                timeout=self.timeout,
                headers={
                    "User-Agent": "ResearchPilotAI/1.0"
                }
            )

            if response.status_code == 404:
                return None

            response.raise_for_status()

            data = response.json()
            return data.get("message")

        except httpx.HTTPStatusError as error:
            raise RuntimeError(
                f"Crossref returned HTTP {error.response.status_code}"
            )

        except httpx.RequestError as error:
            raise RuntimeError(
                f"Crossref connection failed: {error}"
            )


crossref_client = CrossrefClient()