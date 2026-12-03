
import httpx

OPENALEX_API_URL = "https://api.openalex.org/works"


class OpenAlexClient:
    def __init__(self):
        self.timeout = 30.0

    def search_works(self, search_query: str, per_page: int = 10):
        params = {
            "search": search_query,
            "per_page": min(max(per_page, 1), 25),
        }

        try:
            response = httpx.get(
                OPENALEX_API_URL,
                params=params,
                timeout=self.timeout,
                headers={
                    "User-Agent": "ResearchPilotAI/1.0"
                }
            )

            response.raise_for_status()
            data = response.json()

            return {
                "total_results": data.get("meta", {}).get("count", 0),
                "results": data.get("results", [])
            }

        except httpx.TimeoutException:
            raise RuntimeError("OpenAlex request timed out.")

        except httpx.HTTPStatusError as error:
            raise RuntimeError(
                f"OpenAlex returned HTTP {error.response.status_code}"
            )

        except httpx.RequestError as error:
            raise RuntimeError(
                f"Could not connect to OpenAlex: {error}"
            )


openalex_client = OpenAlexClient()
