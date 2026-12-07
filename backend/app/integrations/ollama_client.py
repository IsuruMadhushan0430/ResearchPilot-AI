import httpx

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:3b"


class OllamaClient:

    def __init__(self):
        self.timeout = 900.0

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        output_format=None
    ) -> str:

        payload = {
            "model": OLLAMA_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_ctx": 12288,
                "num_predict": 1200
            }
        }

        if output_format is not None:
            payload["format"] = output_format

        try:
            response = httpx.post(
                OLLAMA_URL,
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()

            data = response.json()

            return data["message"]["content"]

        except httpx.ConnectError:
            raise RuntimeError(
                "Cannot connect to Ollama. "
                "Make sure Ollama is running."
            )

        except httpx.TimeoutException:
            raise RuntimeError(
                "Ollama request timed out."
            )

        except httpx.HTTPStatusError as error:
            raise RuntimeError(
                f"Ollama returned HTTP {error.response.status_code}"
            )

        except (KeyError, ValueError):
            raise RuntimeError(
                "Ollama returned an unexpected response."
            )


ollama_client = OllamaClient()