import time

import httpx

API_URL = "https://ai-gateway.vercel.sh/v1/embeddings"
ATTEMPTS = 6

# Qwen3 embedding models expect an instruction on questions, and none on documents.
QUESTION_TEMPLATE = (
    "Instruct: Given a question about research, retrieve paper abstracts that answer it\nQuery:{}"
)


class Embedder:
    def __init__(self, token: str, model: str, dimensions: int, client: httpx.Client | None = None):
        self.token = token
        self.model = model
        self.dimensions = dimensions
        self.client = client or httpx.Client(timeout=120)

    def embed_question(self, question: str) -> list[float]:
        """Fails at once when the gateway is busy, because someone is waiting."""
        response = self._post([QUESTION_TEMPLATE.format(question)], timeout=10)
        return _vectors(response)[0]

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Waits and tries again when the gateway is busy."""
        for attempt in range(1, ATTEMPTS + 1):
            response = self._post(texts, timeout=120)
            temporary = response.status_code == 429 or response.status_code >= 500
            if not temporary or attempt == ATTEMPTS:
                break
            requested = response.headers.get("retry-after", "")
            time.sleep(int(requested) if requested.isdigit() else 2**attempt)
        return _vectors(response)

    def _post(self, texts: list[str], timeout: int) -> httpx.Response:
        return self.client.post(
            API_URL,
            json={"model": self.model, "input": texts, "dimensions": self.dimensions},
            headers={"Authorization": f"Bearer {self.token}"},
            timeout=timeout,
        )


def _vectors(response: httpx.Response) -> list[list[float]]:
    response.raise_for_status()
    rows = sorted(response.json()["data"], key=lambda row: row["index"])
    return [row["embedding"] for row in rows]
