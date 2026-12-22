import time

import httpx

API_URL = "https://ai-gateway.vercel.sh/v1/embeddings"
ATTEMPTS = 5

# Qwen3 embedding models expect an instruction on questions, and none on documents.
QUESTION_TEMPLATE = (
    "Instruct: Given a question about research, retrieve paper abstracts that answer it\nQuery:{}"
)


class Embedder:
    def __init__(self, token: str, model: str, dimensions: int, client: httpx.Client | None = None):
        self.token = token
        self.model = model
        self.dimensions = dimensions
        self.client = client or httpx.Client(timeout=60)

    def embed_question(self, question: str) -> list[float]:
        return self.embed([QUESTION_TEMPLATE.format(question)])[0]

    def embed(self, texts: list[str]) -> list[list[float]]:
        body = {"model": self.model, "input": texts, "dimensions": self.dimensions}
        headers = {"Authorization": f"Bearer {self.token}"}
        for attempt in range(1, ATTEMPTS + 1):
            response = self.client.post(API_URL, json=body, headers=headers)
            temporary = response.status_code == 429 or response.status_code >= 500
            if not temporary or attempt == ATTEMPTS:
                break
            time.sleep(2**attempt)
        response.raise_for_status()
        rows = sorted(response.json()["data"], key=lambda row: row["index"])
        return [row["embedding"] for row in rows]
