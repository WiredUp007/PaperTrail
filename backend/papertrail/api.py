from functools import lru_cache
from typing import Annotated

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel

from papertrail.config import Settings
from papertrail.embeddings import Embedder
from papertrail.index import Mode, PaperIndex, Result, connect

app = FastAPI(title="PaperTrail")


class SearchResponse(BaseModel):
    question: str
    results: list[Result]


class Status(BaseModel):
    ready: bool
    papers: int


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_index() -> PaperIndex | None:
    """None until a database is configured."""
    settings = get_settings()
    if not settings.qdrant_url:
        return None
    client = connect(settings.qdrant_url, settings.qdrant_api_key, timeout=20)
    return PaperIndex(client, settings.qdrant_collection)


def get_embedder(
    settings: Annotated[Settings, Depends(get_settings)],
    x_vercel_oidc_token: Annotated[str | None, Header(include_in_schema=False)] = None,
) -> Embedder | None:
    # Vercel replaces its token within the hour, so read it from every request.
    token = settings.ai_gateway_api_key or x_vercel_oidc_token
    if not token:
        return None
    return Embedder(token, settings.embedding_model, settings.embedding_dimensions)


Index = Annotated[PaperIndex | None, Depends(get_index)]


@app.get("/status")
def status(index: Index) -> Status:
    papers = index.count() if index else 0
    return Status(ready=papers > 0, papers=papers)


@app.get("/search")
def search(
    index: Index,
    embedder: Annotated[Embedder | None, Depends(get_embedder)],
    q: Annotated[str, Query(min_length=2, max_length=300)],
    field: str | None = None,
    limit: Annotated[int, Query(ge=1, le=30)] = 10,
    mode: Mode = "hybrid",
) -> SearchResponse:
    if index is None or index.count() == 0:
        raise HTTPException(503, "No papers are loaded yet")
    if embedder is None and mode != "keywords":
        raise HTTPException(503, "Meaning search is not configured")
    try:
        results = index.search(q, embedder, limit=limit, field=field, mode=mode)
    except httpx.HTTPError as error:
        # Only the embedder uses httpx errors. Callers can still search by keywords.
        raise HTTPException(502, "Meaning search is unavailable") from error
    return SearchResponse(question=q, results=results)
