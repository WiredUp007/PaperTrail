"""The search index: one Qdrant collection holding meaning and keyword vectors.

Nothing here depends on the live collection. Pass another collection name to index and
search a different set of papers, such as a benchmark.
"""

import uuid
from collections.abc import Iterable, Iterator
from itertools import batched
from typing import Literal

from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from papertrail.embeddings import Embedder
from papertrail.papers import Paper

MEANING = "meaning"
KEYWORDS = "keywords"
# Qdrant computes these keyword vectors itself.
KEYWORD_MODEL = "qdrant/bm25"
# Large, because the free AI Gateway tier limits requests a minute far more than text.
EMBED_SIZE = 1000
# Smaller, because Qdrant limits the size of one request.
STORE_SIZE = 250
# How many papers each ranking contributes before the two are merged.
CANDIDATES = 100

Mode = Literal["hybrid", "meaning", "keywords"]


class Result(BaseModel):
    paper: Paper
    score: float


def connect(url: str, api_key: str | None, timeout: int) -> QdrantClient:
    # Without port=None the client adds 6333 to a URL that has no port, which some networks block.
    return QdrantClient(url=url, port=None, api_key=api_key, timeout=timeout)


class PaperIndex:
    def __init__(self, client: QdrantClient, collection: str):
        self.client = client
        self.collection = collection

    def create(self, dimensions: int) -> None:
        """Create the collection if it is missing."""
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={
                MEANING: models.VectorParams(size=dimensions, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={
                KEYWORDS: models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )
        for name, schema in {
            "fields": models.PayloadSchemaType.KEYWORD,
            "year": models.PayloadSchemaType.INTEGER,
        }.items():
            self.client.create_payload_index(self.collection, name, schema)

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection).count

    def add(self, papers: Iterable[Paper], embedder: Embedder) -> Iterator[int]:
        """Index papers, skipping those already present. Yields the running total handled."""
        handled = 0
        for batch in batched(papers, EMBED_SIZE):
            ids = {_point_id(paper): paper for paper in batch}
            present = self.client.retrieve(self.collection, list(ids), with_payload=False)
            for point in present:
                ids.pop(str(point.id))
            if ids:
                vectors = embedder.embed([paper.text for paper in ids.values()])
                points = [
                    models.PointStruct(
                        id=id_,
                        vector={MEANING: vector, KEYWORDS: _keywords(paper.text)},
                        payload=paper.model_dump(),
                    )
                    for (id_, paper), vector in zip(ids.items(), vectors, strict=True)
                ]
                for part in batched(points, STORE_SIZE):
                    self.client.upsert(self.collection, list(part))
            handled += len(batch)
            yield handled

    def search(
        self,
        question: str,
        embedder: Embedder | None,
        *,
        limit: int = 10,
        field: str | None = None,
        mode: Mode = "hybrid",
    ) -> list[Result]:
        """Find papers. Only keyword mode works without an embedder."""
        only = (
            models.Filter(
                must=[models.FieldCondition(key="fields", match=models.MatchValue(value=field))]
            )
            if field
            else None
        )
        queries: dict[str, list[float] | models.Document] = {}
        if mode != "meaning":
            queries[KEYWORDS] = _keywords(question)
        if mode != "keywords":
            if embedder is None:
                raise ValueError(f"{mode} search needs an embedder")
            queries[MEANING] = embedder.embed_question(question)

        if mode == "hybrid":
            response = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=query, using=name, filter=only, limit=CANDIDATES)
                    for name, query in queries.items()
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
            )
        else:
            [(name, query)] = queries.items()
            response = self.client.query_points(
                self.collection, query=query, using=name, query_filter=only, limit=limit
            )
        return [
            Result(paper=Paper.model_validate(point.payload), score=point.score)
            for point in response.points
        ]


def _keywords(text: str) -> models.Document:
    return models.Document(text=text, model=KEYWORD_MODEL)


def _point_id(paper: Paper) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, paper.id))
