"""Runs against a real Qdrant server, because it computes the keyword vectors itself."""

import json
import os
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from papertrail import api
from papertrail.embeddings import Embedder
from papertrail.index import PaperIndex
from papertrail.papers import Paper

URL = os.environ.get("QDRANT_TEST_URL")
pytestmark = pytest.mark.skipif(not URL, reason="set QDRANT_TEST_URL to a Qdrant server")

PAPERS = [
    Paper(
        id="W1",
        title="Peer-to-peer electricity trading",
        abstract="Neighbours sell surplus solar power to each other.",
        fields=["energy"],
    ),
    Paper(
        id="W2",
        title="Attention in transformer models",
        abstract="Language models weigh every token.",
        fields=["ai"],
    ),
    Paper(
        id="W3",
        title="Forecasting grid demand with neural networks",
        abstract="Networks predict electricity use.",
        fields=["ai", "energy"],
    ),
]


def fake_embedder(calls: list | None = None) -> Embedder:
    """Points a text at one of two directions: about sharing between homes, or not."""

    def reply(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        if calls is not None:
            calls.append(len(texts))
        vectors = [
            [1.0, 0.1] if any(word in text for word in ("Neighbours", "households")) else [0.1, 1.0]
            for text in texts
        ]
        # Out of order on purpose: the API labels each vector with its position.
        data = [{"index": i, "embedding": vector} for i, vector in enumerate(vectors)][::-1]
        return httpx.Response(200, json={"data": data})

    return Embedder("token", "model", 2, httpx.Client(transport=httpx.MockTransport(reply)))


@pytest.fixture
def index():
    client = QdrantClient(url=URL)
    index = PaperIndex(client, f"test-{uuid.uuid4()}")
    index.create(dimensions=2)
    list(index.add(PAPERS, fake_embedder()))
    yield index
    client.delete_collection(index.collection)


def ids(results) -> list[str]:
    return [result.paper.id for result in results]


def test_meaning_search_finds_a_paper_that_shares_no_words(index):
    question = "battery sharing between households"

    assert ids(index.search(question, fake_embedder(), mode="meaning"))[0] == "W1"
    assert index.search(question, None, mode="keywords") == []


def test_keyword_search_matches_other_forms_of_a_word(index):
    assert ids(index.search("network forecast", None, mode="keywords")) == ["W3"]


def test_hybrid_search_returns_whole_papers(index):
    results = index.search("electricity for households", fake_embedder())

    assert results[0].paper == PAPERS[0]
    assert len(results) == 3


@pytest.mark.parametrize("mode", ["hybrid", "meaning"])
def test_filters_by_field(index, mode):
    results = index.search("electricity", fake_embedder(), field="ai", mode=mode)

    assert set(ids(results)) == {"W2", "W3"}


def test_adding_again_skips_papers_already_present(index):
    calls = []

    assert list(index.add(PAPERS, fake_embedder(calls))) == [3]
    assert calls == []
    assert index.count() == 3


def test_api_serves_results(index):
    api.app.dependency_overrides[api.get_index] = lambda: index
    api.app.dependency_overrides[api.get_embedder] = lambda: fake_embedder()
    try:
        client = TestClient(api.app)
        status = client.get("/status").json()
        body = client.get("/search", params={"q": "households", "limit": 1}).json()
    finally:
        api.app.dependency_overrides.clear()

    assert status == {"ready": True, "papers": 3}
    assert [result["paper"]["id"] for result in body["results"]] == ["W1"]
