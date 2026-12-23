import httpx
import pytest

from papertrail import embeddings
from papertrail.embeddings import Embedder

BUSY = httpx.Response(429, headers={"retry-after": "60"})
READY = httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})


@pytest.fixture
def waits(monkeypatch):
    waits = []
    monkeypatch.setattr(embeddings.time, "sleep", waits.append)
    return waits


def embedder(*replies: httpx.Response) -> Embedder:
    remaining = iter(replies)
    transport = httpx.MockTransport(lambda _: next(remaining))
    return Embedder("token", "model", 1, httpx.Client(transport=transport))


def test_waits_as_long_as_the_gateway_asks(waits):
    assert embedder(BUSY, READY).embed(["text"]) == [[1.0]]
    assert waits == [60]


def test_a_question_does_not_wait(waits):
    with pytest.raises(httpx.HTTPStatusError):
        embedder(BUSY, READY).embed_question("text")
    assert waits == []
