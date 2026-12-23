import httpx
import pytest
from fastapi.testclient import TestClient

from papertrail import api
from papertrail.config import Settings


@pytest.fixture
def client():
    api.app.dependency_overrides[api.get_settings] = lambda: Settings(_env_file=None)
    api.app.dependency_overrides[api.get_index] = lambda: None
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_status_before_a_database_is_configured(client):
    assert client.get("/status").json() == {"ready": False, "papers": 0}


def test_search_before_papers_are_loaded(client):
    response = client.get("/search", params={"q": "battery sharing"})

    assert response.status_code == 503
    assert response.json() == {"detail": "No papers are loaded yet"}


def test_rejects_an_overlong_question(client):
    assert client.get("/search", params={"q": "a" * 301}).status_code == 422


def test_uses_the_token_vercel_sends():
    settings = Settings(_env_file=None, ai_gateway_api_key=None)

    assert api.get_embedder(settings, "from-vercel").token == "from-vercel"
    assert api.get_embedder(settings, None) is None


def test_reports_when_meaning_search_is_unavailable(client):
    class BusyIndex:
        def count(self):
            return 1

        def search(self, *args, **kwargs):
            raise httpx.ConnectError("busy")

    api.app.dependency_overrides[api.get_index] = BusyIndex
    api.app.dependency_overrides[api.get_embedder] = lambda: object()

    assert client.get("/search", params={"q": "battery sharing"}).status_code == 502
