import httpx
import pytest

from papertrail import openalex
from papertrail.cli import FIELDS_DIRECTORY
from papertrail.openalex import Field, OpenAlex, load_fields, rebuild_abstract

FIELD = Field(name="energy", label="Energy", from_year=2022, to_year=2026, queries=["a:1", "b:2"])


def work(id: str) -> dict:
    return {
        "id": f"https://openalex.org/{id}",
        "display_name": "A paper",
        "abstract_inverted_index": {"again": [2], "Trade": [0], "power": [1]},
        "authorships": [{"author": {"display_name": "Ada"}}],
        "primary_location": {"source": None},
    }


def client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_rebuilds_repeated_words_in_order():
    assert rebuild_abstract({"to": [0, 2], "peer": [1, 3]}) == "to peer to peer"


def test_follows_every_page_of_every_query():
    requests = []

    def handler(request):
        params = dict(request.url.params)
        requests.append((params["filter"].rsplit(",", 1)[-1], params["cursor"]))
        first = params["cursor"] == "*"
        return httpx.Response(
            200,
            json={
                "meta": {"next_cursor": "next"},
                "results": [work(f"W{len(requests)}")] if first else [],
            },
        )

    papers = list(OpenAlex(client=client(handler)).papers(FIELD))

    assert requests == [("a:1", "*"), ("a:1", "next"), ("b:2", "*"), ("b:2", "next")]
    assert [paper.id for paper in papers] == ["W1", "W3"]
    assert papers[0].abstract == "Trade power again"
    assert papers[0].fields == ["energy"]


def test_retries_when_busy(monkeypatch):
    monkeypatch.setattr(openalex.time, "sleep", lambda _: None)
    replies = iter([httpx.Response(429), httpx.Response(200, json={"meta": {"count": 7}})])
    one_query = FIELD.model_copy(update={"queries": ["a:1"]})

    assert OpenAlex(client=client(lambda _: next(replies))).count(one_query) == 7


def test_errors_do_not_reveal_the_key():
    source = OpenAlex("secret-key", client(lambda _: httpx.Response(403, text="No")))

    with pytest.raises(RuntimeError) as error:
        source.count(FIELD)

    assert "secret-key" not in str(error.value)


def test_field_files_load():
    assert {field.name for field in load_fields(FIELDS_DIRECTORY)} >= {"energy", "ai"}
