import time
import tomllib
from collections.abc import Iterator
from pathlib import Path

import httpx
from pydantic import BaseModel

from papertrail.papers import Paper

API_URL = "https://api.openalex.org/works"
SHARED_FILTER = (
    "has_abstract:true,language:en,is_retracted:false,type:article|conference-paper|preprint|review"
)
COLUMNS = (
    "id,doi,display_name,publication_year,cited_by_count,authorships,"
    "primary_location,open_access,abstract_inverted_index"
)
PAGE_SIZE = 100
ATTEMPTS = 5


class Field(BaseModel):
    name: str
    label: str
    from_year: int
    to_year: int
    queries: list[str]

    def filters(self) -> list[str]:
        years = f"publication_year:{self.from_year}-{self.to_year}"
        return [f"{SHARED_FILTER},{years},{query}" for query in self.queries]


def load_fields(directory: Path) -> list[Field]:
    return [
        Field(name=path.stem, **tomllib.loads(path.read_text(encoding="utf-8")))
        for path in sorted(directory.glob("*.toml"))
    ]


class OpenAlex:
    def __init__(self, api_key: str | None = None, client: httpx.Client | None = None):
        self.api_key = api_key
        self.client = client or httpx.Client(timeout=60)

    def count(self, field: Field) -> int:
        """How many papers a field matches. Papers matched by two queries count twice."""
        return sum(
            self._get({"filter": filter_, "per_page": 1, "select": "id"})["meta"]["count"]
            for filter_ in field.filters()
        )

    def papers(self, field: Field) -> Iterator[Paper]:
        for filter_ in field.filters():
            cursor = "*"
            while cursor:
                page = self._get(
                    {
                        "filter": filter_,
                        "select": COLUMNS,
                        "per_page": PAGE_SIZE,
                        "cursor": cursor,
                    }
                )
                for work in page["results"]:
                    if paper := to_paper(work, field.name):
                        yield paper
                cursor = page["meta"]["next_cursor"] if page["results"] else None

    def _get(self, params: dict) -> dict:
        if self.api_key:
            params = params | {"api_key": self.api_key}
        for attempt in range(1, ATTEMPTS + 1):
            try:
                response = self.client.get(API_URL, params=params)
            except httpx.TransportError:
                if attempt == ATTEMPTS:
                    raise
            else:
                temporary = response.status_code == 429 or response.status_code >= 500
                if not temporary or attempt == ATTEMPTS:
                    if response.is_error:
                        # Not raise_for_status: its message would print the URL with the key.
                        raise RuntimeError(
                            f"OpenAlex returned {response.status_code}: {response.text[:300]}"
                        )
                    return response.json()
            time.sleep(2**attempt)
        raise AssertionError("unreachable")


def to_paper(work: dict, field: str) -> Paper | None:
    title = work.get("display_name")
    abstract = rebuild_abstract(work.get("abstract_inverted_index") or {})
    if not title or not abstract:
        return None
    location = work.get("primary_location") or {}
    return Paper(
        id=work["id"].rsplit("/", 1)[-1],
        title=title,
        abstract=abstract,
        fields=[field],
        authors=[
            name
            for authorship in work.get("authorships") or []
            if (name := (authorship.get("author") or {}).get("display_name"))
        ],
        year=work.get("publication_year"),
        venue=(location.get("source") or {}).get("display_name"),
        doi=work.get("doi"),
        url=work.get("doi") or location.get("landing_page_url") or work["id"],
        citations=work.get("cited_by_count") or 0,
        open_access=bool((work.get("open_access") or {}).get("is_oa")),
    )


def rebuild_abstract(inverted_index: dict[str, list[int]]) -> str:
    """OpenAlex stores abstracts as word -> positions; put the words back in order."""
    words = {position: word for word, positions in inverted_index.items() for position in positions}
    return " ".join(words[position] for position in sorted(words)).strip()
