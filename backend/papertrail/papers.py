import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from pydantic import BaseModel


class Paper(BaseModel):
    id: str
    title: str
    abstract: str
    fields: list[str] = []
    authors: list[str] = []
    year: int | None = None
    venue: str | None = None
    doi: str | None = None
    url: str | None = None
    citations: int = 0
    open_access: bool = False

    @property
    def text(self) -> str:
        """The text that gets indexed, for both meaning and keyword search."""
        return f"{self.title}\n\n{self.abstract}"


def deduplicate(papers: Iterable[Paper]) -> Iterator[Paper]:
    """Merge papers that share an id, a DOI or a title, keeping the most cited version.

    A paper found through several fields keeps all of them.
    """
    kept: dict[int, Paper] = {}
    seen: dict[tuple[str, str], int] = {}

    for position, paper in enumerate(papers):
        keys = _identities(paper)
        matches = sorted({seen[key] for key in keys if key in seen})
        group = [kept.pop(match) for match in matches] + [paper]
        best = max(group, key=lambda candidate: candidate.citations)
        fields = sorted({field for member in group for field in member.fields})
        slot = matches[0] if matches else position
        kept[slot] = best.model_copy(update={"fields": fields})

        for key, owner in list(seen.items()) if len(matches) > 1 else []:
            if owner in matches:
                seen[key] = slot
        for key in keys:
            seen[key] = slot

    yield from (kept[slot] for slot in sorted(kept))


def _identities(paper: Paper) -> list[tuple[str, str]]:
    keys = [("id", paper.id)]
    if paper.doi:
        keys.append(("doi", paper.doi.lower()))
    title = "".join(char for char in paper.title.casefold() if char.isalnum())
    # Short titles such as "Editorial" are shared by unrelated papers.
    if len(title) >= 25:
        keys.append(("title", title))
    return keys


def write_papers(path: Path, papers: Iterable[Paper]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    count = 0
    with partial.open("w", encoding="utf-8") as file:
        for paper in papers:
            file.write(paper.model_dump_json() + "\n")
            count += 1
    partial.replace(path)
    return count


def read_papers(path: Path) -> Iterator[Paper]:
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield Paper.model_validate(json.loads(line))
