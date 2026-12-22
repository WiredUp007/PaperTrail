from papertrail.papers import Paper, deduplicate, read_papers, write_papers


def paper(id: str, **values) -> Paper:
    return Paper(**{"id": id, "title": f"Title {id}", "abstract": "Text"} | values)


def test_keeps_one_copy_of_a_paper_and_all_its_fields():
    papers = [paper("W1", fields=["energy"]), paper("W2"), paper("W1", fields=["ai"])]

    result = list(deduplicate(papers))

    assert [p.id for p in result] == ["W1", "W2"]
    assert result[0].fields == ["ai", "energy"]


def test_keeps_the_most_cited_version_of_the_same_title():
    title = "Peer-to-peer energy trading: a review"
    papers = [
        paper("W1", title=title, citations=2),
        paper("W2", title=title.upper() + ".", citations=9),
    ]

    assert [p.id for p in deduplicate(papers)] == ["W2"]


def test_does_not_merge_short_shared_titles():
    papers = [paper("W1", title="Editorial"), paper("W2", title="Editorial")]

    assert len(list(deduplicate(papers))) == 2


def test_merges_versions_that_a_later_paper_connects():
    title = "Peer-to-peer energy trading: a review"
    papers = [
        paper("W1", doi="https://doi.org/10.1/A"),
        paper("W2", title=title),
        paper("W3", title=title, doi="https://doi.org/10.1/a", citations=5),
        paper("W1"),
    ]

    assert [p.id for p in deduplicate(papers)] == ["W3"]


def test_papers_survive_a_round_trip_to_disk(tmp_path):
    papers = [paper("W1", authors=["Zoë"]), paper("W2")]

    assert write_papers(tmp_path / "data" / "papers.jsonl", papers) == 2
    assert list(read_papers(tmp_path / "data" / "papers.jsonl")) == papers
