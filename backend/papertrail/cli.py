import argparse
from itertools import chain, islice
from pathlib import Path

from qdrant_client import QdrantClient

from papertrail.config import Settings
from papertrail.embeddings import Embedder
from papertrail.index import PaperIndex
from papertrail.openalex import OpenAlex, load_fields
from papertrail.papers import deduplicate, read_papers, write_papers

FIELDS_DIRECTORY = Path(__file__).parent.parent / "fields"
DEFAULT_FILE = Path("data/papers.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(prog="papertrail")
    commands = parser.add_subparsers(required=True)

    count = commands.add_parser("count", help="show how many papers each field matches")
    count.set_defaults(run=run_count)

    download = commands.add_parser("download", help="download papers from OpenAlex to a file")
    download.add_argument("--file", type=Path, default=DEFAULT_FILE)
    download.add_argument("--limit", type=int, help="papers per field, for a quick trial")
    download.set_defaults(run=run_download)

    index = commands.add_parser("index", help="load a file of papers into Qdrant")
    index.add_argument("--file", type=Path, default=DEFAULT_FILE)
    index.add_argument("--collection", help="Qdrant collection, if not the live one")
    index.set_defaults(run=run_index)

    search = commands.add_parser("search", help="search the index")
    search.add_argument("question")
    search.add_argument("--mode", choices=["hybrid", "meaning", "keywords"], default="hybrid")
    search.add_argument("--field")
    search.add_argument("--collection", help="Qdrant collection, if not the live one")
    search.set_defaults(run=run_search)

    args = parser.parse_args()
    args.run(args, Settings())


def run_count(args: argparse.Namespace, settings: Settings) -> None:
    source = OpenAlex(settings.openalex_api_key)
    for field in load_fields(FIELDS_DIRECTORY):
        print(f"{field.label}: {source.count(field):,}")


def run_download(args: argparse.Namespace, settings: Settings) -> None:
    source = OpenAlex(settings.openalex_api_key)
    fields = load_fields(FIELDS_DIRECTORY)
    papers = chain.from_iterable(islice(source.papers(field), args.limit) for field in fields)
    print(f"Saved {write_papers(args.file, deduplicate(papers)):,} papers to {args.file}")


def run_index(args: argparse.Namespace, settings: Settings) -> None:
    index = _index(args, settings)
    index.create(settings.embedding_dimensions)
    for handled in index.add(read_papers(args.file), _embedder(settings)):
        print(f"\r{handled:,} papers", end="", flush=True)
    print(f"\nThe collection now holds {index.count():,} papers")


def run_search(args: argparse.Namespace, settings: Settings) -> None:
    embedder = None if args.mode == "keywords" else _embedder(settings)
    results = _index(args, settings).search(
        args.question, embedder, mode=args.mode, field=args.field
    )
    for rank, result in enumerate(results, start=1):
        print(f"{rank:2}. {result.paper.title} ({result.paper.year})\n    {result.paper.url}")


def _index(args: argparse.Namespace, settings: Settings) -> PaperIndex:
    if not settings.qdrant_url:
        raise SystemExit("Set QDRANT_URL first. See the README.")
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=60)
    return PaperIndex(client, args.collection or settings.qdrant_collection)


def _embedder(settings: Settings) -> Embedder:
    if not settings.ai_gateway_api_key:
        raise SystemExit("Set AI_GATEWAY_API_KEY first. See the README.")
    return Embedder(
        settings.ai_gateway_api_key, settings.embedding_model, settings.embedding_dimensions
    )
