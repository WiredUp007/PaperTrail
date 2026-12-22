# PaperTrail

A search engine that finds research papers by meaning. Ask for "battery sharing between
households" and it should find papers on peer-to-peer energy trading, even when they share no words.

## How it fits together

| Folder | What it holds |
| --- | --- |
| `backend/` | Python. Downloads papers from OpenAlex, indexes them in Qdrant, and serves the search API with FastAPI |
| `backend/fields/` | One file per research field, saying which papers belong to it |
| `web/` | The Next.js website |

Every search runs twice, once by meaning (Qwen3 embeddings through Vercel AI Gateway) and once by
keyword (BM25, computed by Qdrant), and Qdrant merges the two rankings.

`vercel.json` deploys the website and the API as one Vercel project. Only the website is public. It
reaches the API privately through `API_URL`, which Vercel sets.

## Run it locally

You need [uv](https://docs.astral.sh/uv/), Node 22 or later with pnpm, and Docker.

```sh
docker run -p 6333:6333 qdrant/qdrant

cd backend
cp .env.example .env        # then fill in the keys
uv sync
uv run papertrail download --limit 100
uv run papertrail index
uv run papertrail search "battery sharing between households"
uv run uvicorn papertrail.api:app --reload
```

In a second terminal:

```sh
cd web
pnpm install
API_URL=http://localhost:8000 pnpm dev
```

## Settings

| Name | Needed for | Where it comes from |
| --- | --- | --- |
| `QDRANT_URL`, `QDRANT_API_KEY` | Everything | The cluster page in [Qdrant Cloud](https://cloud.qdrant.io) |
| `OPENALEX_API_KEY` | Downloading more than 100 papers per query | [OpenAlex settings](https://openalex.org/settings/api-key) |
| `AI_GATEWAY_API_KEY` | Indexing, and meaning search outside Vercel | The AI Gateway page in Vercel |

On Vercel, only the two Qdrant settings are needed. Requests there carry their own AI Gateway token.

## Add a research field

Copy a file in `backend/fields/`, change its label, years and OpenAlex queries, then run
`papertrail count` to see its size. Run `download` and `index` again to add it. Papers already in the
index are skipped, so their field labels do not change; to relabel them, delete the collection first.

## Tests

```sh
cd backend && QDRANT_TEST_URL=http://localhost:6333 uv run pytest
cd web && pnpm lint && pnpm build
```

Without `QDRANT_TEST_URL`, the tests that need a database are skipped.
