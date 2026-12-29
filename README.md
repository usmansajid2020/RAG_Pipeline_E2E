# Fieldnotes — End-to-End RAG Pipeline

[![CI](https://github.com/usmansajid2020/RAG_Pipeline_E2E/actions/workflows/ci.yml/badge.svg)](https://github.com/usmansajid2020/RAG_Pipeline_E2E/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![React](https://img.shields.io/badge/frontend-React%20%2B%20TypeScript-61dafb)

A self-hostable retrieval-augmented generation (RAG) workspace. Ingest PDF,
DOCX, Markdown, and text documents; retrieve relevant passages with hybrid
dense + lexical ranking; and answer questions with inspectable, validated
source citations.

Fieldnotes is built to be run, evaluated, and extended: a zero-download demo
profile for a first look, a persistent Qdrant + Ollama stack for local models,
and an OpenAI-compatible provider boundary for hosted models.

## Quickstart: zero-download demo

The demo profile needs no API key and downloads no model weights. It uses a
deterministic hashing embedder, an in-memory vector store, and extractive
answers copied from retrieved passages. Data resets when the API restarts.

```sh
docker compose -f docker-compose.demo.yml up --build
```

Open <http://localhost:5173>, upload a document from `samples/`, and ask a
question. API docs are at <http://localhost:5173/docs>.

To run the included evaluation against the demo:

```sh
python scripts/evaluate.py --ingest-samples
```

## Full local stack: Qdrant + Ollama

Prerequisites: Docker with Compose and enough disk space for container images
and local model weights.

```sh
cp .env.example .env          # PowerShell: Copy-Item .env.example .env
docker compose up --build -d
docker compose exec ollama ollama pull qwen2.5:3b
docker compose exec ollama ollama pull nomic-embed-text
```

Open <http://localhost:5173>. The API is at <http://localhost:8000>, with
readiness at `/api/health/ready` and Prometheus-style metrics at
`/api/metrics`. Qdrant and Ollama data persist in named Docker volumes.
`docker compose down` stops the stack without deleting data;
`docker compose down -v` deletes the volumes.

## Hosted / OpenAI-compatible provider

Edit `.env` before starting or restarting the API:

```dotenv
LLM_PROVIDER=openai-compatible
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=replace-with-your-key
CHAT_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
QDRANT_COLLECTION=knowledge-openai
```

Use a new `QDRANT_COLLECTION` when changing embedding models: collections are
created for one vector dimension, and incompatible dimensions are rejected
with an explicit error instead of silently mixing embeddings. Never commit a
real `.env`.

## How it works

```mermaid
flowchart LR
    User[User / browser] --> UI[React UI<br/>nginx]
    UI -->|/api| API[FastAPI]
    API --> Parse[Parsers<br/>PDF · DOCX · MD · TXT]
    Parse --> Chunk[Structure-aware<br/>chunking + provenance]
    Chunk --> Embed[Embeddings<br/>Ollama / hosted / demo]
    Embed --> Qdrant[(Qdrant<br/>or in-memory demo)]
    API -->|query embedding| Qdrant
    Qdrant -->|dense candidates| Rank[Hybrid ranking<br/>BM25 + RRF + dedupe]
    Rank --> Gate{Relevance<br/>gate}
    Gate -->|too weak| Abstain[Abstain]
    Gate -->|grounded context| Model[Chat model<br/>or extractive demo]
    Model --> Cite[Citation<br/>validation]
    Cite --> UI
```

Key behaviours:

- **Provenance:** chunks retain filename, section heading, PDF page number,
  character offsets, content hash, ingestion time, and embedding model.
- **Deduplication:** identical document content is detected by SHA-256 and is
  not indexed twice, even under a different filename.
- **Hybrid retrieval:** dense candidates are re-ranked with BM25 lexical
  scoring and reciprocal-rank fusion; near-duplicate overlapping chunks are
  removed and one document cannot monopolise the context by default.
- **Abstention:** if the best passage is below the relevance threshold, the
  API abstains instead of asking the model to guess.
- **Citation validation:** citations pointing at sources that were not
  returned are stripped, and responses report `grounded`, cited source
  numbers, latency, and retrieval diagnostics.
- **Guardrails:** upload size, extracted-text, PDF-page, DOCX-expansion, and
  chunk-count limits; file-signature checks; bounded embedding batches;
  provider timeouts/retries.
- **Operations:** liveness/readiness with component status, request IDs,
  structured JSON logs, response-time headers, and `/api/metrics`.

See [docs/architecture.md](docs/architecture.md) for design decisions and
trade-offs, [docs/evaluation.md](docs/evaluation.md) for evaluation, and
[docs/operations.md](docs/operations.md) for running and troubleshooting.

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /api/documents` | Ingest one PDF/DOCX/Markdown/text file |
| `GET /api/documents` | List indexed documents |
| `GET /api/stats` | Corpus statistics: document/chunk totals, chunks per document, counts by content type, embedding models, ingestion range |
| `GET /api/documents/{id}/chunks` | Indexed chunks in order with section/page/offset provenance; `limit` (1–200, default 50) and `offset` pagination |
| `GET /api/documents/{id}` | One document's summary by ID |
| `PUT /api/documents/{id}` | Replace a document's content and re-index it under the same ID |
| `DELETE /api/documents/{id}` | Delete a document and its chunks |
| `POST /api/ask` | Ask a question; optional `top_k`, `document_ids`, `filenames`, `min_score` |
| `POST /api/search` | Ranked passages and retrieval diagnostics only, no chat-model call; same optional filters as `/api/ask` |
| `GET /api/health/live` | Process liveness |
| `GET /api/health/ready` | Vector-store and model-provider readiness |
| `GET /api/metrics` | Prometheus-style process metrics |
| `GET /docs` | Interactive OpenAPI documentation |

```sh
curl -F "file=@samples/security-baseline.md" http://localhost:8000/api/documents
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What should staff do if they suspect a security incident?"}'
```

To inspect retrieval without generating an answer — for example while
tuning `RETRIEVAL_MIN_SCORE`, chunking, or filters — use `/api/search`.
It returns the same ranked sources and diagnostics as `/api/ask`, and
passages below the relevance threshold are included with
`meets_threshold: false` instead of triggering abstention:

To inspect how a document was parsed and chunked — for example when a
passage is missing from search results, or a section heading or PDF page
looks wrong — list its indexed chunks in order (`total` is the full chunk
count; page through with `limit`/`offset`):

```sh
curl "http://localhost:8000/api/documents/<document-id>/chunks?limit=20&offset=0"
curl http://localhost:8000/api/stats
```

When a source file changes, replace it in place instead of deleting and
re-uploading: the document keeps its ID (so `document_ids` filters keep
working), `ingested_at` is preserved and `updated_at` moves. Replacing
with identical content is a no-op (`duplicate: true`); content already
indexed as a different document returns 409 so one text never lives
under two IDs:

```sh
curl -X PUT -F "file=@samples/security-baseline.md" \
  http://localhost:8000/api/documents/<document-id>
curl http://localhost:8000/api/documents/<document-id>
```

```sh
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query":"security incident reporting","top_k":3}'
```

## Evaluation

With either stack running:

```sh
python scripts/evaluate.py --ingest-samples
python scripts/evaluate.py --json --min-source-hit-rate 0.8
```

The fixed set in `evaluation/questions.jsonl` covers the sample corpus plus an
abstention case. The runner reports expected-source hit rate, mean reciprocal
rank, answer keyword match, citation validity, abstention accuracy, and
latency. It is a repeatable smoke evaluation, not a statistically significant
benchmark — see [docs/evaluation.md](docs/evaluation.md).

## Development

Backend (Python 3.11+):

```sh
cd backend
python -m venv .venv
# Activate .venv using the command for your shell, then:
python -m pip install -e ".[dev]"
pytest --cov=app --cov-report=term-missing
ruff check app tests ../scripts/evaluate.py
ruff format --check app tests ../scripts/evaluate.py
```

Run the API without Docker in demo mode:

```sh
cd backend
LLM_PROVIDER=demo VECTOR_STORE=memory uvicorn app.main:app --reload
```

Frontend (Node.js 20+):

```sh
cd frontend
npm ci
npm run typecheck
npm run build
npm run dev
```

Backend tests use fake providers, an in-memory store, and a mocked Qdrant HTTP
transport; they need no model downloads, credentials, or running database.
CI also validates both Compose files and builds both container images.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `ollama` | `demo`, `ollama`, or `openai-compatible` |
| `VECTOR_STORE` | `qdrant` | `qdrant` for persistence, `memory` for demo/tests |
| `LLM_BASE_URL` | `http://ollama:11434/v1` | OpenAI-compatible endpoint |
| `CHAT_MODEL` / `EMBEDDING_MODEL` | `qwen2.5:3b` / `nomic-embed-text` | Model identifiers |
| `TOP_K` | `5` | Passages supplied to the model |
| `RETRIEVAL_MIN_SCORE` | `0.12` | Abstention threshold for relevance |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Chunking characters |
| `MAX_UPLOAD_BYTES` | `20971520` | Upload limit |
| `EMBEDDING_BATCH_SIZE` | `32` | Texts per embedding request |
| `PROVIDER_TIMEOUT_SECONDS` | `60` | Model-provider timeout |
| `LOG_JSON` | `true` | Structured JSON logs |

## Security and deployment scope

This is a local-first application, not a hardened public multi-tenant
service. The API has no authentication, authorization, or tenant isolation;
published Compose ports bind to localhost by default. Do not expose it
directly to the public internet. Before production use, add identity, tenant
isolation, transport security, storage encryption, retention controls, abuse
protection, and deployment-specific monitoring. Hosted model providers
receive query text and retrieved passages, so choose one consistent with your
data policies. See [SECURITY.md](SECURITY.md).

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md)
for setup, checks, and evaluation expectations. Notable changes are recorded
in [CHANGELOG.md](CHANGELOG.md).
