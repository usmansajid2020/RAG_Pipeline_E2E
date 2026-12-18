# Operations

## Profiles

| Command | Use |
| --- | --- |
| `docker compose -f docker-compose.demo.yml up --build` | Zero-download demo; in-memory data |
| `docker compose up --build -d` | Persistent Qdrant + Ollama stack |
| `make evaluate` | Ingest samples and run the evaluation |
| `make down` | Stop both stacks without deleting volumes |

## Health and metrics

- `GET /api/health/live` — process is running.
- `GET /api/health/ready` — vector store and model provider are reachable;
  the body names each component. A `503` here usually means Qdrant is down,
  Ollama has not started, or the provider URL/key is wrong.
- `GET /api/metrics` — Prometheus-style counters for requests, ask latency,
  ingested documents, and duplicates. Metrics are per-process and reset on
  restart.
- Every response carries `X-Request-ID` and `X-Response-Time-MS`; structured
  JSON logs include the same request ID. Set `LOG_JSON=false` for plain logs.

## Common problems

**Readiness fails with the full stack.** Confirm the models were pulled
(`docker compose exec ollama ollama list`) and that `.env` model names match.
First answers can be slow while local models load.

**Embedding dimension error.** The collection was created by a different
embedding model. Set a new `QDRANT_COLLECTION` (recommended) or delete the
old collection/volume if its data is disposable.

**Answers abstain too often.** Check that documents are indexed, then lower
`RETRIEVAL_MIN_SCORE` or pass `min_score` per request. Run the evaluation
before and after changing thresholds or chunking.

**Duplicate upload reported.** The same normalised content already exists,
possibly under another filename. Delete the existing document first if a
fresh copy is genuinely needed.

**Upload rejected.** Supported types are PDF, DOCX, Markdown, and text.
Scanned PDFs need OCR first; encrypted PDFs are not supported. Size, page,
extracted-text, and chunk limits are configurable — see the README table.

## Data and backups

Qdrant and Ollama data live in the `qdrant_data` and `ollama_data` volumes.
Back them up before destructive maintenance. `docker compose down -v` deletes
them. The demo profile stores nothing persistently.

## Production checklist

Authentication and tenant isolation, TLS, rate limiting/abuse protection,
storage encryption, retention and deletion policy, provider data-processing
review, centralised logs/metrics/alerts, backups with restore tests, and a
durable ingestion queue for large corpora.
