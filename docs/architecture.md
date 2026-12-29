# Architecture

## Context and components

```mermaid
flowchart LR
    User[User / browser] --> UI[React UI served by nginx]
    UI -->|/api, /docs| API[FastAPI]
    API --> Parse[Document parsers]
    Parse --> Chunk[Structure-aware chunking]
    Chunk --> Embed[Embedding provider]
    Embed --> Store[(Qdrant or in-memory store)]
    API -->|query embedding + filters| Store
    Store -->|dense candidates| Rank[BM25 + reciprocal-rank fusion]
    Rank --> Gate{Relevance gate}
    Gate -->|below threshold| Abstain[Abstention response]
    Gate -->|passages| Model[Chat provider]
    Model --> Validate[Citation validation]
    Validate --> UI
    API --> Metrics[Logs, request IDs, metrics]
```

Three provider/store combinations share one service layer:

| Profile | Embeddings/chat | Store | Persistence |
| --- | --- | --- | --- |
| Demo | Hashing embeddings, extractive answers | In-memory | None; resets on restart |
| Local | Ollama | Qdrant | Named Docker volumes |
| Hosted | OpenAI-compatible endpoint | Qdrant | Named Docker volumes |

The demo profile exists so the full ingestion → retrieval → citation path can
be exercised in CI, evaluation, and first runs without model downloads. Its
answers are copied sentences, not generated text, and its embeddings are
lexical hashes; neither should be used to judge model quality.

## Ingestion flow

1. The API bounds upload size while reading, checks the extension and file
   signature, and parses in a worker thread so CPU-bound extraction does not
   block the event loop.
2. Parsers return provenance-preserving segments: PDF page numbers, DOCX and
   Markdown section headings, and DOCX tables. Extracted-text, page-count,
   and DOCX expanded-size limits bound parser work.
3. A SHA-256 hash of normalised content detects duplicate documents before
   embedding, so re-uploads cost no model calls and create no duplicate
   chunks.
4. Structure-aware chunking prefers paragraph and sentence boundaries, keeps
   bounded overlap, and records character offsets.
5. Embeddings are requested in bounded batches, re-ordered by provider index,
   and validated for count, dimension, finiteness, and non-zero vectors.
6. Qdrant points store text plus document metadata; payload indexes support
   document, filename, and content-hash filters. Collection dimension
   mismatches fail explicitly.

## Question-answering flow

1. The question is embedded and dense candidates are fetched (default: four
   times the requested `top_k`), optionally filtered by document ID or
   filename.
2. Candidates are re-ranked by fusing dense rank with BM25 lexical rank
   (reciprocal-rank fusion). Near-duplicate chunks from the same document are
   removed, and a per-document cap keeps context diverse before backfilling.
3. A relevance score (clipped cosine weighted with lexical match) gates
   generation. Below `RETRIEVAL_MIN_SCORE`, the API abstains and returns no
   sources rather than prompting the model with weak evidence.
4. The chat prompt numbers passages, requires citations, treats document text
   as untrusted reference material, and instructs abstention when context is
   insufficient.
5. Returned citations are validated against the sources actually supplied;
   invented citation numbers are stripped and the response reports
   `grounded`, valid citations, latency, and retrieval diagnostics.

Retrieval and relevance scores are ranking signals, not calibrated
confidence probabilities.

## Interfaces

| Interface | Purpose |
| --- | --- |
| `POST /api/documents` | Ingest one supported file; reports duplicates |
| `GET /api/documents` | List documents with chunk counts and metadata |
| `GET /api/documents/{id}` | One document's summary |
| `PUT /api/documents/{id}` | Replace content, re-index under the same ID |
| `DELETE /api/documents/{id}` | Remove a document and its chunks |
| `POST /api/ask` | Ask a question, optionally filtered and thresholded |
| `GET /api/health/live` | Process liveness |
| `GET /api/health/ready` | Vector-store and provider component readiness |
| `GET /api/metrics` | Prometheus-style process metrics |
| `/docs` | Interactive OpenAPI documentation |

## Decisions and trade-offs

- **Local-first with a demo profile:** reproducible without paid services;
  the cost is model download/disk for the full stack, or extractive quality
  in demo mode.
- **Qdrant behind a store protocol:** a realistic persistent vector boundary,
  with an in-memory implementation for tests and demo use.
- **Hybrid ranking in the service layer:** BM25 over dense candidates improves
  exact-term behaviour without requiring sparse-vector infrastructure. The
  limitation is that a passage absent from dense candidates cannot be rescued
  by lexical matching; a larger candidate multiplier or native sparse/hybrid
  search is the next step at scale.
- **Synchronous indexing:** simple and predictable for a workspace; large
  corpora should move ingestion to a durable queue with per-document status.
- **Citation validation, not faithfulness proof:** checking that cited
  sources exist does not prove every claim is supported. Evaluation and human
  review remain necessary.
- **No auth by design scope:** suitable for localhost/self-hosted evaluation,
  not public multi-tenant deployment.

## Operational and security boundaries

Compose binds published ports to localhost, containers run with healthchecks,
the API image runs as a non-root user, and the frontend is a production nginx
build with basic security headers. Request IDs and structured logs support
debugging; metrics are per-process and reset on restart. Model endpoints
receive query text and retrieved passages. Production deployment requires
identity, tenant isolation, TLS, encryption, retention, abuse protection,
backups, and monitoring designed for the target environment.
