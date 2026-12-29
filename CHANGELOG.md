# Changelog

## 1.5.0

- Complete document CRUD: `GET /api/documents/{id}` returns one
  document's summary, and `PUT /api/documents/{id}` replaces a
  document's content and re-indexes it under the same ID, so
  `document_ids` filters keep working when a source file changes.
  `ingested_at` is preserved, a new `updated_at` field records the last
  replace, identical content is a no-op (`duplicate: true`), content
  already indexed as a different document returns 409, and unknown IDs
  return 404. Embedding runs before the store is touched, and the
  Qdrant store writes new points before deleting the old ones, so a
  failed replace leaves the previous version indexed. Adds a
  `fieldnotes_documents_replaced_total` metric.

## 1.4.0

- `GET /api/stats`: corpus statistics — document and chunk totals,
  average/min/max chunks per document, document and chunk counts by
  content type, embedding models in use, and oldest/newest ingestion
  timestamps. Computed from document summaries, so both the in-memory
  and Qdrant stores report identical figures; an empty corpus returns
  zeroes and nulls rather than an error.

## 1.3.0

- `GET /api/documents/{id}/chunks`: a document's indexed chunks in order
  with section, PDF page, and character-offset provenance, paginated with
  `limit` (1-200, default 50) and `offset`; `total` reports the full chunk
  count and unknown document IDs return 404. Lets you debug parsing and
  chunking directly instead of inferring it from search results.

## 1.2.0

- Retrieval-only `POST /api/search` endpoint: ranked passages with dense,
  lexical, and relevance scores plus retrieval diagnostics, without a
  chat-model call. Passages below the relevance threshold are returned with
  `meets_threshold: false` so near misses stay visible while tuning
  retrieval; `/api/ask` abstention behaviour is unchanged.

## 1.1.0

- Zero-download demo profile with deterministic embeddings, extractive
  answers, and an in-memory vector store.
- Hybrid dense + BM25 retrieval with reciprocal-rank fusion, near-duplicate
  removal, per-document diversity, metadata filters, and a relevance gate
  that abstains on weak evidence.
- Citation validation, grounded/latency/retrieval diagnostics in responses,
  and provenance (section, PDF page, offsets) on chunks and sources.
- Content-hash duplicate detection, structure-aware chunking, parser limits
  and file-signature checks, batched embedding requests with validation.
- Readiness component status, request IDs, structured JSON logs, and
  Prometheus-style metrics.
- Production frontend image (nginx), non-root API image, healthchecks, and
  CI coverage, Compose validation, and image builds.
- Expanded sample corpus and evaluation with MRR, citation validity,
  abstention accuracy, latency, JSON output, and sample ingestion.

## 1.0.0

- Initial end-to-end RAG workspace: ingestion, Qdrant vector search,
  OpenAI-compatible providers, cited answers, React UI, Compose stack,
  tests, CI, and smoke evaluation.
