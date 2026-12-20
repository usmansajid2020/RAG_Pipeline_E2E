# Changelog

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
