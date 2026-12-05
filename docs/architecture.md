# Architecture

## Context and components

```mermaid
flowchart LR
    User[User / browser] -->|HTTP| UI[React + Vite]
    UI -->|/api proxy| API[FastAPI]
    API --> Parse[Document parsers]
    API --> Chunk[Chunking]
    API --> Embed[OpenAI-compatible embeddings]
    API -->|vectors + metadata| Qdrant[(Qdrant)]
    API -->|query embedding| Qdrant
    Qdrant -->|ranked passages| API
    API -->|prompt with passages| Model[Ollama or hosted model]
    Model -->|grounded answer| API
    API --> UI
```

The Compose stack contains the API, frontend, Qdrant, and Ollama. Ollama is the default local model endpoint; setting `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_API_KEY`, and model names switches the application to a compatible hosted endpoint. Both chat and embedding requests use the same configured endpoint/provider.

## Ingestion flow

1. The API validates the supported file extension and upload size.
2. PDF, DOCX, Markdown, or text content is extracted and normalized.
3. Text is divided into bounded, overlapping chunks. Each Qdrant point stores a document ID, filename, content type, chunk index, and source text with its embedding.
4. The vector collection is created on first ingestion using the embedding dimension returned by the provider. A later dimension mismatch is reported with guidance instead of silently indexing incompatible vectors.

## Question-answering flow

1. The query is embedded and compared with indexed chunks using cosine similarity.
2. The top-k passages are supplied as explicitly numbered context to the configured chat model. The prompt requires source-number citations and an abstention when the context is insufficient.
3. The response includes the answer and source records (document, chunk, text, and retrieval score), allowing the UI and API consumer to inspect grounding evidence.

## Interfaces

| Interface | Purpose |
| --- | --- |
| `POST /api/documents` | Ingest one supported file |
| `GET /api/documents` | List indexed documents and chunk counts |
| `DELETE /api/documents/{id}` | Remove a document and its chunks |
| `POST /api/ask` | Ask a question; returns answer and retrieved sources |
| `GET /api/health/live` | Process liveness |
| `GET /api/health/ready` | Check Qdrant connectivity |
| `/docs` | Interactive OpenAPI documentation |

## Decisions and trade-offs

- **Local-first:** Compose and Ollama avoid paid-provider requirements and make the demo reproducible, at the cost of model download, disk, memory, and CPU/GPU requirements.
- **Qdrant:** A dedicated vector database demonstrates a realistic storage boundary and persistent local indexing.
- **Provider compatibility:** One OpenAI-compatible interface supports Ollama and compatible hosted APIs. Provider/model identifiers and embedding dimensions still vary.
- **Synchronous document indexing:** Upload waits for embedding and vector upsert, which keeps the initial implementation easy to run and reason about. Large-volume ingestion should move to a durable background queue.
- **Grounding visibility:** Retrieval scores and source passages are returned for inspection; retrieval scores are not calibrated confidence estimates.

## Operational and security boundaries

Compose binds published ports to localhost, persists Qdrant and Ollama data, and exposes liveness/readiness endpoints. The API has no authentication, authorization, tenant isolation, or encryption layer. It is suitable for local demonstration, not direct public exposure. Model endpoints receive query text and retrieved document passages. Production deployment requires security, privacy, retention, scaling, and observability requirements to be designed for the target environment.
