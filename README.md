# Fieldnotes — End-to-End RAG Pipeline

A self-hostable retrieval-augmented generation (RAG) workspace: ingest documents, retrieve relevant passages, and ask questions with source citations. The project is designed to demonstrate solution architecture across ingestion, model integration, vector search, evaluation, API design, operations, and deployment.

## Run locally with Docker Compose

**Prerequisites:** Docker Desktop (or Docker Engine with Compose) and enough disk space for container images and optional local model weights. No paid API key is needed for the default Ollama setup.

1. Copy `.env.example` to `.env` (the defaults use local Ollama). In PowerShell, run `Copy-Item .env.example .env`; in macOS/Linux shells, run `cp .env.example .env`.
2. From the project root, run:

   ```sh
   docker compose up --build -d
   ```

3. Pull the default local models (the chat model is a few GB):

   ```sh
   docker compose exec ollama ollama pull qwen2.5:3b
   docker compose exec ollama ollama pull nomic-embed-text
   ```

4. Open [http://localhost:5173](http://localhost:5173), upload a PDF, DOCX, Markdown, or text file, then ask a question.

The API is at [http://localhost:8000](http://localhost:8000), interactive API docs at [http://localhost:8000/docs](http://localhost:8000/docs), and readiness check at [http://localhost:8000/api/health/ready](http://localhost:8000/api/health/ready). First answers can take longer while local models warm up. Ollama and Qdrant data are persisted in named Docker volumes.

To stop the services without deleting documents or downloaded model weights, run `docker compose down`. Removing persisted data requires the explicitly destructive `docker compose down -v`.

## Use an OpenAI-compatible provider

Edit `.env` before starting/restarting the API:

```dotenv
LLM_PROVIDER=openai-compatible
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=replace-with-your-key
CHAT_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
QDRANT_COLLECTION=knowledge-openai
```

Use the base URL, key, and model identifiers required by your provider. Keep `.env` private and never commit real credentials. A collection created with one embedding model may not work with another model's vector dimensions; use a new `QDRANT_COLLECTION` when changing embedding models.

## What it demonstrates

- **Ingestion:** file validation, PDF/DOCX/text extraction, whitespace normalization, overlapping chunks, document metadata, and configurable upload limits.
- **Retrieval and generation:** provider-neutral OpenAI-compatible chat/embedding interface, Qdrant cosine vector search, retrieved source passages, and a grounded prompt that asks the model to cite sources or abstain.
- **Product/API:** document upload/list/delete, question answering, OpenAPI docs, and liveness/readiness endpoints.
- **Delivery:** Compose services, persistent vector/model storage, environment-based settings, focused tests, CI checks, and an evaluation CLI.
- **Operations/security boundaries:** liveness/readiness endpoints, bounded uploads, localhost-only port publishing by default, secrets via local environment, and explicit self-hosted-demo limitations.

See [docs/architecture.md](docs/architecture.md) for the architecture and [docs/evaluation.md](docs/evaluation.md) for evaluation methodology and interpretation.

## Evaluation

With the stack running and evaluation documents indexed in the UI, run:

```sh
python scripts/evaluate.py --base-url http://localhost:8000
```

The script sends the fixed questions in `evaluation/questions.jsonl` and reports expected-source retrieval hit rate and answer keyword match rate. Upload the matching sample files from `samples/` first. The small evaluation set is a repeatable smoke check, not a statistically significant quality benchmark.

## Development and tests

Backend (Python 3.11+):

```sh
cd backend
python -m venv .venv
# Activate .venv using the command for your shell, then:
python -m pip install -e ".[dev]"
pytest
ruff check app tests ../scripts/evaluate.py
```

Frontend (Node.js 20+):

```sh
cd frontend
npm ci
npm run typecheck
npm run build
```

The backend tests use fake model calls, an in-memory test store, and a mocked Qdrant HTTP transport; they do not need model downloads, API credentials, or a running vector database.

## Security and deployment scope

This is a local-first portfolio/demo application, not a hardened public multi-tenant service. The API has no user authentication or authorization; documents and questions should be treated as sensitive and the service should not be exposed directly to the public internet. Add identity, tenant isolation, transport security, storage encryption, retention controls, abuse protection, and deployment-specific monitoring before production use. Provider requests may send document passages to the configured model endpoint; choose a provider consistent with your data policies.
