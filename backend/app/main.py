from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from openai import APIError
from starlette.concurrency import run_in_threadpool

from app.config import Settings, get_settings
from app.observability import Metrics, RequestContextMiddleware, configure_logging
from app.parsing import parse_bytes, read_upload
from app.providers import Provider, create_provider
from app.schemas import (
    AskRequest,
    AskResponse,
    CorpusStats,
    DocumentChunksResponse,
    DocumentSummary,
    SearchRequest,
    SearchResponse,
)
from app.service import DuplicateDocumentError, RagService, corpus_stats
from app.vector_store import InMemoryVectorStore, QdrantStore, VectorStore

logger = logging.getLogger("fieldnotes.api")
UPSTREAM_ERRORS = (APIError, httpx.HTTPError, RuntimeError)


def _upstream_error() -> HTTPException:
    return HTTPException(
        status_code=502,
        detail="The configured model or vector store could not process the request.",
    )


def create_app(
    settings: Settings | None = None,
    provider: Provider | None = None,
    store: VectorStore | None = None,
) -> FastAPI:
    config = settings or get_settings()
    configure_logging(config.log_level, json_logs=config.log_json)
    llm_provider = provider or create_provider(config)
    vector_store = store or (
        InMemoryVectorStore()
        if config.vector_store == "memory"
        else QdrantStore(config.qdrant_url, config.qdrant_collection)
    )
    rag = RagService(config, llm_provider, vector_store)
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await llm_provider.close()
        vector_store.close()

    application = FastAPI(
        title=config.app_name,
        description=(
            "Document ingestion and cited question answering with hybrid retrieval, "
            "provenance, deduplication, and retrieval diagnostics."
        ),
        version=config.app_version,
        lifespan=lifespan,
    )
    application.state.rag = rag
    application.state.metrics = metrics
    application.state.settings = config
    application.add_middleware(RequestContextMiddleware, metrics=metrics)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID", "X-Response-Time-MS"],
    )

    @application.get("/api/health/live", tags=["Operations"])
    async def live():
        return {"status": "ok", "version": config.app_version}

    @application.get("/api/health/ready", tags=["Operations"])
    async def ready(request: Request):
        components: dict[str, str] = {}
        try:
            await run_in_threadpool(request.app.state.rag.store.check_connection)
            components["vector_store"] = "connected"
        except Exception as error:  # readiness must report, not crash
            logger.warning("vector store readiness failed: %s", error)
            components["vector_store"] = "unavailable"
        try:
            await request.app.state.rag.provider.healthcheck()
            components["model_provider"] = "connected"
        except Exception as error:
            logger.warning("model provider readiness failed: %s", error)
            components["model_provider"] = "unavailable"
        if "unavailable" in components.values():
            raise HTTPException(
                status_code=503,
                detail={"status": "not_ready", "components": components},
            )
        return {"status": "ready", "components": components}

    @application.get(
        "/api/metrics",
        tags=["Operations"],
        response_class=PlainTextResponse,
        include_in_schema=False,
    )
    async def metrics_endpoint(request: Request):
        return PlainTextResponse(
            request.app.state.metrics.render(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @application.get("/api/documents", response_model=list[DocumentSummary], tags=["Documents"])
    async def list_documents(request: Request):
        try:
            return await run_in_threadpool(request.app.state.rag.store.list_documents)
        except UPSTREAM_ERRORS as error:
            raise _upstream_error() from error

    @application.get("/api/stats", response_model=CorpusStats, tags=["Documents"])
    async def corpus_statistics(request: Request):
        """Corpus size and composition: documents, chunks, types, models."""
        try:
            documents = await run_in_threadpool(request.app.state.rag.store.list_documents)
        except UPSTREAM_ERRORS as error:
            raise _upstream_error() from error
        return corpus_stats(documents)

    async def _parse_upload(file: UploadFile):
        filename = Path((file.filename or "").replace("\\", "/")).name
        if not filename:
            raise HTTPException(status_code=400, detail="A filename is required.")
        content = await read_upload(file, config.max_upload_bytes)
        segments = await run_in_threadpool(
            lambda: parse_bytes(
                filename,
                content,
                max_extracted_chars=config.max_extracted_chars,
                max_pdf_pages=config.max_pdf_pages,
                max_docx_uncompressed_bytes=config.max_docx_uncompressed_bytes,
            )
        )
        return filename, file.content_type or "application/octet-stream", segments

    @application.post("/api/documents", response_model=DocumentSummary, tags=["Documents"])
    async def upload_document(request: Request, file: Annotated[UploadFile, File()]):
        filename, content_type, segments = await _parse_upload(file)
        try:
            document = await request.app.state.rag.ingest_segments(filename, content_type, segments)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except UPSTREAM_ERRORS as error:
            raise _upstream_error() from error
        if document.get("duplicate"):
            request.app.state.metrics.duplicate_documents += 1
        else:
            request.app.state.metrics.documents_ingested += 1
        return document

    @application.get(
        "/api/documents/{document_id}/chunks",
        response_model=DocumentChunksResponse,
        tags=["Documents"],
    )
    async def document_chunks(
        request: Request,
        document_id: str,
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        """Indexed chunks for one document, in order, with provenance.

        Use this to inspect how a document was parsed and chunked (section,
        PDF page, character offsets) without guessing from search results.
        """
        try:
            page = await run_in_threadpool(
                lambda: request.app.state.rag.store.get_document_chunks(
                    document_id, limit=limit, offset=offset
                )
            )
        except UPSTREAM_ERRORS as error:
            raise _upstream_error() from error
        if page is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        return page

    @application.get(
        "/api/documents/{document_id}", response_model=DocumentSummary, tags=["Documents"]
    )
    async def get_document(request: Request, document_id: str):
        """One document's summary by ID; 404 for unknown IDs."""
        try:
            document = await run_in_threadpool(
                request.app.state.rag.store.get_document, document_id
            )
        except UPSTREAM_ERRORS as error:
            raise _upstream_error() from error
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        return document

    @application.put(
        "/api/documents/{document_id}", response_model=DocumentSummary, tags=["Documents"]
    )
    async def replace_document(
        request: Request, document_id: str, file: Annotated[UploadFile, File()]
    ):
        """Replace a document's content and re-index it under the same ID.

        Use this when a source file changes: citations and filters keyed
        by document ID keep working, ``ingested_at`` is preserved and
        ``updated_at`` moves. Identical content is a no-op
        (``duplicate: true``); content already indexed as a different
        document returns 409; unknown IDs return 404.
        """
        filename, content_type, segments = await _parse_upload(file)
        try:
            document = await request.app.state.rag.replace_document(
                document_id, filename, content_type, segments
            )
        except DuplicateDocumentError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except UPSTREAM_ERRORS as error:
            raise _upstream_error() from error
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        if document.get("duplicate"):
            request.app.state.metrics.duplicate_documents += 1
        else:
            request.app.state.metrics.documents_replaced += 1
        return document

    @application.delete("/api/documents/{document_id}", status_code=204, tags=["Documents"])
    async def delete_document(request: Request, document_id: str):
        try:
            deleted = await run_in_threadpool(
                request.app.state.rag.store.delete_document, document_id
            )
        except UPSTREAM_ERRORS as error:
            raise _upstream_error() from error
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")

    @application.post("/api/search", response_model=SearchResponse, tags=["Question answering"])
    async def search_passages(request: Request, search: SearchRequest):
        """Ranked passages and retrieval diagnostics without a chat-model call."""
        try:
            return await request.app.state.rag.search(
                search.query,
                search.top_k,
                document_ids=search.document_ids,
                filenames=search.filenames,
                min_score=search.min_score,
            )
        except UPSTREAM_ERRORS as error:
            raise _upstream_error() from error

    @application.post("/api/ask", response_model=AskResponse, tags=["Question answering"])
    async def ask_question(request: Request, question: AskRequest):
        try:
            return await request.app.state.rag.ask(
                question.question,
                question.top_k,
                document_ids=question.document_ids,
                filenames=question.filenames,
                min_score=question.min_score,
            )
        except UPSTREAM_ERRORS as error:
            raise _upstream_error() from error

    return application


app = create_app()
