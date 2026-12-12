import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from openai import APIError
from starlette.concurrency import run_in_threadpool

from app.config import Settings, get_settings
from app.parsing import extract_text
from app.providers import LLMProvider
from app.schemas import AskRequest, AskResponse, DocumentSummary
from app.service import RagService
from app.vector_store import QdrantStore


def create_app(
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
    store: QdrantStore | None = None,
) -> FastAPI:
    config = settings or get_settings()
    logging.basicConfig(
        level=config.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    llm_provider = provider or LLMProvider(config)
    vector_store = store or QdrantStore(config.qdrant_url, config.qdrant_collection)
    rag = RagService(config, llm_provider, vector_store)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await llm_provider.client.close()
        vector_store.client.close()

    application = FastAPI(
        title=config.app_name,
        description="A document ingestion and cited question-answering API.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.rag = rag
    application.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    @application.get("/api/health/live", tags=["Operations"])
    async def live():
        return {"status": "ok"}

    @application.get("/api/health/ready", tags=["Operations"])
    async def ready(request: Request):
        try:
            await run_in_threadpool(request.app.state.rag.store.check_connection)
        except httpx.HTTPError as error:
            raise HTTPException(status_code=503, detail="Vector store is unavailable.") from error
        return {"status": "ready", "vector_store": "connected"}

    @application.get("/api/documents", response_model=list[DocumentSummary], tags=["Documents"])
    async def list_documents(request: Request):
        return await run_in_threadpool(request.app.state.rag.store.list_documents)

    @application.post("/api/documents", response_model=DocumentSummary, tags=["Documents"])
    async def upload_document(request: Request, file: UploadFile = File(...)):
        if file.size is not None and file.size > config.max_upload_bytes:
            raise HTTPException(
                status_code=413, detail="Uploaded file exceeds the configured size limit."
            )
        filename = Path((file.filename or "").replace("\\", "/")).name
        if not filename:
            raise HTTPException(status_code=400, detail="A filename is required.")
        text = await extract_text(file, max_bytes=config.max_upload_bytes)
        content_type = file.content_type or "application/octet-stream"
        try:
            document = await request.app.state.rag.ingest(filename, content_type, text)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except (APIError, httpx.HTTPError, RuntimeError) as error:
            raise HTTPException(
                status_code=502,
                detail="The configured model or vector store could not process the document.",
            ) from error
        return document

    @application.delete("/api/documents/{document_id}", status_code=204, tags=["Documents"])
    async def delete_document(request: Request, document_id: str):
        deleted = await run_in_threadpool(request.app.state.rag.store.delete_document, document_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found.")

    @application.post("/api/ask", response_model=AskResponse, tags=["Question answering"])
    async def ask_question(request: Request, question: AskRequest):
        try:
            return await request.app.state.rag.ask(question.question, question.top_k)
        except (APIError, httpx.HTTPError, RuntimeError) as error:
            raise HTTPException(
                status_code=502,
                detail="The configured model or vector store could not answer the question.",
            ) from error

    return application


app = create_app()
