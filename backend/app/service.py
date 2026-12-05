from uuid import uuid4

from starlette.concurrency import run_in_threadpool

from app.chunking import split_text
from app.config import Settings
from app.providers import LLMProvider
from app.vector_store import QdrantStore


class RagService:
    def __init__(self, settings: Settings, provider: LLMProvider, store: QdrantStore):
        self.settings = settings
        self.provider = provider
        self.store = store

    async def ingest(self, filename: str, content_type: str, text: str) -> dict:
        chunks = split_text(
            text,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise ValueError("No readable text found in the uploaded document.")
        embeddings = await self.provider.embed(chunks)
        if len(embeddings) != len(chunks):
            raise RuntimeError("The embedding provider returned an unexpected number of vectors.")
        document_id = str(uuid4())
        await run_in_threadpool(
            self.store.upsert_chunks,
            document_id,
            filename,
            content_type,
            chunks,
            embeddings,
        )
        return {
            "id": document_id,
            "filename": filename,
            "content_type": content_type,
            "chunks": len(chunks),
        }

    async def ask(self, question: str, top_k: int | None = None) -> dict:
        query_embeddings = await self.provider.embed([question])
        if len(query_embeddings) != 1 or not query_embeddings[0]:
            raise RuntimeError("The embedding provider did not return a query vector.")
        query_embedding = query_embeddings[0]
        results = await run_in_threadpool(
            self.store.search, query_embedding, top_k or self.settings.top_k
        )
        passages = [
            (str(payload.get("filename", "unknown")), str(payload.get("text", "")))
            for payload, _ in results
        ]
        if not passages:
            return {
                "answer": (
                    "No documents have been indexed yet. "
                    "Upload a document before asking a question."
                ),
                "sources": [],
            }

        answer = await self.provider.answer(question, passages)
        sources = [
            {
                "document_id": payload.get("document_id", ""),
                "filename": payload.get("filename", "unknown"),
                "chunk_index": payload.get("chunk_index", 0),
                "text": payload.get("text", ""),
                "score": score,
            }
            for payload, score in results
        ]
        return {"answer": answer, "sources": sources}
