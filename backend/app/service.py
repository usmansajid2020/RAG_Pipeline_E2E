from __future__ import annotations

import hashlib
import time
from datetime import UTC, datetime
from uuid import uuid4

from starlette.concurrency import run_in_threadpool

from app.chunking import ParsedSegment, split_segments, split_text
from app.config import Settings
from app.providers import Provider
from app.retrieval import rank_passages, validate_citations
from app.vector_store import VectorStore

ABSTENTION = "The uploaded documents do not provide enough information to answer that."


class DuplicateDocumentError(ValueError):
    """Replacement content already exists as a different document."""


def content_hash(segments: list[ParsedSegment]) -> str:
    digest = hashlib.sha256()
    for segment in segments:
        normalized = " ".join(segment.text.split()).casefold()
        digest.update(normalized.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def corpus_stats(documents: list[dict]) -> dict:
    """Aggregate document summaries into corpus-level statistics.

    Works from ``list_documents`` output alone, so both vector stores
    report identical stats without extra store queries.
    """
    chunk_counts = [int(doc.get("chunks") or 0) for doc in documents]
    total_chunks = sum(chunk_counts)
    by_type_docs: dict[str, int] = {}
    by_type_chunks: dict[str, int] = {}
    for doc, chunks in zip(documents, chunk_counts, strict=True):
        content_type = doc.get("content_type") or "application/octet-stream"
        by_type_docs[content_type] = by_type_docs.get(content_type, 0) + 1
        by_type_chunks[content_type] = by_type_chunks.get(content_type, 0) + chunks
    ingested = sorted(doc["ingested_at"] for doc in documents if doc.get("ingested_at"))
    return {
        "documents": len(documents),
        "total_chunks": total_chunks,
        "average_chunks_per_document": round(total_chunks / len(documents), 2)
        if documents
        else 0.0,
        "min_chunks_per_document": min(chunk_counts) if chunk_counts else None,
        "max_chunks_per_document": max(chunk_counts) if chunk_counts else None,
        "documents_by_content_type": dict(sorted(by_type_docs.items())),
        "chunks_by_content_type": dict(sorted(by_type_chunks.items())),
        "embedding_models": sorted(
            {doc["embedding_model"] for doc in documents if doc.get("embedding_model")}
        ),
        "oldest_ingested_at": ingested[0] if ingested else None,
        "newest_ingested_at": ingested[-1] if ingested else None,
    }


class RagService:
    def __init__(self, settings: Settings, provider: Provider, store: VectorStore):
        self.settings = settings
        self.provider = provider
        self.store = store

    async def ingest_segments(
        self, filename: str, content_type: str, segments: list[ParsedSegment]
    ) -> dict:
        digest = content_hash(segments)
        existing = await run_in_threadpool(self.store.find_document_by_hash, digest)
        if existing:
            return {**existing, "duplicate": True}

        chunks, embeddings = await self._chunk_and_embed(segments)
        document_id = str(uuid4())
        ingested_at = datetime.now(UTC).isoformat()
        await run_in_threadpool(
            lambda: self.store.upsert_chunks(
                document_id,
                filename,
                content_type,
                chunks,
                embeddings,
                content_hash=digest,
                ingested_at=ingested_at,
                updated_at=ingested_at,
                embedding_model=self.provider.embedding_model,
            )
        )
        return {
            "id": document_id,
            "filename": filename,
            "content_type": content_type,
            "chunks": len(chunks),
            "content_hash": digest,
            "ingested_at": ingested_at,
            "updated_at": ingested_at,
            "embedding_model": self.provider.embedding_model,
            "duplicate": False,
        }

    async def _chunk_and_embed(self, segments: list[ParsedSegment]):
        chunks = split_segments(
            segments,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise ValueError("No readable text found in the uploaded document.")
        if len(chunks) > self.settings.max_document_chunks:
            raise ValueError(
                "The document produces more chunks than the configured limit "
                f"({self.settings.max_document_chunks})."
            )
        embeddings = await self.provider.embed([chunk.text for chunk in chunks])
        return chunks, embeddings

    async def replace_document(
        self,
        document_id: str,
        filename: str,
        content_type: str,
        segments: list[ParsedSegment],
    ) -> dict | None:
        """Re-index a document under its existing ID, or None if unknown.

        The original ``ingested_at`` is preserved and ``updated_at`` moves
        to now. Replacing with identical content is a no-op reported as
        ``duplicate``; content that already exists as a different document
        raises :class:`DuplicateDocumentError` so one text never lives
        under two IDs. Embedding happens before the store is touched, so
        a provider failure leaves the previous version indexed.
        """
        existing = await run_in_threadpool(self.store.get_document, document_id)
        if existing is None:
            return None
        digest = content_hash(segments)
        if digest == existing.get("content_hash"):
            return {**existing, "duplicate": True}
        clash = await run_in_threadpool(self.store.find_document_by_hash, digest)
        if clash is not None and clash["id"] != document_id:
            raise DuplicateDocumentError(
                "That content is already indexed as a different document "
                f"({clash['filename']}); delete it first or keep this document unchanged."
            )
        chunks, embeddings = await self._chunk_and_embed(segments)
        updated_at = datetime.now(UTC).isoformat()
        replaced = await run_in_threadpool(
            lambda: self.store.replace_document(
                document_id,
                filename,
                content_type,
                chunks,
                embeddings,
                content_hash=digest,
                ingested_at=existing.get("ingested_at"),
                updated_at=updated_at,
                embedding_model=self.provider.embedding_model,
            )
        )
        if not replaced:
            return None
        return {
            "id": document_id,
            "filename": filename,
            "content_type": content_type,
            "chunks": len(chunks),
            "content_hash": digest,
            "ingested_at": existing.get("ingested_at"),
            "updated_at": updated_at,
            "embedding_model": self.provider.embedding_model,
            "duplicate": False,
        }

    async def ingest(self, filename: str, content_type: str, text: str) -> dict:
        """Backward-compatible plain-text ingestion."""
        return await self.ingest_segments(filename, content_type, [ParsedSegment(text)])

    async def _retrieve(
        self,
        query: str,
        top_k: int | None,
        *,
        document_ids: list[str] | None = None,
        filenames: list[str] | None = None,
    ):
        """Embed the query, fetch candidates, and return (candidates, ranked)."""
        requested = top_k or self.settings.top_k
        candidate_limit = min(
            100, max(requested, requested * self.settings.retrieval_candidate_multiplier)
        )
        query_embeddings = await self.provider.embed([query])
        if len(query_embeddings) != 1 or not query_embeddings[0]:
            raise RuntimeError("The embedding provider did not return a query vector.")
        candidates = await run_in_threadpool(
            lambda: self.store.search(
                query_embeddings[0],
                candidate_limit,
                document_ids=document_ids,
                filenames=filenames,
            )
        )
        ranked = rank_passages(
            query,
            candidates,
            top_k=requested,
            max_per_document=self.settings.max_sources_per_document,
        )
        return candidates, ranked

    @staticmethod
    def _source_dicts(ranked) -> list[dict]:
        return [
            {
                "document_id": item.payload.get("document_id", ""),
                "filename": item.payload.get("filename", "unknown"),
                "chunk_index": item.payload.get("chunk_index", 0),
                "text": item.payload.get("text", ""),
                "score": round(item.relevance_score, 4),
                "dense_score": round(item.dense_score, 4),
                "lexical_score": round(item.lexical_score, 4),
                "section": item.payload.get("section"),
                "page_number": item.payload.get("page_number"),
            }
            for item in ranked
        ]

    async def search(
        self,
        query: str,
        top_k: int | None = None,
        *,
        document_ids: list[str] | None = None,
        filenames: list[str] | None = None,
        min_score: float | None = None,
    ) -> dict:
        """Retrieval only: ranked passages and diagnostics, no chat-model call.

        Unlike ``ask``, passages below the relevance threshold are still
        returned (with ``meets_threshold`` set to False) so callers can
        inspect near misses while tuning retrieval.
        """
        started = time.perf_counter()
        candidates, ranked = await self._retrieve(
            query, top_k, document_ids=document_ids, filenames=filenames
        )
        threshold = self.settings.retrieval_min_score if min_score is None else min_score
        top_score = ranked[0].relevance_score if ranked else None
        meets_threshold = top_score is not None and top_score >= threshold
        sources = self._source_dicts(ranked)
        return {
            "query": query,
            "sources": sources,
            "meets_threshold": meets_threshold,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "retrieval": {
                "candidates": len(candidates),
                "returned": len(sources),
                "abstained": not meets_threshold,
                "top_score": round(top_score, 4) if top_score is not None else None,
            },
        }

    async def ask(
        self,
        question: str,
        top_k: int | None = None,
        *,
        document_ids: list[str] | None = None,
        filenames: list[str] | None = None,
        min_score: float | None = None,
    ) -> dict:
        started = time.perf_counter()
        candidates, ranked = await self._retrieve(
            question, top_k, document_ids=document_ids, filenames=filenames
        )
        threshold = self.settings.retrieval_min_score if min_score is None else min_score
        top_score = ranked[0].relevance_score if ranked else None

        def response(answer, sources, grounded, citations, abstained):
            return {
                "answer": answer,
                "sources": sources,
                "grounded": grounded,
                "citations": citations,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "retrieval": {
                    "candidates": len(candidates),
                    "returned": len(sources),
                    "abstained": abstained,
                    "top_score": round(top_score, 4) if top_score is not None else None,
                },
            }

        if not ranked:
            return response(
                "No documents have been indexed yet. Upload a document before asking a question.",
                [],
                True,
                [],
                True,
            )
        if top_score is not None and top_score < threshold:
            return response(ABSTENTION, [], True, [], True)

        passages = [
            (str(item.payload.get("filename", "unknown")), str(item.payload.get("text", "")))
            for item in ranked
        ]
        raw_answer = await self.provider.answer(question, passages)
        answer, citations, grounded = validate_citations(raw_answer, len(ranked))
        sources = self._source_dicts(ranked)
        abstained = not citations and grounded
        return response(answer, sources, grounded, citations, abstained)


# Kept for callers that imported the helper from the service in earlier versions.
__all__ = ["DuplicateDocumentError", "RagService", "content_hash", "split_text"]
