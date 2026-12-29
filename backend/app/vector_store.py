from __future__ import annotations

import math
from typing import Any, Protocol
from uuid import uuid4

import httpx

from app.chunking import TextChunk

Payload = dict[str, Any]
SearchResult = tuple[Payload, float]


def _summary_from_payload(payload: Payload, chunks: int) -> dict:
    return {
        "id": payload.get("document_id", ""),
        "filename": payload.get("filename", "unknown"),
        "content_type": payload.get("content_type", "application/octet-stream"),
        "chunks": chunks,
        "content_hash": payload.get("content_hash"),
        "ingested_at": payload.get("ingested_at"),
        "updated_at": payload.get("updated_at"),
        "embedding_model": payload.get("embedding_model"),
        "duplicate": False,
    }


def _chunk_page(payloads: list[Payload], limit: int, offset: int) -> dict | None:
    """One ordered page of a document's chunks, or None if it has none."""
    if not payloads:
        return None
    ordered = sorted(payloads, key=lambda payload: payload.get("chunk_index", 0))
    return {
        "document_id": ordered[0].get("document_id", ""),
        "filename": ordered[0].get("filename", "unknown"),
        "total": len(ordered),
        "limit": limit,
        "offset": offset,
        "chunks": [
            {
                "chunk_index": payload.get("chunk_index", 0),
                "text": payload.get("text", ""),
                "section": payload.get("section"),
                "page_number": payload.get("page_number"),
                "char_start": payload.get("char_start"),
                "char_end": payload.get("char_end"),
            }
            for payload in ordered[offset : offset + limit]
        ],
    }


class VectorStore(Protocol):
    def check_connection(self) -> None: ...

    def upsert_chunks(
        self,
        document_id: str,
        filename: str,
        content_type: str,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        *,
        content_hash: str | None = None,
        ingested_at: str | None = None,
        embedding_model: str | None = None,
    ) -> None: ...

    def search(
        self,
        embedding: list[float],
        limit: int,
        *,
        document_ids: list[str] | None = None,
        filenames: list[str] | None = None,
    ) -> list[SearchResult]: ...

    def list_documents(self) -> list[dict]: ...

    def find_document_by_hash(self, content_hash: str) -> dict | None: ...

    def get_document_chunks(
        self, document_id: str, *, limit: int = 50, offset: int = 0
    ) -> dict | None: ...

    def get_document(self, document_id: str) -> dict | None: ...

    def replace_document(
        self,
        document_id: str,
        filename: str,
        content_type: str,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
        *,
        content_hash: str | None = None,
        ingested_at: str | None = None,
        updated_at: str | None = None,
        embedding_model: str | None = None,
    ) -> bool: ...

    def delete_document(self, document_id: str) -> bool: ...

    def close(self) -> None: ...


def _payload_for(
    document_id: str,
    filename: str,
    content_type: str,
    index: int,
    chunk: TextChunk,
    content_hash: str | None,
    ingested_at: str | None,
    embedding_model: str | None,
    updated_at: str | None = None,
) -> Payload:
    return {
        "document_id": document_id,
        "filename": filename,
        "content_type": content_type,
        "chunk_index": index,
        "text": chunk.text,
        "section": chunk.section,
        "page_number": chunk.page_number,
        "char_start": chunk.char_start,
        "char_end": chunk.char_end,
        "content_hash": content_hash,
        "ingested_at": ingested_at,
        "updated_at": updated_at,
        "embedding_model": embedding_model,
    }


def _matches(payload: Payload, document_ids: list[str] | None, filenames: list[str] | None) -> bool:
    return not (
        (document_ids and payload.get("document_id") not in document_ids)
        or (filenames and payload.get("filename") not in filenames)
    )


class InMemoryVectorStore:
    """Process-local store for the demo profile and tests.

    Data is lost when the API process restarts; use Qdrant for persistence.
    """

    def __init__(self) -> None:
        self.points: list[tuple[Payload, list[float]]] = []
        self.client = self

    def check_connection(self) -> None:
        return None

    def upsert_chunks(self, document_id, filename, content_type, chunks, embeddings, **metadata):
        if len(chunks) != len(embeddings) or not embeddings:
            raise ValueError("Every indexed chunk must have exactly one embedding.")
        self.points.extend(
            (
                _payload_for(
                    document_id,
                    filename,
                    content_type,
                    index,
                    chunk,
                    metadata.get("content_hash"),
                    metadata.get("ingested_at"),
                    metadata.get("embedding_model"),
                    metadata.get("updated_at"),
                ),
                list(embedding),
            )
            for index, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True))
        )

    def search(self, embedding, limit, *, document_ids=None, filenames=None):
        def cosine(vector: list[float]) -> float:
            denominator = math.sqrt(sum(v * v for v in vector)) * math.sqrt(
                sum(v * v for v in embedding)
            )
            if denominator == 0:
                return 0.0
            return sum(a * b for a, b in zip(vector, embedding, strict=False)) / denominator

        ranked = [
            (payload, cosine(vector))
            for payload, vector in self.points
            if _matches(payload, document_ids, filenames)
        ]
        return sorted(ranked, key=lambda item: item[1], reverse=True)[:limit]

    def list_documents(self) -> list[dict]:
        documents: dict[str, dict] = {}
        for payload, _ in self.points:
            summary = documents.setdefault(
                str(payload["document_id"]), _summary_from_payload(payload, 0)
            )
            summary["chunks"] += 1
        return sorted(documents.values(), key=lambda item: item["filename"].lower())

    def find_document_by_hash(self, content_hash: str) -> dict | None:
        for document in self.list_documents():
            if document.get("content_hash") == content_hash:
                return document
        return None

    def get_document_chunks(self, document_id: str, *, limit: int = 50, offset: int = 0):
        payloads = [
            payload for payload, _ in self.points if payload.get("document_id") == document_id
        ]
        return _chunk_page(payloads, limit, offset)

    def get_document(self, document_id: str) -> dict | None:
        for document in self.list_documents():
            if document["id"] == document_id:
                return document
        return None

    def replace_document(self, document_id, filename, content_type, chunks, embeddings, **metadata):
        if len(chunks) != len(embeddings) or not embeddings:
            raise ValueError("Every indexed chunk must have exactly one embedding.")
        if not any(payload.get("document_id") == document_id for payload, _ in self.points):
            return False
        replacement = [
            (
                _payload_for(
                    document_id,
                    filename,
                    content_type,
                    index,
                    chunk,
                    metadata.get("content_hash"),
                    metadata.get("ingested_at"),
                    metadata.get("embedding_model"),
                    metadata.get("updated_at"),
                ),
                list(embedding),
            )
            for index, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True))
        ]
        self.points = [
            point for point in self.points if point[0].get("document_id") != document_id
        ] + replacement
        return True

    def delete_document(self, document_id: str) -> bool:
        before = len(self.points)
        self.points = [point for point in self.points if point[0].get("document_id") != document_id]
        return len(self.points) < before

    def close(self) -> None:
        return None


class QdrantStore:
    def __init__(self, url: str, collection_name: str, client: httpx.Client | None = None):
        self.client = client or httpx.Client(base_url=url.rstrip("/"), timeout=15.0)
        self.collection_name = collection_name
        self._indexes_ready = False

    def check_connection(self) -> None:
        self.client.get("/collections").raise_for_status()

    def _collection_response(self) -> httpx.Response:
        return self.client.get(f"/collections/{self.collection_name}")

    def _ensure_payload_indexes(self) -> None:
        if self._indexes_ready:
            return
        for field in ("document_id", "content_hash", "filename"):
            response = self.client.put(
                f"/collections/{self.collection_name}/index",
                params={"wait": "true"},
                json={"field_name": field, "field_schema": "keyword"},
            )
            # Index creation is idempotent in intent; older/already-indexed
            # collections may reject a duplicate definition.
            if response.status_code not in {200, 400, 409}:
                response.raise_for_status()
        self._indexes_ready = True

    def _ensure_collection(self, vector_size: int) -> None:
        response = self._collection_response()
        if response.status_code == 200:
            vectors = response.json()["result"]["config"]["params"]["vectors"]
            configured_size = vectors.get("size") if isinstance(vectors, dict) else None
            if configured_size != vector_size:
                raise ValueError(
                    f"Qdrant collection '{self.collection_name}' "
                    f"uses {configured_size}-dimensional "
                    f"vectors, but the configured embedding model returned {vector_size}. "
                    "Use a new collection name or recreate the collection."
                )
            self._ensure_payload_indexes()
            return
        if response.status_code != 404:
            response.raise_for_status()
        self.client.put(
            f"/collections/{self.collection_name}",
            json={"vectors": {"size": vector_size, "distance": "Cosine"}},
        ).raise_for_status()
        self._ensure_payload_indexes()

    @staticmethod
    def _filter(document_ids=None, filenames=None, content_hash=None) -> dict | None:
        conditions = []
        if document_ids:
            conditions.append({"key": "document_id", "match": {"any": document_ids}})
        if filenames:
            conditions.append({"key": "filename", "match": {"any": filenames}})
        if content_hash:
            conditions.append({"key": "content_hash", "match": {"value": content_hash}})
        return {"must": conditions} if conditions else None

    def _validate_embeddings(self, chunks, embeddings) -> None:
        if len(chunks) != len(embeddings) or not embeddings:
            raise ValueError("Every indexed chunk must have exactly one embedding.")
        if any(len(embedding) != len(embeddings[0]) for embedding in embeddings):
            raise ValueError("All chunk embeddings must have the same vector dimension.")

    def _upsert_points(self, document_id, filename, content_type, chunks, embeddings, metadata):
        self._ensure_collection(len(embeddings[0]))
        points = [
            {
                "id": str(uuid4()),
                "vector": embedding,
                "payload": _payload_for(
                    document_id,
                    filename,
                    content_type,
                    index,
                    chunk,
                    metadata.get("content_hash"),
                    metadata.get("ingested_at"),
                    metadata.get("embedding_model"),
                    metadata.get("updated_at"),
                ),
            }
            for index, (chunk, embedding) in enumerate(zip(chunks, embeddings, strict=True))
        ]
        for start in range(0, len(points), 128):
            self.client.put(
                f"/collections/{self.collection_name}/points",
                params={"wait": "true"},
                json={"points": points[start : start + 128]},
            ).raise_for_status()

    def upsert_chunks(self, document_id, filename, content_type, chunks, embeddings, **metadata):
        self._validate_embeddings(chunks, embeddings)
        self._upsert_points(document_id, filename, content_type, chunks, embeddings, metadata)

    def search(self, embedding, limit, *, document_ids=None, filenames=None):
        response = self._collection_response()
        if response.status_code == 404:
            return []
        response.raise_for_status()
        body: dict[str, Any] = {"query": embedding, "limit": limit, "with_payload": True}
        query_filter = self._filter(document_ids, filenames)
        if query_filter:
            body["filter"] = query_filter
        response = self.client.post(f"/collections/{self.collection_name}/points/query", json=body)
        response.raise_for_status()
        return [
            (point.get("payload") or {}, float(point["score"]))
            for point in response.json()["result"]["points"]
        ]

    def _scroll(self, *, query_filter=None, limit=256, include_text=False):
        offset = None
        while True:
            body: dict[str, Any] = {
                "offset": offset,
                "limit": limit,
                "with_payload": True if include_text else {"exclude": ["text"]},
                "with_vector": False,
            }
            if query_filter:
                body["filter"] = query_filter
            response = self.client.post(
                f"/collections/{self.collection_name}/points/scroll", json=body
            )
            response.raise_for_status()
            page = response.json()["result"]
            yield from page["points"]
            offset = page.get("next_page_offset")
            if offset is None:
                break

    def list_documents(self) -> list[dict]:
        response = self._collection_response()
        if response.status_code == 404:
            return []
        response.raise_for_status()
        documents: dict[str, dict] = {}
        for point in self._scroll():
            payload = point.get("payload") or {}
            document_id = payload.get("document_id")
            if document_id:
                summary = documents.setdefault(document_id, _summary_from_payload(payload, 0))
                summary["chunks"] += 1
        return sorted(documents.values(), key=lambda item: item["filename"].lower())

    def find_document_by_hash(self, content_hash: str) -> dict | None:
        response = self._collection_response()
        if response.status_code == 404:
            return None
        response.raise_for_status()
        points = list(self._scroll(query_filter=self._filter(content_hash=content_hash), limit=1))
        if not points:
            return None
        payload = points[0].get("payload") or {}
        document_id = payload.get("document_id")
        if not document_id:
            return None
        chunks = sum(
            1
            for _ in self._scroll(query_filter=self._filter(document_ids=[document_id]), limit=256)
        )
        return _summary_from_payload(payload, chunks)

    def get_document_chunks(self, document_id: str, *, limit: int = 50, offset: int = 0):
        response = self._collection_response()
        if response.status_code == 404:
            return None
        response.raise_for_status()
        payloads = [
            point.get("payload") or {}
            for point in self._scroll(
                query_filter=self._filter(document_ids=[document_id]),
                include_text=True,
            )
        ]
        return _chunk_page(payloads, limit, offset)

    def get_document(self, document_id: str) -> dict | None:
        response = self._collection_response()
        if response.status_code == 404:
            return None
        response.raise_for_status()
        points = list(
            self._scroll(query_filter=self._filter(document_ids=[document_id]), limit=256)
        )
        if not points:
            return None
        return _summary_from_payload(points[0].get("payload") or {}, len(points))

    def replace_document(self, document_id, filename, content_type, chunks, embeddings, **metadata):
        """Swap a document's chunks in place, keeping its ID.

        New points are written before the old point IDs are deleted, so a
        failed write leaves the previous version indexed. The swap is not
        transactional: if deleting the old points fails after the write,
        both versions are present until the document is replaced again or
        deleted.
        """
        self._validate_embeddings(chunks, embeddings)
        response = self._collection_response()
        if response.status_code == 404:
            return False
        response.raise_for_status()
        old_ids = [
            point["id"]
            for point in self._scroll(
                query_filter=self._filter(document_ids=[document_id]), limit=256
            )
            if point.get("id") is not None
        ]
        if not old_ids:
            return False
        self._upsert_points(document_id, filename, content_type, chunks, embeddings, metadata)
        for start in range(0, len(old_ids), 256):
            self.client.post(
                f"/collections/{self.collection_name}/points/delete",
                params={"wait": "true"},
                json={"points": old_ids[start : start + 256]},
            ).raise_for_status()
        return True

    def delete_document(self, document_id: str) -> bool:
        response = self._collection_response()
        if response.status_code == 404:
            return False
        response.raise_for_status()
        document_filter = self._filter(document_ids=[document_id])
        points = list(self._scroll(query_filter=document_filter, limit=1))
        if not points:
            return False
        self.client.post(
            f"/collections/{self.collection_name}/points/delete",
            params={"wait": "true"},
            json={"filter": document_filter},
        ).raise_for_status()
        return True

    def close(self) -> None:
        self.client.close()
