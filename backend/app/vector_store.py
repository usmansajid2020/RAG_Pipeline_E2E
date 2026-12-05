from uuid import uuid4

import httpx


class QdrantStore:
    def __init__(self, url: str, collection_name: str, client: httpx.Client | None = None):
        self.client = client or httpx.Client(base_url=url.rstrip("/"), timeout=15.0)
        self.collection_name = collection_name

    def check_connection(self) -> None:
        self.client.get("/collections").raise_for_status()

    def _collection_response(self) -> httpx.Response:
        return self.client.get(f"/collections/{self.collection_name}")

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
            return
        if response.status_code != 404:
            response.raise_for_status()
        self.client.put(
            f"/collections/{self.collection_name}",
            json={"vectors": {"size": vector_size, "distance": "Cosine"}},
        ).raise_for_status()

    def upsert_chunks(
        self,
        document_id: str,
        filename: str,
        content_type: str,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> None:
        if len(chunks) != len(embeddings) or not embeddings:
            raise ValueError("Every indexed chunk must have exactly one embedding.")
        if any(len(embedding) != len(embeddings[0]) for embedding in embeddings):
            raise ValueError("All chunk embeddings must have the same vector dimension.")
        self._ensure_collection(len(embeddings[0]))
        points = [
            {
                "id": str(uuid4()),
                "vector": embedding,
                "payload": {
                    "document_id": document_id,
                    "filename": filename,
                    "content_type": content_type,
                    "chunk_index": index,
                    "text": text,
                },
            }
            for index, (text, embedding) in enumerate(zip(chunks, embeddings, strict=True))
        ]
        self.client.put(
            f"/collections/{self.collection_name}/points",
            params={"wait": "true"},
            json={"points": points},
        ).raise_for_status()

    def search(self, embedding: list[float], limit: int) -> list[tuple[dict, float]]:
        response = self._collection_response()
        if response.status_code == 404:
            return []
        response.raise_for_status()
        response = self.client.post(
            f"/collections/{self.collection_name}/points/query",
            json={"query": embedding, "limit": limit, "with_payload": True},
        )
        response.raise_for_status()
        return [
            (point.get("payload") or {}, point["score"])
            for point in response.json()["result"]["points"]
        ]

    def list_documents(self) -> list[dict]:
        response = self._collection_response()
        if response.status_code == 404:
            return []
        response.raise_for_status()
        documents: dict[str, dict] = {}
        offset = None
        while True:
            response = self.client.post(
                f"/collections/{self.collection_name}/points/scroll",
                json={
                    "offset": offset,
                    "limit": 256,
                    "with_payload": True,
                    "with_vector": False,
                },
            )
            response.raise_for_status()
            page = response.json()["result"]
            for point in page["points"]:
                payload = point.get("payload") or {}
                document_id = payload.get("document_id")
                if document_id:
                    summary = documents.setdefault(
                        document_id,
                        {
                            "id": document_id,
                            "filename": payload.get("filename", "unknown"),
                            "content_type": payload.get("content_type", "application/octet-stream"),
                            "chunks": 0,
                        },
                    )
                    summary["chunks"] += 1
            offset = page.get("next_page_offset")
            if offset is None:
                break
        return sorted(documents.values(), key=lambda document: document["filename"].lower())

    def delete_document(self, document_id: str) -> bool:
        response = self._collection_response()
        if response.status_code == 404:
            return False
        response.raise_for_status()
        document_filter = {"must": [{"key": "document_id", "match": {"value": document_id}}]}
        response = self.client.post(
            f"/collections/{self.collection_name}/points/scroll",
            json={
                "filter": document_filter,
                "limit": 1,
                "with_payload": False,
                "with_vector": False,
            },
        )
        response.raise_for_status()
        if not response.json()["result"]["points"]:
            return False
        self.client.post(
            f"/collections/{self.collection_name}/points/delete",
            params={"wait": "true"},
            json={"filter": document_filter},
        ).raise_for_status()
        return True

    def close(self) -> None:
        self.client.close()
