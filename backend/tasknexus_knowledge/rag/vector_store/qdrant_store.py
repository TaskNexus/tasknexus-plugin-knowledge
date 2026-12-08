from __future__ import annotations

from typing import Any, Sequence

import httpx

from ..embeddings import normalize_vector
from .base import BaseVectorStore, VectorRecord, VectorSearchHit


class QdrantVectorStore(BaseVectorStore):
    backend_name = "qdrant"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str = "",
        collection_prefix: str = "tasknexus_kb",
        timeout_seconds: int = 20,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.collection_prefix = collection_prefix
        self.timeout_seconds = timeout_seconds

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
        return headers

    def _collection_name(self, dataset_id: str) -> str:
        normalized_id = str(dataset_id).replace("-", "_")
        return f"{self.collection_prefix}_{normalized_id}"

    def _ensure_collection(self, client: httpx.Client, dataset_id: str, dimension: int) -> None:
        collection = self._collection_name(dataset_id)
        response = client.get(f"{self.base_url}/collections/{collection}", headers=self._headers())
        if response.status_code == 200:
            return
        create_response = client.put(
            f"{self.base_url}/collections/{collection}",
            headers=self._headers(),
            json={"vectors": {"size": int(dimension), "distance": "Cosine"}},
        )
        if create_response.status_code >= 400:
            raise RuntimeError(f"创建 Qdrant 集合失败（HTTP {create_response.status_code}）：{create_response.text[:200]}")

    def upsert_vectors(self, dataset_id: str, records: list[VectorRecord]) -> None:
        if not records:
            return
        dimension = len(records[0].vector)
        collection = self._collection_name(dataset_id)
        points = []
        for record in records:
            normalized = normalize_vector(record.vector)
            points.append(
                {
                    "id": record.index_node_id,
                    "vector": normalized,
                    "payload": {
                        "dataset_id": str(dataset_id),
                        "document_id": str(record.document_id),
                        "segment_id": str(record.segment_id),
                        "index_node_id": str(record.index_node_id),
                        "content": record.content,
                    },
                }
            )
        with httpx.Client(timeout=self.timeout_seconds) as client:
            self._ensure_collection(client, dataset_id, dimension)
            response = client.put(
                f"{self.base_url}/collections/{collection}/points?wait=true",
                headers=self._headers(),
                json={"points": points},
            )
            if response.status_code >= 400:
                raise RuntimeError(f"写入 Qdrant 向量失败（HTTP {response.status_code}）：{response.text[:200]}")

    def delete_by_node_ids(self, dataset_id: str, node_ids: list[str]) -> None:
        if not node_ids:
            return
        collection = self._collection_name(dataset_id)
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(
                f"{self.base_url}/collections/{collection}/points/delete?wait=true",
                headers=self._headers(),
                json={"points": node_ids},
            )
            if response.status_code not in (200, 404):
                raise RuntimeError(f"删除 Qdrant 向量节点失败（HTTP {response.status_code}）：{response.text[:200]}")

    def delete_by_document_id(self, dataset_id: str, document_id: str) -> None:
        collection = self._collection_name(dataset_id)
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(
                f"{self.base_url}/collections/{collection}/points/delete?wait=true",
                headers=self._headers(),
                json={
                    "filter": {
                        "must": [{"key": "document_id", "match": {"value": str(document_id)}}],
                    }
                },
            )
            if response.status_code not in (200, 404):
                raise RuntimeError(f"按文档删除 Qdrant 向量失败（HTTP {response.status_code}）：{response.text[:200]}")

    def delete_dataset(self, dataset_id: str) -> None:
        collection = self._collection_name(dataset_id)
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.delete(
                f"{self.base_url}/collections/{collection}",
                headers=self._headers(),
            )
            if response.status_code not in (200, 404):
                raise RuntimeError(f"删除 Qdrant 集合失败（HTTP {response.status_code}）：{response.text[:200]}")

    def search_by_vector(
        self,
        dataset_id: str,
        query_vector: Sequence[float],
        *,
        top_k: int = 4,
        score_threshold: float | None = None,
        document_ids_filter: list[str] | None = None,
    ) -> list[VectorSearchHit]:
        if document_ids_filter is not None and not document_ids_filter:
            return []
        collection = self._collection_name(dataset_id)
        normalized = normalize_vector(query_vector)
        body: dict[str, Any] = {
            "vector": normalized,
            "limit": max(1, int(top_k)),
            "with_payload": True,
        }
        if score_threshold is not None:
            body["score_threshold"] = float(score_threshold)
        if document_ids_filter is not None:
            body["filter"] = {
                "must": [{"key": "document_id", "match": {"any": [str(item) for item in document_ids_filter]}}]
            }

        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(
                f"{self.base_url}/collections/{collection}/points/search",
                headers=self._headers(),
                json=body,
            )
            if response.status_code == 404:
                return []
            if response.status_code >= 400:
                raise RuntimeError(f"Qdrant 向量检索失败（HTTP {response.status_code}）：{response.text[:200]}")
            payload = response.json()

        hits: list[VectorSearchHit] = []
        for item in payload.get("result") or []:
            meta = item.get("payload") or {}
            hits.append(
                VectorSearchHit(
                    index_node_id=str(meta.get("index_node_id") or item.get("id") or ""),
                    document_id=str(meta.get("document_id") or ""),
                    segment_id=str(meta.get("segment_id") or ""),
                    content=str(meta.get("content") or ""),
                    score=max(0.0, min(1.0, float(item.get("score") or 0.0))),
                )
            )
        return hits

    def health_check(self) -> dict:
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.get(f"{self.base_url}/collections", headers=self._headers())
            if response.status_code >= 400:
                raise RuntimeError(f"连接 Qdrant 失败（HTTP {response.status_code}）：{response.text[:200]}")
            data = response.json()
        collections = data.get("result", {}).get("collections", [])
        return {
            "ok": True,
            "backend": self.backend_name,
            "detail": f"Qdrant 连接正常，当前共有 {len(collections)} 个集合。",
        }
