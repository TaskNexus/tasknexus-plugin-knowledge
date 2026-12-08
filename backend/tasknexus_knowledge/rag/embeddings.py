from __future__ import annotations

from array import array
import hashlib
import math
from typing import Any, Sequence

import httpx

from ..config_schema import resolve_embedding_provider
from ..models import KnowledgeEmbeddingCache


def _try_numpy():
    try:
        import numpy as np

        return np
    except ImportError:
        return None


def normalize_vector(values: Sequence[float]) -> list[float]:
    np = _try_numpy()
    if np is not None:
        arr = np.asarray(values, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        return arr.tolist()
    floats = [float(value) for value in values]
    norm = math.sqrt(sum(value * value for value in floats))
    if norm > 0.0:
        return [value / norm for value in floats]
    return floats


def vector_to_bytes(vector: Sequence[float]) -> bytes:
    np = _try_numpy()
    if np is not None:
        return np.asarray(vector, dtype="<f4").tobytes()
    buf = array("f", [float(value) for value in vector])
    return buf.tobytes()


def bytes_to_vector(raw_bytes: bytes | memoryview) -> list[float]:
    np = _try_numpy()
    if np is not None:
        return np.frombuffer(bytes(raw_bytes), dtype="<f4").tolist()
    buf = array("f")
    buf.frombytes(bytes(raw_bytes))
    return list(buf)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class OpenAICompatibleEmbeddingClient:
    def __init__(
        self,
        *,
        provider_id: str,
        base_url: str,
        api_key: str,
        model: str,
        batch_size: int = 32,
        timeout_seconds: int = 30,
        dimensions: int | None = None,
    ):
        self.provider_id = provider_id
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.batch_size = max(1, int(batch_size or 32))
        self.timeout_seconds = max(5, int(timeout_seconds or 30))
        self.dimensions = dimensions

    @classmethod
    def from_provider(cls, provider_id: str, model_name: str = "") -> "OpenAICompatibleEmbeddingClient":
        config = resolve_embedding_provider(provider_id, model_name)
        return cls(
            provider_id=config["id"],
            base_url=config["base_url"],
            api_key=config.get("api_key", ""),
            model=config["model"],
            batch_size=int(config.get("batch_size") or 32),
            timeout_seconds=int(config.get("timeout_seconds") or 30),
            dimensions=config.get("dimensions"),
        )

    def _endpoint(self) -> str:
        if self.base_url.endswith("/embeddings"):
            return self.base_url
        return f"{self.base_url}/embeddings"

    def embed_batch_remote(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout_seconds) as client:
            for offset in range(0, len(texts), self.batch_size):
                batch = texts[offset : offset + self.batch_size]
                payload: dict[str, Any] = {
                    "model": self.model,
                    "input": batch,
                }
                if self.dimensions:
                    payload["dimensions"] = int(self.dimensions)
                try:
                    response = client.post(self._endpoint(), headers=headers, json=payload)
                except Exception as exc:
                    raise RuntimeError(f"请求 Embedding 接口失败：{exc}") from exc
                if response.status_code >= 400:
                    raise RuntimeError(
                        f"Embedding 接口返回异常（HTTP {response.status_code}）：{response.text[:300]}"
                    )
                body = response.json()
                data_items = body.get("data")
                if not isinstance(data_items, list) or len(data_items) != len(batch):
                    raise RuntimeError("Embedding 接口返回格式异常，向量数量与请求不一致。")
                sorted_items = sorted(data_items, key=lambda item: int(item.get("index", 0)))
                for item in sorted_items:
                    raw_embedding = item.get("embedding")
                    if not isinstance(raw_embedding, list) or not raw_embedding:
                        raise RuntimeError("Embedding 接口返回空向量。")
                    vectors.append(normalize_vector(raw_embedding))
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        hashes = [_text_hash(text) for text in texts]
        unique_hashes = list(dict.fromkeys(hashes))
        cached_map: dict[str, list[float]] = {}
        cached_rows = KnowledgeEmbeddingCache.objects.filter(
            provider=self.provider_id,
            model_name=self.model,
            content_hash__in=unique_hashes,
        )
        for row in cached_rows:
            cached_map[row.content_hash] = bytes_to_vector(row.vector_bytes)

        missing_hashes: list[str] = []
        missing_texts: list[str] = []
        seen_missing: set[str] = set()
        for text, content_hash in zip(texts, hashes):
            if content_hash not in cached_map and content_hash not in seen_missing:
                seen_missing.add(content_hash)
                missing_hashes.append(content_hash)
                missing_texts.append(text)

        if missing_texts:
            computed_vectors = self.embed_batch_remote(missing_texts)
            new_entries = []
            for content_hash, vector in zip(missing_hashes, computed_vectors):
                cached_map[content_hash] = vector
                new_entries.append(
                    KnowledgeEmbeddingCache(
                        provider=self.provider_id,
                        model_name=self.model,
                        content_hash=content_hash,
                        dimension=len(vector),
                        vector_bytes=vector_to_bytes(vector),
                    )
                )
            KnowledgeEmbeddingCache.objects.bulk_create(new_entries, ignore_conflicts=True)

        return [cached_map[content_hash] for content_hash in hashes]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_documents([query])[0]
