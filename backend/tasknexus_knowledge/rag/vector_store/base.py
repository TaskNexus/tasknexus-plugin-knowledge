from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class VectorRecord:
    index_node_id: str
    document_id: str
    segment_id: str
    content: str
    vector: Sequence[float]


@dataclass(frozen=True)
class VectorSearchHit:
    index_node_id: str
    document_id: str
    segment_id: str
    content: str
    score: float


class BaseVectorStore(ABC):
    backend_name: str = ""

    @abstractmethod
    def upsert_vectors(self, dataset_id: str, records: list[VectorRecord]) -> None:
        raise NotImplementedError

    @abstractmethod
    def delete_by_node_ids(self, dataset_id: str, node_ids: list[str]) -> None:
        raise NotImplementedError

    @abstractmethod
    def delete_by_document_id(self, dataset_id: str, document_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def delete_dataset(self, dataset_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def search_by_vector(
        self,
        dataset_id: str,
        query_vector: Sequence[float],
        *,
        top_k: int = 4,
        score_threshold: float | None = None,
        document_ids_filter: list[str] | None = None,
    ) -> list[VectorSearchHit]:
        raise NotImplementedError

    @abstractmethod
    def health_check(self) -> dict:
        raise NotImplementedError
