from __future__ import annotations

from typing import Sequence

from ...models import KnowledgeVectorEntry
from ..embeddings import bytes_to_vector, normalize_vector, vector_to_bytes
from .base import BaseVectorStore, VectorRecord, VectorSearchHit


class PgBuiltinVectorStore(BaseVectorStore):
    backend_name = "pg_builtin"

    def upsert_vectors(self, dataset_id: str, records: list[VectorRecord]) -> None:
        if not records:
            return
        node_ids = [record.index_node_id for record in records]
        KnowledgeVectorEntry.objects.filter(
            dataset_id=dataset_id,
            index_node_id__in=node_ids,
        ).delete()
        entries = []
        for record in records:
            normalized = normalize_vector(record.vector)
            entries.append(
                KnowledgeVectorEntry(
                    dataset_id=dataset_id,
                    document_id=record.document_id,
                    segment_id=record.segment_id,
                    index_node_id=record.index_node_id,
                    dimension=len(normalized),
                    vector_bytes=vector_to_bytes(normalized),
                    content=record.content,
                )
            )
        KnowledgeVectorEntry.objects.bulk_create(entries, batch_size=200)

    def delete_by_node_ids(self, dataset_id: str, node_ids: list[str]) -> None:
        if not node_ids:
            return
        KnowledgeVectorEntry.objects.filter(
            dataset_id=dataset_id,
            index_node_id__in=node_ids,
        ).delete()

    def delete_by_document_id(self, dataset_id: str, document_id: str) -> None:
        KnowledgeVectorEntry.objects.filter(
            dataset_id=dataset_id,
            document_id=document_id,
        ).delete()

    def delete_dataset(self, dataset_id: str) -> None:
        KnowledgeVectorEntry.objects.filter(dataset_id=dataset_id).delete()

    def search_by_vector(
        self,
        dataset_id: str,
        query_vector: Sequence[float],
        *,
        top_k: int = 4,
        score_threshold: float | None = None,
        document_ids_filter: list[str] | None = None,
    ) -> list[VectorSearchHit]:
        normalized_query = normalize_vector(query_vector)
        dimension = len(normalized_query)
        queryset = KnowledgeVectorEntry.objects.filter(
            dataset_id=dataset_id,
            dimension=dimension,
            document__enabled=True,
            document__archived=False,
        )
        if document_ids_filter is not None:
            if not document_ids_filter:
                return []
            queryset = queryset.filter(document_id__in=document_ids_filter)

        rows = list(
            queryset.values_list(
                "index_node_id",
                "document_id",
                "segment_id",
                "content",
                "vector_bytes",
            )
        )
        if not rows:
            return []

        scored_pairs: list[tuple[int, float]] = []
        try:
            import numpy as np

            raw_buffer = b"".join(bytes(row[4]) for row in rows)
            matrix = np.frombuffer(raw_buffer, dtype="<f4").reshape(len(rows), dimension)
            query_arr = np.asarray(normalized_query, dtype=np.float32)
            scores = matrix @ query_arr
            for index, score_value in enumerate(scores.tolist()):
                score = max(0.0, min(1.0, float(score_value)))
                if score_threshold is None or score >= float(score_threshold):
                    scored_pairs.append((index, score))
        except ImportError:
            for index, row in enumerate(rows):
                vec = bytes_to_vector(row[4])
                dot = sum(left * right for left, right in zip(vec, normalized_query))
                score = max(0.0, min(1.0, float(dot)))
                if score_threshold is None or score >= float(score_threshold):
                    scored_pairs.append((index, score))

        scored_pairs.sort(key=lambda item: item[1], reverse=True)
        hits: list[VectorSearchHit] = []
        for row_index, score in scored_pairs[: max(1, int(top_k))]:
            row = rows[row_index]
            hits.append(
                VectorSearchHit(
                    index_node_id=str(row[0]),
                    document_id=str(row[1]),
                    segment_id=str(row[2]),
                    content=str(row[3]),
                    score=round(score, 6),
                )
            )
        return hits

    def health_check(self) -> dict:
        count = KnowledgeVectorEntry.objects.count()
        return {
            "ok": True,
            "backend": self.backend_name,
            "detail": f"PostgreSQL 内置向量存储就绪，当前已索引 {count} 条向量记录。",
        }
