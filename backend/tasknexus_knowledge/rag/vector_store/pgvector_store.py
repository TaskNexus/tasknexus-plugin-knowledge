from __future__ import annotations

from typing import Sequence

from django.db import connection

from ..embeddings import normalize_vector
from .base import BaseVectorStore, VectorRecord, VectorSearchHit


def _format_pgvector_literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(value):.7g}" for value in vector) + "]"


class PgVectorStore(BaseVectorStore):
    backend_name = "pgvector"

    def __init__(self, *, table_name: str = "knowledge_pgvector_entries"):
        self.table_name = table_name

    def _ensure_table(self) -> None:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'")
            if cursor.fetchone() is None:
                raise RuntimeError("当前 PostgreSQL 实例未安装 pgvector 扩展，请切换为 pg_builtin 或安装 pgvector。")
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cursor.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    dataset_id UUID NOT NULL,
                    document_id UUID NOT NULL,
                    segment_id UUID NOT NULL,
                    index_node_id VARCHAR(64) NOT NULL,
                    dimension INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector NOT NULL,
                    PRIMARY KEY (dataset_id, index_node_id)
                )
                """
            )
            cursor.execute(
                f"CREATE INDEX IF NOT EXISTS {self.table_name}_doc_idx ON {self.table_name} (dataset_id, document_id)"
            )

    def upsert_vectors(self, dataset_id: str, records: list[VectorRecord]) -> None:
        if not records:
            return
        self._ensure_table()
        with connection.cursor() as cursor:
            for record in records:
                normalized = normalize_vector(record.vector)
                literal = _format_pgvector_literal(normalized)
                cursor.execute(
                    f"""
                    INSERT INTO {self.table_name}
                        (dataset_id, document_id, segment_id, index_node_id, dimension, content, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
                    ON CONFLICT (dataset_id, index_node_id) DO UPDATE SET
                        document_id = EXCLUDED.document_id,
                        segment_id = EXCLUDED.segment_id,
                        dimension = EXCLUDED.dimension,
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding
                    """,
                    [
                        dataset_id,
                        record.document_id,
                        record.segment_id,
                        record.index_node_id,
                        len(normalized),
                        record.content,
                        literal,
                    ],
                )

    def delete_by_node_ids(self, dataset_id: str, node_ids: list[str]) -> None:
        if not node_ids:
            return
        self._ensure_table()
        with connection.cursor() as cursor:
            cursor.execute(
                f"DELETE FROM {self.table_name} WHERE dataset_id = %s AND index_node_id = ANY(%s)",
                [dataset_id, node_ids],
            )

    def delete_by_document_id(self, dataset_id: str, document_id: str) -> None:
        self._ensure_table()
        with connection.cursor() as cursor:
            cursor.execute(
                f"DELETE FROM {self.table_name} WHERE dataset_id = %s AND document_id = %s",
                [dataset_id, document_id],
            )

    def delete_dataset(self, dataset_id: str) -> None:
        self._ensure_table()
        with connection.cursor() as cursor:
            cursor.execute(
                f"DELETE FROM {self.table_name} WHERE dataset_id = %s",
                [dataset_id],
            )

    def search_by_vector(
        self,
        dataset_id: str,
        query_vector: Sequence[float],
        *,
        top_k: int = 4,
        score_threshold: float | None = None,
        document_ids_filter: list[str] | None = None,
    ) -> list[VectorSearchHit]:
        self._ensure_table()
        if document_ids_filter is not None and not document_ids_filter:
            return []
        normalized = normalize_vector(query_vector)
        literal = _format_pgvector_literal(normalized)
        params: list = [literal, dataset_id, len(normalized)]
        where_clauses = ["dataset_id = %s", "dimension = %s"]
        if document_ids_filter is not None:
            where_clauses.append("document_id = ANY(%s::uuid[])")
            params.append(document_ids_filter)
        params.extend([literal, max(1, int(top_k))])

        sql = f"""
            SELECT index_node_id, document_id, segment_id, content,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM {self.table_name}
            WHERE {' AND '.join(where_clauses)}
            ORDER BY embedding <=> %s::vector ASC
            LIMIT %s
        """
        with connection.cursor() as cursor:
            cursor.execute(sql, params)
            rows = cursor.fetchall()

        hits: list[VectorSearchHit] = []
        for row in rows:
            score = max(0.0, min(1.0, float(row[4])))
            if score_threshold is not None and score < float(score_threshold):
                continue
            hits.append(
                VectorSearchHit(
                    index_node_id=str(row[0]),
                    document_id=str(row[1]),
                    segment_id=str(row[2]),
                    content=str(row[3]),
                    score=score,
                )
            )
        return hits

    def health_check(self) -> dict:
        self._ensure_table()
        return {
            "ok": True,
            "backend": self.backend_name,
            "detail": f"pgvector 扩展可用，向量表 {self.table_name} 已就绪。",
        }
