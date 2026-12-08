from __future__ import annotations

from ...config_schema import get_runtime_global_config
from .base import BaseVectorStore
from .pg_builtin import PgBuiltinVectorStore
from .pgvector_store import PgVectorStore
from .qdrant_store import QdrantVectorStore


def get_vector_store(override_config: dict | None = None) -> BaseVectorStore:
    vector_config = override_config or get_runtime_global_config(include_secrets=True)["vector_store"]
    backend = str(vector_config.get("backend") or "pg_builtin").strip()
    if backend == "pg_builtin":
        return PgBuiltinVectorStore()
    if backend == "pgvector":
        return PgVectorStore(table_name=str(vector_config.get("pgvector_table") or "knowledge_pgvector_entries"))
    if backend == "qdrant":
        base_url = str(vector_config.get("qdrant_url") or "").strip()
        if not base_url:
            raise ValueError("已选择 Qdrant 向量存储后端，但未配置 Qdrant 服务地址。")
        return QdrantVectorStore(
            base_url=base_url,
            api_key=str(vector_config.get("qdrant_api_key") or ""),
            collection_prefix=str(vector_config.get("qdrant_collection_prefix") or "tasknexus_kb"),
        )
    raise ValueError(f"不支持的向量存储后端：{backend}。")
