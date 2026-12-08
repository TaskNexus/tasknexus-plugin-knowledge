from __future__ import annotations

from typing import Any

from plugin_system.base import PluginMcpTool

from .models import KnowledgeDocument, KnowledgeQueryLog
from .permissions import require_dataset_view
from .rag.retrieval import retrieve_datasets
from .services import list_accessible_datasets_brief


def build_knowledge_mcp_tools() -> list[PluginMcpTool]:
    def knowledge_list(user, arguments: dict[str, Any]):
        raw_project_id = arguments.get("project_id")
        project_id = int(raw_project_id) if raw_project_id not in (None, "") else None
        include_shared = bool(arguments.get("include_shared", True))
        return {
            "datasets": list_accessible_datasets_brief(
                user,
                project_id=project_id,
                include_shared=include_shared,
            )
        }

    def knowledge_retrieve(user, arguments: dict[str, Any]):
        query = str(arguments.get("query") or "").strip()
        if not query:
            raise ValueError("请提供检索 query 参数。")
        raw_ids = arguments.get("dataset_ids")
        single_id = str(arguments.get("dataset_id") or "").strip()
        if isinstance(raw_ids, list) and raw_ids:
            dataset_ids = [str(item).strip() for item in raw_ids if str(item).strip()]
        elif single_id:
            dataset_ids = [single_id]
        else:
            raw_project_id = arguments.get("project_id")
            project_id = int(raw_project_id) if raw_project_id not in (None, "") else None
            accessible = list_accessible_datasets_brief(user, project_id=project_id, include_shared=True)
            dataset_ids = [item["id"] for item in accessible]
        top_k = max(1, min(20, int(arguments.get("top_k") or 5)))
        raw_threshold = arguments.get("score_threshold")
        score_threshold = float(raw_threshold) if raw_threshold not in (None, "") else None
        metadata_conditions = arguments.get("metadata_conditions")
        records = retrieve_datasets(
            user=user,
            dataset_ids=dataset_ids,
            query=query,
            top_k=top_k,
            score_threshold=score_threshold,
            metadata_conditions=metadata_conditions if isinstance(metadata_conditions, dict) else None,
            source=KnowledgeQueryLog.SOURCE_MCP,
        )
        return {"query": query, "records": records}

    def knowledge_get_document(user, arguments: dict[str, Any]):
        document_id = str(arguments.get("document_id") or "").strip()
        if not document_id:
            raise ValueError("请提供 document_id 参数。")
        document = KnowledgeDocument.objects.select_related("dataset").filter(id=document_id).first()
        if document is None:
            raise ValueError("文档不存在。")
        require_dataset_view(user, document.dataset)
        offset = max(0, int(arguments.get("offset") or 0))
        limit = max(1, min(50, int(arguments.get("limit") or 20)))
        segments = list(document.segments.filter(enabled=True).order_by("position")[offset : offset + limit])
        return {
            "document_id": str(document.id),
            "dataset_id": str(document.dataset_id),
            "name": document.name,
            "data_source_type": document.data_source_type,
            "word_count": document.word_count,
            "metadata": document.doc_metadata,
            "segments": [
                {
                    "id": str(segment.id),
                    "position": segment.position,
                    "content": segment.content,
                    "answer": segment.answer,
                    "keywords": segment.keywords,
                }
                for segment in segments
            ],
        }

    return [
        PluginMcpTool(
            name="knowledge_list",
            description="List TaskNexus knowledge bases (datasets) accessible to the current user, including project and cross-project shared knowledge bases.",
            input_schema={
                "type": "object",
                "properties": {
                    "project_id": {"type": "integer"},
                    "include_shared": {"type": "boolean"},
                },
                "additionalProperties": False,
            },
            handler=knowledge_list,
        ),
        PluginMcpTool(
            name="knowledge_retrieve",
            description="Retrieve relevant chunks from one or more TaskNexus knowledge bases using semantic, full-text, or hybrid search with optional metadata filters.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "dataset_id": {"type": "string"},
                    "dataset_ids": {"type": "array", "items": {"type": "string"}},
                    "project_id": {"type": "integer"},
                    "top_k": {"type": "integer"},
                    "score_threshold": {"type": "number"},
                    "metadata_conditions": {"type": "object"},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=knowledge_retrieve,
        ),
        PluginMcpTool(
            name="knowledge_get_document",
            description="Read segments and metadata of a specific knowledge base document by document_id.",
            input_schema={
                "type": "object",
                "properties": {
                    "document_id": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["document_id"],
                "additionalProperties": False,
            },
            handler=knowledge_get_document,
        ),
    ]
