from __future__ import annotations

from typing import Any

from django.db.models import Sum
from projects.models import Project
from plugin_system.sdk.avatars import get_user_avatar_url
from users.display import get_user_display_name

from .models import (
    KnowledgeChildChunk,
    KnowledgeDataset,
    KnowledgeDocument,
    KnowledgeExternalApi,
    KnowledgeExternalBinding,
    KnowledgeMetadataField,
    KnowledgeProcessRule,
    KnowledgeQueryLog,
    KnowledgeSegment,
)
from .permissions import can_manage_dataset
from .rag.metadata_filter import BUILT_IN_FIELDS


def serialize_dataset(dataset: KnowledgeDataset, *, user=None, project_name_map: dict[int, str] | None = None) -> dict[str, Any]:
    active_documents = dataset.documents.filter(archived=False)
    doc_count = active_documents.count()
    word_count = active_documents.aggregate(total=Sum("word_count")).get("total") or 0
    project_name = (
        project_name_map.get(dataset.project_id, "")
        if project_name_map is not None
        else (Project.objects.filter(id=dataset.project_id).values_list("name", flat=True).first() or "")
    )
    external_info = None
    if dataset.provider == KnowledgeDataset.PROVIDER_EXTERNAL:
        binding = KnowledgeExternalBinding.objects.select_related("external_api").filter(dataset=dataset).first()
        if binding is not None:
            external_info = {
                "external_knowledge_api_id": str(binding.external_api_id),
                "external_knowledge_api_name": binding.external_api.name,
                "external_knowledge_api_endpoint": binding.external_api.endpoint,
                "external_knowledge_id": binding.external_knowledge_id,
            }
    return {
        "id": str(dataset.id),
        "project_id": dataset.project_id,
        "project_name": project_name,
        "name": dataset.name,
        "description": dataset.description,
        "provider": dataset.provider,
        "permission": dataset.permission,
        "is_shared": dataset.is_shared,
        "indexing_technique": dataset.indexing_technique,
        "doc_form": dataset.doc_form,
        "embedding_provider": dataset.embedding_provider,
        "embedding_model": dataset.embedding_model,
        "vector_dimension": dataset.vector_dimension,
        "retrieval_model": dataset.normalized_retrieval_model,
        "built_in_field_enabled": dataset.built_in_field_enabled,
        "enable_api": dataset.enable_api,
        "document_count": doc_count,
        "word_count": word_count,
        "external_knowledge_info": external_info,
        "can_manage": can_manage_dataset(user, dataset) if user is not None else False,
        "created_by": {
            "id": dataset.created_by_id,
            "username": dataset.created_by.username,
            "display_name": get_user_display_name(dataset.created_by),
            "avatar_url": get_user_avatar_url(dataset.created_by),
        },
        "created_at": dataset.created_at.isoformat(),
        "updated_at": dataset.updated_at.isoformat(),
    }


def serialize_process_rule(rule: KnowledgeProcessRule | None) -> dict[str, Any] | None:
    if rule is None:
        return None
    return {
        "id": str(rule.id),
        "mode": rule.mode,
        "rules": rule.rules,
        "created_at": rule.created_at.isoformat(),
    }


def serialize_document(document: KnowledgeDocument) -> dict[str, Any]:
    segment_count = document.segments.count()
    hit_count = document.segments.aggregate(total=Sum("hit_count")).get("total") or 0
    return {
        "id": str(document.id),
        "dataset_id": str(document.dataset_id),
        "position": document.position,
        "batch": document.batch,
        "name": document.name,
        "data_source_type": document.data_source_type,
        "data_source_info": document.data_source_info,
        "doc_form": document.doc_form,
        "indexing_status": document.indexing_status,
        "display_status": document.display_status,
        "word_count": document.word_count,
        "tokens": document.tokens,
        "indexing_latency": document.indexing_latency,
        "enabled": document.enabled,
        "archived": document.archived,
        "is_paused": document.is_paused,
        "error": document.error,
        "doc_metadata": document.doc_metadata,
        "segment_count": segment_count,
        "hit_count": hit_count,
        "process_rule": serialize_process_rule(document.process_rule),
        "created_by": {
            "id": document.created_by_id,
            "username": document.created_by.username,
            "display_name": get_user_display_name(document.created_by),
            "avatar_url": get_user_avatar_url(document.created_by),
        },
        "last_synced_at": document.last_synced_at.isoformat() if document.last_synced_at else None,
        "completed_at": document.completed_at.isoformat() if document.completed_at else None,
        "created_at": document.created_at.isoformat(),
        "updated_at": document.updated_at.isoformat(),
    }


def serialize_child_chunk(child: KnowledgeChildChunk) -> dict[str, Any]:
    return {
        "id": str(child.id),
        "segment_id": str(child.segment_id),
        "position": child.position,
        "content": child.content,
        "word_count": child.word_count,
        "chunk_type": child.chunk_type,
        "created_at": child.created_at.isoformat(),
        "updated_at": child.updated_at.isoformat(),
    }


def serialize_segment(segment: KnowledgeSegment, *, include_children: bool = True) -> dict[str, Any]:
    children = (
        [serialize_child_chunk(child) for child in segment.child_chunks.all()]
        if include_children
        else []
    )
    return {
        "id": str(segment.id),
        "dataset_id": str(segment.dataset_id),
        "document_id": str(segment.document_id),
        "position": segment.position,
        "content": segment.content,
        "answer": segment.answer,
        "word_count": segment.word_count,
        "tokens": segment.tokens,
        "keywords": list(segment.keywords or []),
        "enabled": segment.enabled,
        "status": segment.status,
        "hit_count": segment.hit_count,
        "error": segment.error,
        "child_chunks": children,
        "created_at": segment.created_at.isoformat(),
        "updated_at": segment.updated_at.isoformat(),
    }


def serialize_metadata_fields(dataset: KnowledgeDataset) -> dict[str, Any]:
    custom_fields = [
        {
            "id": str(field.id),
            "name": field.name,
            "field_type": field.field_type,
            "is_built_in": False,
        }
        for field in KnowledgeMetadataField.objects.filter(dataset=dataset).order_by("created_at")
    ]
    built_in = [{**item, "is_built_in": True} for item in BUILT_IN_FIELDS]
    return {
        "built_in_field_enabled": dataset.built_in_field_enabled,
        "custom_fields": custom_fields,
        "built_in_fields": built_in,
    }


def serialize_query_log(query_log: KnowledgeQueryLog) -> dict[str, Any]:
    return {
        "id": str(query_log.id),
        "content": query_log.content,
        "source": query_log.source,
        "retrieval_params": query_log.retrieval_params,
        "hit_count": query_log.hit_count,
        "latency_ms": query_log.latency_ms,
        "created_by": get_user_display_name(query_log.created_by) if query_log.created_by else "",
        "created_by_avatar_url": get_user_avatar_url(query_log.created_by),
        "created_at": query_log.created_at.isoformat(),
    }


def serialize_external_api(api: KnowledgeExternalApi) -> dict[str, Any]:
    bindings = [
        {
            "dataset_id": str(binding.dataset_id),
            "dataset_name": binding.dataset.name,
            "external_knowledge_id": binding.external_knowledge_id,
        }
        for binding in api.bindings.select_related("dataset").all()
    ]
    return {
        "id": str(api.id),
        "project_id": api.project_id,
        "name": api.name,
        "description": api.description,
        "endpoint": api.endpoint,
        "has_api_key": bool(api.api_key_encrypted),
        "bindings": bindings,
        "created_at": api.created_at.isoformat(),
        "updated_at": api.updated_at.isoformat(),
    }
