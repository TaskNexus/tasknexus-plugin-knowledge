from __future__ import annotations

from datetime import timedelta
import hashlib
import os
import secrets
from typing import Any
import uuid

from django.utils import timezone

from .models import KnowledgeDataset, KnowledgeMcpLease, KnowledgeQueryLog
from .permissions import filter_accessible_datasets
from .rag.retrieval import format_records_for_prompt, retrieve_datasets


DEFAULT_INTERNAL_STREAM_URL = "http://websocket:8001"
LEASE_TOKEN_PREFIX = "tnkbl_"


def _internal_stream_url() -> str:
    configured = str(
        os.environ.get("TASKNEXUS_INTERNAL_STREAM_URL")
        or os.environ.get("TASKNEXUS_INTERNAL_WEBSOCKET_URL")
        or ""
    ).strip().rstrip("/")
    return configured or DEFAULT_INTERNAL_STREAM_URL


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def list_accessible_datasets_brief(user, *, project_id: int | None = None, include_shared: bool = True) -> list[dict[str, Any]]:
    datasets = filter_accessible_datasets(user, project_id=project_id, include_shared=include_shared).order_by("-updated_at")
    return [
        {
            "id": str(dataset.id),
            "project_id": dataset.project_id,
            "name": dataset.name,
            "description": dataset.description,
            "provider": dataset.provider,
            "indexing_technique": dataset.indexing_technique,
            "doc_form": dataset.doc_form,
            "is_shared": dataset.is_shared,
            "document_count": dataset.documents.filter(archived=False).count(),
        }
        for dataset in datasets
    ]


def retrieve_for_service(
    *,
    user,
    dataset_ids: list[str],
    query: str,
    top_k: int = 5,
    score_threshold: float | None = None,
    metadata_conditions: dict[str, Any] | None = None,
    source: str = KnowledgeQueryLog.SOURCE_AI_CHAT,
) -> dict[str, Any]:
    records = retrieve_datasets(
        user=user,
        dataset_ids=[str(item) for item in dataset_ids if str(item).strip()],
        query=query,
        top_k=top_k,
        score_threshold=score_threshold,
        metadata_conditions=metadata_conditions,
        source=source,
    )
    return {
        "query": query,
        "records": records,
        "context_text": format_records_for_prompt(records),
    }


def create_mcp_lease(
    *,
    user,
    project_id: int,
    dataset_ids: list[str],
    ttl_seconds: int = 3600,
) -> dict[str, Any]:
    accessible = list(
        filter_accessible_datasets(user, project_id=project_id, include_shared=True).filter(
            id__in=[str(item) for item in dataset_ids if str(item).strip()]
        )
    )
    if not accessible:
        raise ValueError("未找到当前用户有权限访问的目标知识库。")

    lease_id = uuid.uuid4().hex
    raw_token = f"{LEASE_TOKEN_PREFIX}{secrets.token_urlsafe(32)}"
    expires_at = timezone.now() + timedelta(seconds=max(60, int(ttl_seconds or 3600)))
    bound_ids = [str(dataset.id) for dataset in accessible]
    KnowledgeMcpLease.objects.create(
        lease_id=lease_id,
        token_hash=_hash_token(raw_token),
        project_id=int(project_id),
        user=user,
        dataset_ids=bound_ids,
        expires_at=expires_at,
    )
    endpoint = f"{_internal_stream_url()}/api/stream/knowledge/mcp/{lease_id}/"
    return {
        "lease_id": lease_id,
        "token": raw_token,
        "endpoint": endpoint,
        "dataset_ids": bound_ids,
        "dataset_names": [dataset.name for dataset in accessible],
        "expires_at": expires_at.isoformat(),
    }


def verify_mcp_lease(lease_id: str, raw_token: str) -> KnowledgeMcpLease | None:
    if not lease_id or not raw_token:
        return None
    lease = (
        KnowledgeMcpLease.objects.select_related("user")
        .filter(
            lease_id=lease_id,
            token_hash=_hash_token(raw_token),
            revoked=False,
            expires_at__gt=timezone.now(),
        )
        .first()
    )
    return lease


def revoke_mcp_lease(lease_id: str) -> bool:
    if not lease_id:
        return False
    updated = KnowledgeMcpLease.objects.filter(lease_id=str(lease_id)).update(revoked=True)
    return bool(updated)


def get_retrieval_service() -> dict[str, Any]:
    return {
        "list_accessible_datasets": list_accessible_datasets_brief,
        "retrieve": retrieve_for_service,
        "format_context_for_prompt": format_records_for_prompt,
    }


def get_mcp_lease_service() -> dict[str, Any]:
    return {
        "create_lease": create_mcp_lease,
        "revoke_lease": revoke_mcp_lease,
    }


def cleanup_knowledge_run(payload: dict[str, Any]) -> None:
    lease_id = str(payload.get("lease_id") or "").strip()
    if lease_id:
        revoke_mcp_lease(lease_id)


class KnowledgeAiContextProvider:
    def list_project_resources(self, user, project_id: int) -> list[dict[str, Any]]:
        return list_accessible_datasets_brief(user, project_id=project_id, include_shared=True)

    def prepare_run(
        self,
        *,
        user,
        project_id: int,
        prompt: str,
        agent_meta: dict[str, Any],
        config: dict[str, Any],
        timeout_seconds: int,
    ) -> dict[str, Any]:
        raw_ids = config.get("dataset_ids")
        if not isinstance(raw_ids, list):
            return {}
        dataset_ids = list(dict.fromkeys(str(item).strip() for item in raw_ids if str(item).strip()))
        if not dataset_ids:
            return {}
        retrieval_mode = str(config.get("retrieval_mode") or "auto").strip()
        if retrieval_mode not in {"auto", "mcp", "inject"}:
            retrieval_mode = "auto"
        use_mcp = retrieval_mode == "mcp" or (
            retrieval_mode == "auto" and bool(agent_meta.get("supports_dynamic_mcp"))
        )
        if use_mcp:
            lease = create_mcp_lease(
                user=user,
                project_id=project_id,
                dataset_ids=dataset_ids,
                ttl_seconds=int(timeout_seconds) + 600,
            )
            return {
                "mcp_servers": [
                    {
                        "name": "tasknexus-knowledge",
                        "transport": "http",
                        "url": lease["endpoint"],
                        "headers": {"Authorization": f"Bearer {lease['token']}"},
                    }
                ],
                "cleanup_handlers": [
                    {
                        "handler": "knowledge",
                        "payload": {"lease_id": lease["lease_id"]},
                    }
                ],
                "meta": {
                    "knowledge_mcp_lease_id": lease["lease_id"],
                    "knowledge_dataset_ids": lease["dataset_ids"],
                },
            }
        top_k = int(config.get("top_k") or 5)
        retrieval_result = retrieve_for_service(
            user=user,
            dataset_ids=dataset_ids,
            query=prompt,
            top_k=max(1, min(top_k, 20)),
            source=KnowledgeQueryLog.SOURCE_AI_CHAT,
        )
        records = retrieval_result.get("records") or []
        if not records:
            return {}
        context_text = str(retrieval_result.get("context_text") or "").strip()
        return {
            "prompt_prefix": f"{context_text}\n\n---\n用户问题：" if context_text else "",
            "citations": [
                {
                    "dataset_id": item.get("dataset_id", ""),
                    "dataset_name": item.get("dataset_name", ""),
                    "document_id": item.get("document_id", ""),
                    "document_name": item.get("document_name", ""),
                    "segment_id": item.get("segment_id", ""),
                    "position": item.get("position", 0),
                    "score": item.get("score", 0.0),
                    "content": str(item.get("content") or "")[:400],
                }
                for item in records
            ],
            "meta": {
                "knowledge_dataset_ids": dataset_ids,
            },
        }


def get_ai_context_provider() -> KnowledgeAiContextProvider:
    return KnowledgeAiContextProvider()
