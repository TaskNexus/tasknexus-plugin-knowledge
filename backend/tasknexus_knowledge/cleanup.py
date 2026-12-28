from __future__ import annotations

from datetime import timedelta

from django.db import transaction
from django.db.models import Q

from plugin_system.base import PluginCleanupProvider, PluginCleanupResult
from time_utils.utils import now

from .models import KnowledgeMcpLease, KnowledgeQueryLog


def _iter_chunks(items: list, chunk_size: int):
    step = max(1, chunk_size)
    for start in range(0, len(items), step):
        yield items[start : start + step]


def preview_query_logs(
    retention_days: int,
    keep_min: int,
    max_items: int,
) -> PluginCleanupResult:
    cutoff = now() - timedelta(days=retention_days)
    candidate_ids = list(
        KnowledgeQueryLog.objects.filter(created_at__lt=cutoff)
        .order_by("created_at", "id")
        .values_list("id", flat=True)[:max_items]
    )
    return PluginCleanupResult(deleted_count=len(candidate_ids))


def execute_query_logs(
    retention_days: int,
    keep_min: int,
    batch_size: int,
    max_items: int,
) -> PluginCleanupResult:
    cutoff = now() - timedelta(days=retention_days)
    candidate_ids = list(
        KnowledgeQueryLog.objects.filter(created_at__lt=cutoff)
        .order_by("created_at", "id")
        .values_list("id", flat=True)[:max_items]
    )
    deleted_count = 0
    for chunk in _iter_chunks(candidate_ids, batch_size):
        with transaction.atomic():
            KnowledgeQueryLog.objects.filter(id__in=chunk).delete()
        deleted_count += len(chunk)
    return PluginCleanupResult(deleted_count=deleted_count)


def _expired_mcp_lease_queryset(retention_days: int):
    cutoff = now() - timedelta(days=retention_days)
    return KnowledgeMcpLease.objects.filter(
        Q(expires_at__lt=cutoff) | Q(revoked=True, created_at__lt=cutoff)
    )


def preview_expired_mcp_leases(
    retention_days: int,
    keep_min: int,
    max_items: int,
) -> PluginCleanupResult:
    candidate_ids = list(
        _expired_mcp_lease_queryset(retention_days)
        .order_by("created_at", "id")
        .values_list("id", flat=True)[:max_items]
    )
    return PluginCleanupResult(deleted_count=len(candidate_ids))


def execute_expired_mcp_leases(
    retention_days: int,
    keep_min: int,
    batch_size: int,
    max_items: int,
) -> PluginCleanupResult:
    candidate_ids = list(
        _expired_mcp_lease_queryset(retention_days)
        .order_by("created_at", "id")
        .values_list("id", flat=True)[:max_items]
    )
    deleted_count = 0
    for chunk in _iter_chunks(candidate_ids, batch_size):
        with transaction.atomic():
            KnowledgeMcpLease.objects.filter(id__in=chunk).delete()
        deleted_count += len(chunk)
    return PluginCleanupResult(deleted_count=deleted_count)


def build_knowledge_cleanup_providers() -> list[PluginCleanupProvider]:
    return [
        PluginCleanupProvider(
            key="query_logs",
            name_zh="知识库检索与召回日志",
            name_en="Knowledge Retrieval Query Logs",
            description_zh="清理超过保留天数的召回测试、AI 对话与 MCP 检索日志记录。",
            description_en="Delete historical hit-testing, AI chat, and MCP retrieval query logs past retention.",
            preview=preview_query_logs,
            execute=execute_query_logs,
            default_enabled=True,
            default_retention_days=90,
            min_retention_days=7,
            max_retention_days=3650,
            guard_note_zh="仅清理历史查询日志，不影响知识库文档、分段与向量索引。",
            guard_note_en="Only deletes historical query logs; documents, segments, and vectors remain untouched.",
        ),
        PluginCleanupProvider(
            key="expired_mcp_leases",
            name_zh="过期知识库 MCP 临时租约",
            name_en="Expired Knowledge MCP Leases",
            description_zh="清理已过期或已吊销且超过宽限天数的知识库 MCP 临时访问令牌记录。",
            description_en="Delete expired or revoked temporary Knowledge MCP lease records past grace period.",
            preview=preview_expired_mcp_leases,
            execute=execute_expired_mcp_leases,
            default_enabled=True,
            default_retention_days=7,
            min_retention_days=1,
            max_retention_days=365,
            guard_note_zh="仍在有效期内的未吊销租约绝不会被清理。",
            guard_note_en="Active unexpired MCP leases are never deleted.",
        ),
    ]
