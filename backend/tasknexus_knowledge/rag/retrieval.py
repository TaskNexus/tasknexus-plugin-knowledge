from __future__ import annotations

import time
from typing import Any

from django.db.models import F
import httpx
from plugin_system.crypto import decrypt_secret

from ..models import (
    KnowledgeChildChunk,
    KnowledgeDataset,
    KnowledgeExternalBinding,
    KnowledgeQueryLog,
    KnowledgeSegment,
)
from ..permissions import filter_accessible_datasets, require_dataset_view
from .embeddings import OpenAICompatibleEmbeddingClient
from .keyword_store import search_by_bm25
from .metadata_filter import filter_document_ids_by_metadata
from .reranker import rerank_by_model, rerank_by_weights
from .vector_store import get_vector_store


def _retrieve_external_dataset(
    dataset: KnowledgeDataset,
    query: str,
    *,
    top_k: int,
    score_threshold: float | None,
    metadata_conditions: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    binding = KnowledgeExternalBinding.objects.select_related("external_api").filter(dataset=dataset).first()
    if binding is None:
        raise ValueError("外部知识库尚未绑定外部 API 配置。")
    api = binding.external_api
    endpoint = api.endpoint.rstrip("/")
    retrieval_url = endpoint if endpoint.endswith("/retrieval") else f"{endpoint}/retrieval"
    headers = {"Content-Type": "application/json"}
    if api.api_key_encrypted:
        headers["Authorization"] = f"Bearer {decrypt_secret(api.api_key_encrypted)}"

    payload: dict[str, Any] = {
        "knowledge_id": binding.external_knowledge_id,
        "query": query,
        "retrieval_setting": {
            "top_k": max(1, int(top_k)),
            "score_threshold": float(score_threshold or 0.0),
        },
    }
    if metadata_conditions:
        payload["metadata_condition"] = metadata_conditions

    try:
        with httpx.Client(timeout=20) as client:
            response = client.post(retrieval_url, headers=headers, json=payload)
    except Exception as exc:
        raise RuntimeError(f"请求外部知识库接口失败：{exc}") from exc
    if response.status_code >= 400:
        raise RuntimeError(f"外部知识库返回异常（HTTP {response.status_code}）：{response.text[:300]}")

    body = response.json()
    records = body.get("records") or []
    results: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        score = float(record.get("score") or 0.0)
        if score_threshold is not None and score < float(score_threshold):
            continue
        results.append(
            {
                "dataset_id": str(dataset.id),
                "dataset_name": dataset.name,
                "document_id": "",
                "document_name": str(record.get("title") or f"外部文档 #{index}"),
                "segment_id": "",
                "position": index,
                "content": str(record.get("content") or ""),
                "answer": "",
                "score": round(score, 6),
                "keywords": [],
                "child_chunks": [],
                "metadata": record.get("metadata") if isinstance(record.get("metadata"), dict) else {},
            }
        )
    return results[: max(1, int(top_k))]


def _hydrate_and_aggregate_hits(
    dataset: KnowledgeDataset,
    raw_hits: list[dict[str, Any]],
    *,
    top_k: int,
    increment_hit_count: bool,
) -> list[dict[str, Any]]:
    if not raw_hits:
        return []

    node_ids = [str(hit["index_node_id"]) for hit in raw_hits if hit.get("index_node_id")]
    child_by_node = {
        child.index_node_id: child
        for child in KnowledgeChildChunk.objects.select_related("segment", "document").filter(
            dataset=dataset,
            index_node_id__in=node_ids,
            segment__enabled=True,
            document__enabled=True,
            document__archived=False,
        )
    }

    segment_ids_needed: set[str] = set()
    for hit in raw_hits:
        child = child_by_node.get(str(hit.get("index_node_id") or ""))
        if child is not None:
            segment_ids_needed.add(str(child.segment_id))
        elif hit.get("segment_id"):
            segment_ids_needed.add(str(hit["segment_id"]))

    segments_by_id = {
        str(segment.id): segment
        for segment in KnowledgeSegment.objects.select_related("document").filter(
            id__in=list(segment_ids_needed),
            dataset=dataset,
            enabled=True,
            document__enabled=True,
            document__archived=False,
        )
    }

    aggregated: dict[str, dict[str, Any]] = {}
    for hit in raw_hits:
        node_id = str(hit.get("index_node_id") or "")
        score = float(hit.get("score") or 0.0)
        child = child_by_node.get(node_id)
        if child is not None:
            seg_key = str(child.segment_id)
            segment = segments_by_id.get(seg_key)
            if segment is None:
                continue
            bucket = aggregated.setdefault(
                seg_key,
                {
                    "segment": segment,
                    "score": score,
                    "child_chunks": [],
                },
            )
            if score > bucket["score"]:
                bucket["score"] = score
            bucket["child_chunks"].append(
                {
                    "id": str(child.id),
                    "position": child.position,
                    "content": child.content,
                    "score": round(score, 6),
                }
            )
        else:
            seg_key = str(hit.get("segment_id") or "")
            segment = segments_by_id.get(seg_key)
            if segment is None:
                continue
            bucket = aggregated.setdefault(
                seg_key,
                {
                    "segment": segment,
                    "score": score,
                    "child_chunks": [],
                },
            )
            if score > bucket["score"]:
                bucket["score"] = score

    ordered_buckets = sorted(aggregated.values(), key=lambda item: item["score"], reverse=True)[: max(1, int(top_k))]
    if increment_hit_count and ordered_buckets:
        hit_segment_ids = [bucket["segment"].id for bucket in ordered_buckets]
        KnowledgeSegment.objects.filter(id__in=hit_segment_ids).update(hit_count=F("hit_count") + 1)

    records: list[dict[str, Any]] = []
    for bucket in ordered_buckets:
        segment: KnowledgeSegment = bucket["segment"]
        child_list = sorted(bucket["child_chunks"], key=lambda item: item["score"], reverse=True)
        records.append(
            {
                "dataset_id": str(dataset.id),
                "dataset_name": dataset.name,
                "document_id": str(segment.document_id),
                "document_name": segment.document.name,
                "segment_id": str(segment.id),
                "position": segment.position,
                "content": segment.content,
                "answer": segment.answer,
                "score": round(float(bucket["score"]), 6),
                "keywords": list(segment.keywords or []),
                "word_count": segment.word_count,
                "hit_count": segment.hit_count + (1 if increment_hit_count else 0),
                "child_chunks": child_list,
                "metadata": dict(segment.document.doc_metadata or {}),
            }
        )
    return records


def retrieve_dataset(
    *,
    dataset: KnowledgeDataset,
    query: str,
    user=None,
    retrieval_model_override: dict[str, Any] | None = None,
    metadata_conditions: dict[str, Any] | None = None,
    source: str = KnowledgeQueryLog.SOURCE_HIT_TESTING,
    record_query_log: bool = True,
    increment_hit_count: bool = True,
) -> list[dict[str, Any]]:
    started = time.monotonic()
    cleaned_query = str(query or "").strip()
    if not cleaned_query:
        raise ValueError("检索查询词不能为空。")
    if user is not None:
        require_dataset_view(user, dataset)

    effective_model = dict(dataset.normalized_retrieval_model)
    if isinstance(retrieval_model_override, dict):
        for key, value in retrieval_model_override.items():
            if value is not None:
                effective_model[key] = value

    top_k = max(1, min(50, int(effective_model.get("top_k") or 4)))
    threshold_enabled = bool(effective_model.get("score_threshold_enabled"))
    score_threshold = float(effective_model.get("score_threshold") or 0.0) if threshold_enabled else None

    if dataset.provider == KnowledgeDataset.PROVIDER_EXTERNAL:
        records = _retrieve_external_dataset(
            dataset,
            cleaned_query,
            top_k=top_k,
            score_threshold=score_threshold,
            metadata_conditions=metadata_conditions,
        )
    else:
        document_ids_filter = filter_document_ids_by_metadata(dataset, metadata_conditions)
        if document_ids_filter is not None and not document_ids_filter:
            records = []
        else:
            search_method = str(effective_model.get("search_method") or "hybrid_search")
            if dataset.indexing_technique == KnowledgeDataset.TECHNIQUE_ECONOMY:
                search_method = "keyword_search"

            candidate_k = max(top_k * 3, 12) if search_method == "hybrid_search" else top_k
            vector_hits: list[dict[str, Any]] = []
            keyword_hits: list[dict[str, Any]] = []

            if search_method in {"semantic_search", "hybrid_search"}:
                embedding_client = OpenAICompatibleEmbeddingClient.from_provider(
                    dataset.embedding_provider,
                    dataset.embedding_model,
                )
                query_vector = embedding_client.embed_query(cleaned_query)
                vector_store = get_vector_store()
                raw_vector_hits = vector_store.search_by_vector(
                    str(dataset.id),
                    query_vector,
                    top_k=candidate_k,
                    score_threshold=None if search_method == "hybrid_search" else score_threshold,
                    document_ids_filter=document_ids_filter,
                )
                vector_hits = [
                    {
                        "index_node_id": hit.index_node_id,
                        "document_id": hit.document_id,
                        "segment_id": hit.segment_id,
                        "content": hit.content,
                        "score": hit.score,
                    }
                    for hit in raw_vector_hits
                ]

            if search_method in {"full_text_search", "keyword_search", "hybrid_search"}:
                keyword_hits = search_by_bm25(
                    str(dataset.id),
                    cleaned_query,
                    top_k=candidate_k,
                    score_threshold=None if search_method == "hybrid_search" else score_threshold,
                    document_ids_filter=document_ids_filter,
                )

            reranking_enable = bool(effective_model.get("reranking_enable"))
            reranking_mode = str(effective_model.get("reranking_mode") or "weighted_score")
            reranking_model = effective_model.get("reranking_model") or {}
            rerank_provider = str(reranking_model.get("reranking_provider_name") or "").strip()
            rerank_model_name = str(reranking_model.get("reranking_model_name") or "").strip()

            if search_method == "hybrid_search":
                if reranking_enable and reranking_mode == "reranking_model" and rerank_provider:
                    merged_hits = rerank_by_model(
                        cleaned_query,
                        [*vector_hits, *keyword_hits],
                        provider_id=rerank_provider,
                        model_name=rerank_model_name,
                        top_k=top_k * 2,
                        score_threshold=score_threshold,
                    )
                else:
                    weights = effective_model.get("weights") or {}
                    merged_hits = rerank_by_weights(
                        vector_hits,
                        keyword_hits,
                        vector_weight=float(weights.get("vector_weight", 0.7)),
                        keyword_weight=float(weights.get("keyword_weight", 0.3)),
                        top_k=top_k * 2,
                        score_threshold=score_threshold,
                    )
            else:
                merged_hits = vector_hits if search_method == "semantic_search" else keyword_hits
                if reranking_enable and rerank_provider and merged_hits:
                    merged_hits = rerank_by_model(
                        cleaned_query,
                        merged_hits,
                        provider_id=rerank_provider,
                        model_name=rerank_model_name,
                        top_k=top_k * 2,
                        score_threshold=score_threshold,
                    )

            records = _hydrate_and_aggregate_hits(
                dataset,
                merged_hits,
                top_k=top_k,
                increment_hit_count=increment_hit_count,
            )

    if record_query_log:
        latency_ms = int((time.monotonic() - started) * 1000)
        KnowledgeQueryLog.objects.create(
            dataset=dataset,
            content=cleaned_query,
            source=source,
            retrieval_params={
                "search_method": effective_model.get("search_method"),
                "top_k": top_k,
                "score_threshold_enabled": threshold_enabled,
                "score_threshold": score_threshold,
            },
            hit_count=len(records),
            latency_ms=latency_ms,
            created_by=user if getattr(user, "is_authenticated", False) else None,
        )
    return records


def retrieve_datasets(
    *,
    user,
    dataset_ids: list[str],
    query: str,
    top_k: int = 5,
    score_threshold: float | None = None,
    retrieval_model_override: dict[str, Any] | None = None,
    metadata_conditions: dict[str, Any] | None = None,
    source: str = KnowledgeQueryLog.SOURCE_MCP,
) -> list[dict[str, Any]]:
    if not dataset_ids:
        return []
    datasets = list(filter_accessible_datasets(user).filter(id__in=dataset_ids))
    all_records: list[dict[str, Any]] = []
    override = dict(retrieval_model_override or {})
    if top_k:
        override["top_k"] = max(1, int(top_k))
    if score_threshold is not None:
        override["score_threshold_enabled"] = True
        override["score_threshold"] = float(score_threshold)

    for dataset in datasets:
        records = retrieve_dataset(
            dataset=dataset,
            query=query,
            user=user,
            retrieval_model_override=override,
            metadata_conditions=metadata_conditions,
            source=source,
        )
        all_records.extend(records)

    all_records.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)
    return all_records[: max(1, int(top_k))]


def format_records_for_prompt(records: list[dict[str, Any]]) -> str:
    if not records:
        return ""
    lines = ["以下是来自 TaskNexus 知识库的参考片段（回答时请优先基于这些事实并注明来源编号）："]
    for index, record in enumerate(records, start=1):
        title = f"[{index}] 《{record.get('dataset_name', '')} / {record.get('document_name', '')}》（相关度 {float(record.get('score') or 0.0):.2f}）"
        body = str(record.get("content") or "").strip()
        answer = str(record.get("answer") or "").strip()
        if answer:
            body = f"问：{body}\n答：{answer}"
        lines.append(f"{title}\n{body}")
    return "\n\n".join(lines)
