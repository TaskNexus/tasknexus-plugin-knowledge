from __future__ import annotations

import time
from typing import Any
import uuid

from django.db import transaction
from django.utils import timezone
from projects.models import Project

from ..models import (
    KnowledgeChildChunk,
    KnowledgeDataset,
    KnowledgeDocument,
    KnowledgeKeywordIndex,
    KnowledgeProcessRule,
    KnowledgeSegment,
)
from .cleaner import clean_text
from .embeddings import OpenAICompatibleEmbeddingClient
from .extractors import (
    extract_from_feishu,
    extract_from_file,
    extract_from_gitlab,
    extract_from_web_url,
)
from .keyword_store import delete_document_keywords, index_segment_keywords
from .splitter import compute_text_hash, estimate_token_count, normalize_process_rule, split_into_chunks
from .storage import resolve_stored_file
from .vector_store import VectorRecord, get_vector_store


def _extract_document_raw(document: KnowledgeDocument) -> tuple[list[str], list[tuple[str, str]], dict[str, Any]]:
    source_type = document.data_source_type
    source_info = dict(document.data_source_info or {})

    if source_type == KnowledgeDocument.SOURCE_UPLOAD_FILE:
        relative_path = str(source_info.get("relative_path") or "")
        file_path = resolve_stored_file(relative_path)
        extracted = extract_from_file(file_path, doc_form=document.doc_form)
        return extracted["texts"], extracted["qa_pairs"], source_info

    if source_type == KnowledgeDocument.SOURCE_MANUAL_TEXT:
        raw_text = str(source_info.get("text") or "")
        raw_qa = source_info.get("qa_pairs") or []
        qa_pairs = [
            (str(item.get("question") or ""), str(item.get("answer") or ""))
            for item in raw_qa
            if isinstance(item, dict) and str(item.get("question") or "").strip()
        ]
        return ([raw_text] if raw_text.strip() else []), qa_pairs, source_info

    if source_type == KnowledgeDocument.SOURCE_FEISHU_DOC:
        project = Project.objects.filter(id=document.dataset.project_id).first()
        extracted = extract_from_feishu(
            project=project,
            user=document.created_by,
            document_url_or_token=str(source_info.get("url_or_token") or source_info.get("url") or ""),
        )
        updated_info = {**source_info, **extracted["source_meta"]}
        return extracted["texts"], [], updated_info

    if source_type == KnowledgeDocument.SOURCE_GITLAB_REPO:
        project = Project.objects.filter(id=document.dataset.project_id).first()
        extracted = extract_from_gitlab(
            project=project,
            repository_id=source_info.get("repository_id", ""),
            file_path=str(source_info.get("file_path") or ""),
            ref=str(source_info.get("ref") or ""),
        )
        updated_info = {**source_info, **extracted["source_meta"]}
        return extracted["texts"], [], updated_info

    if source_type == KnowledgeDocument.SOURCE_WEB_CRAWL:
        extracted = extract_from_web_url(str(source_info.get("url") or ""))
        updated_info = {**source_info, **extracted["source_meta"]}
        return extracted["texts"], [], updated_info

    raise ValueError(f"不支持的数据源类型：{source_type}。")


def preview_chunking(
    *,
    doc_form: str,
    process_rule: dict[str, Any] | None,
    file_relative_path: str = "",
    raw_text: str = "",
    qa_pairs: list[dict[str, Any]] | None = None,
    preview_limit: int = 20,
) -> dict[str, Any]:
    normalized_rule = normalize_process_rule(process_rule, doc_form=doc_form)
    parsed_qa: list[tuple[str, str]] = []
    if file_relative_path:
        extracted = extract_from_file(resolve_stored_file(file_relative_path), doc_form=doc_form)
        raw_texts = extracted["texts"]
        parsed_qa = extracted["qa_pairs"]
    else:
        raw_texts = [raw_text] if raw_text.strip() else []
        parsed_qa = [
            (str(item.get("question") or ""), str(item.get("answer") or ""))
            for item in (qa_pairs or [])
            if isinstance(item, dict) and str(item.get("question") or "").strip()
        ]

    cleaned_texts = [clean_text(text, normalized_rule) for text in raw_texts if text.strip()]
    all_chunks = split_into_chunks(
        cleaned_texts,
        doc_form=doc_form,
        process_rule=normalized_rule,
        qa_pairs=parsed_qa,
    )
    total_tokens = sum(chunk["tokens"] for chunk in all_chunks)
    total_words = sum(chunk["word_count"] for chunk in all_chunks)
    preview_items = all_chunks[: max(1, min(50, int(preview_limit or 20)))]
    return {
        "total_segments": len(all_chunks),
        "total_words": total_words,
        "total_tokens": total_tokens,
        "preview": preview_items,
    }


def _check_not_paused(document_id: str) -> None:
    is_paused = KnowledgeDocument.objects.filter(id=document_id).values_list("is_paused", flat=True).first()
    if is_paused:
        KnowledgeDocument.objects.filter(id=document_id).update(indexing_status=KnowledgeDocument.STATUS_PAUSED)
        raise InterruptedError("文档索引已暂停。")


def index_document(document_id: str, *, skip_if_unchanged: bool = False) -> KnowledgeDocument:
    started_monotonic = time.monotonic()
    document = KnowledgeDocument.objects.select_related("dataset", "process_rule", "created_by").get(id=document_id)
    dataset = document.dataset

    if document.is_paused:
        document.indexing_status = KnowledgeDocument.STATUS_PAUSED
        document.save(update_fields=["indexing_status", "updated_at"])
        return document

    try:
        document.indexing_status = KnowledgeDocument.STATUS_PARSING
        document.processing_started_at = timezone.now()
        document.error = ""
        document.save(update_fields=["indexing_status", "processing_started_at", "error", "updated_at"])

        raw_texts, qa_pairs, updated_source_info = _extract_document_raw(document)
        joined_raw = "\n".join(raw_texts) + "\n".join(f"{q}\n{a}" for q, a in qa_pairs)
        new_hash = compute_text_hash(joined_raw)
        if (
            skip_if_unchanged
            and document.content_hash
            and document.content_hash == new_hash
            and document.indexing_status != KnowledgeDocument.STATUS_ERROR
        ):
            document.indexing_status = KnowledgeDocument.STATUS_COMPLETED
            document.last_synced_at = timezone.now()
            document.data_source_info = updated_source_info
            document.save(update_fields=["indexing_status", "last_synced_at", "data_source_info", "updated_at"])
            return document

        document.parsing_completed_at = timezone.now()
        document.data_source_info = updated_source_info
        document.content_hash = new_hash
        document.indexing_status = KnowledgeDocument.STATUS_CLEANING
        document.save(
            update_fields=[
                "parsing_completed_at",
                "data_source_info",
                "content_hash",
                "indexing_status",
                "updated_at",
            ]
        )
        _check_not_paused(str(document.id))

        raw_rule = (
            {"mode": document.process_rule.mode, "rules": document.process_rule.rules}
            if document.process_rule is not None
            else None
        )
        normalized_rule = normalize_process_rule(raw_rule, doc_form=document.doc_form)
        cleaned_texts = [clean_text(text, normalized_rule) for text in raw_texts if text.strip()]
        cleaned_qa = [
            (clean_text(question, normalized_rule), clean_text(answer, normalized_rule))
            for question, answer in qa_pairs
        ]

        document.cleaning_completed_at = timezone.now()
        document.indexing_status = KnowledgeDocument.STATUS_SPLITTING
        document.save(update_fields=["cleaning_completed_at", "indexing_status", "updated_at"])
        _check_not_paused(str(document.id))

        chunks = split_into_chunks(
            cleaned_texts,
            doc_form=document.doc_form,
            process_rule=normalized_rule,
            qa_pairs=cleaned_qa,
        )
        if not chunks:
            raise ValueError("文档切分结果为空，请检查文件内容或分段配置。")

        vector_store = get_vector_store()
        vector_store.delete_by_document_id(str(dataset.id), str(document.id))
        delete_document_keywords(str(dataset.id), str(document.id))

        created_segments: list[KnowledgeSegment] = []
        created_children: list[KnowledgeChildChunk] = []
        with transaction.atomic():
            KnowledgeChildChunk.objects.filter(document=document).delete()
            KnowledgeSegment.objects.filter(document=document).delete()

            for chunk in chunks:
                segment = KnowledgeSegment.objects.create(
                    dataset=dataset,
                    document=document,
                    position=chunk["position"],
                    content=chunk["content"],
                    answer=chunk["answer"],
                    word_count=chunk["word_count"],
                    tokens=chunk["tokens"],
                    index_node_id=chunk["index_node_id"],
                    index_node_hash=chunk["index_node_hash"],
                    enabled=True,
                    status=KnowledgeSegment.STATUS_INDEXING,
                    created_by=document.created_by,
                )
                created_segments.append(segment)
                for child in chunk["child_chunks"]:
                    child_obj = KnowledgeChildChunk.objects.create(
                        dataset=dataset,
                        document=document,
                        segment=segment,
                        position=child["position"],
                        content=child["content"],
                        word_count=child["word_count"],
                        index_node_id=child["index_node_id"],
                        index_node_hash=child["index_node_hash"],
                        chunk_type=KnowledgeChildChunk.TYPE_AUTOMATIC,
                        created_by=document.created_by,
                    )
                    created_children.append(child_obj)

        document.splitting_completed_at = timezone.now()
        document.indexing_status = KnowledgeDocument.STATUS_INDEXING
        document.save(update_fields=["splitting_completed_at", "indexing_status", "updated_at"])
        _check_not_paused(str(document.id))

        for segment in created_segments:
            keywords = index_segment_keywords(segment)
            segment.keywords = keywords

        if dataset.indexing_technique == KnowledgeDataset.TECHNIQUE_HIGH_QUALITY:
            embedding_client = OpenAICompatibleEmbeddingClient.from_provider(
                dataset.embedding_provider,
                dataset.embedding_model,
            )
            if document.doc_form == KnowledgeDataset.DOC_FORM_HIERARCHICAL and created_children:
                texts_to_embed = [child.content for child in created_children]
                vectors = embedding_client.embed_documents(texts_to_embed)
                vector_records = [
                    VectorRecord(
                        index_node_id=child.index_node_id,
                        document_id=str(document.id),
                        segment_id=str(child.segment_id),
                        content=child.content,
                        vector=vector,
                    )
                    for child, vector in zip(created_children, vectors)
                ]
            else:
                texts_to_embed = [segment.content for segment in created_segments]
                vectors = embedding_client.embed_documents(texts_to_embed)
                vector_records = [
                    VectorRecord(
                        index_node_id=segment.index_node_id,
                        document_id=str(document.id),
                        segment_id=str(segment.id),
                        content=segment.content,
                        vector=vector,
                    )
                    for segment, vector in zip(created_segments, vectors)
                ]

            if vectors and dataset.vector_dimension != len(vectors[0]):
                dataset.vector_dimension = len(vectors[0])
                dataset.save(update_fields=["vector_dimension", "updated_at"])
            vector_store.upsert_vectors(str(dataset.id), vector_records)

        for segment in created_segments:
            segment.status = KnowledgeSegment.STATUS_COMPLETED
        KnowledgeSegment.objects.bulk_update(created_segments, ["keywords", "status"])

        now_ts = timezone.now()
        document.word_count = sum(segment.word_count for segment in created_segments)
        document.tokens = sum(segment.tokens for segment in created_segments)
        document.indexing_latency = round(time.monotonic() - started_monotonic, 3)
        document.indexing_status = KnowledgeDocument.STATUS_COMPLETED
        document.completed_at = now_ts
        document.last_synced_at = now_ts
        document.error = ""
        document.save(
            update_fields=[
                "word_count",
                "tokens",
                "indexing_latency",
                "indexing_status",
                "completed_at",
                "last_synced_at",
                "error",
                "updated_at",
            ]
        )
        return document
    except InterruptedError:
        return KnowledgeDocument.objects.get(id=document_id)
    except Exception as exc:
        KnowledgeDocument.objects.filter(id=document_id).update(
            indexing_status=KnowledgeDocument.STATUS_ERROR,
            error=str(exc)[:2000],
            updated_at=timezone.now(),
        )
        KnowledgeSegment.objects.filter(document_id=document_id, status=KnowledgeSegment.STATUS_INDEXING).update(
            status=KnowledgeSegment.STATUS_ERROR,
            error=str(exc)[:1000],
        )
        raise


def index_single_segment(segment: KnowledgeSegment, *, explicit_keywords: list[str] | None = None) -> KnowledgeSegment:
    dataset = segment.dataset
    vector_store = get_vector_store()

    existing_children = list(segment.child_chunks.all())
    stale_node_ids = [segment.index_node_id, *[child.index_node_id for child in existing_children]]
    vector_store.delete_by_node_ids(str(dataset.id), [node_id for node_id in stale_node_ids if node_id])

    if not segment.enabled or not segment.document.enabled or segment.document.archived:
        KnowledgeKeywordIndex.objects.filter(segment=segment).delete()
        return segment

    keywords = index_segment_keywords(segment, explicit_keywords=explicit_keywords)
    segment.keywords = keywords

    if dataset.indexing_technique == KnowledgeDataset.TECHNIQUE_HIGH_QUALITY:
        embedding_client = OpenAICompatibleEmbeddingClient.from_provider(
            dataset.embedding_provider,
            dataset.embedding_model,
        )
        if segment.document.doc_form == KnowledgeDataset.DOC_FORM_HIERARCHICAL and existing_children:
            vectors = embedding_client.embed_documents([child.content for child in existing_children])
            records = [
                VectorRecord(
                    index_node_id=child.index_node_id,
                    document_id=str(segment.document_id),
                    segment_id=str(segment.id),
                    content=child.content,
                    vector=vector,
                )
                for child, vector in zip(existing_children, vectors)
            ]
        else:
            vectors = embedding_client.embed_documents([segment.content])
            records = [
                VectorRecord(
                    index_node_id=segment.index_node_id,
                    document_id=str(segment.document_id),
                    segment_id=str(segment.id),
                    content=segment.content,
                    vector=vectors[0],
                )
            ]
        vector_store.upsert_vectors(str(dataset.id), records)

    segment.status = KnowledgeSegment.STATUS_COMPLETED
    segment.error = ""
    segment.save(update_fields=["keywords", "status", "error", "updated_at"])
    _refresh_document_stats(segment.document)
    return segment


def remove_segment_from_index(segment: KnowledgeSegment) -> None:
    dataset_id = str(segment.dataset_id)
    vector_store = get_vector_store()
    child_node_ids = list(segment.child_chunks.values_list("index_node_id", flat=True))
    node_ids = [node_id for node_id in [segment.index_node_id, *child_node_ids] if node_id]
    if node_ids:
        vector_store.delete_by_node_ids(dataset_id, node_ids)
    KnowledgeKeywordIndex.objects.filter(segment=segment).delete()


def remove_document_from_index(document: KnowledgeDocument) -> None:
    vector_store = get_vector_store()
    vector_store.delete_by_document_id(str(document.dataset_id), str(document.id))
    delete_document_keywords(str(document.dataset_id), str(document.id))


def reindex_dataset(dataset_id: str) -> int:
    dataset = KnowledgeDataset.objects.get(id=dataset_id)
    vector_store = get_vector_store()
    vector_store.delete_dataset(str(dataset.id))

    documents = list(
        KnowledgeDocument.objects.filter(
            dataset=dataset,
            enabled=True,
            archived=False,
            indexing_status=KnowledgeDocument.STATUS_COMPLETED,
        )
    )
    reindexed_count = 0
    for document in documents:
        segments = list(document.segments.filter(enabled=True).prefetch_related("child_chunks"))
        for segment in segments:
            index_single_segment(segment, explicit_keywords=segment.keywords or None)
        reindexed_count += 1
    return reindexed_count


def create_segment_record(
    *,
    document: KnowledgeDocument,
    user,
    content: str,
    answer: str = "",
    keywords: list[str] | None = None,
) -> KnowledgeSegment:
    cleaned_content = str(content or "").strip()
    if not cleaned_content:
        raise ValueError("分段内容不能为空。")
    last_position = (
        KnowledgeSegment.objects.filter(document=document).order_by("-position").values_list("position", flat=True).first()
        or 0
    )
    segment = KnowledgeSegment.objects.create(
        dataset=document.dataset,
        document=document,
        position=last_position + 1,
        content=cleaned_content,
        answer=str(answer or "").strip(),
        word_count=len(cleaned_content) + len(str(answer or "").strip()),
        tokens=estimate_token_count(f"{cleaned_content}\n{answer}".strip()),
        keywords=keywords or [],
        index_node_id=str(uuid.uuid4()),
        index_node_hash=compute_text_hash(cleaned_content),
        enabled=True,
        status=KnowledgeSegment.STATUS_INDEXING,
        created_by=user,
    )
    if document.doc_form == KnowledgeDataset.DOC_FORM_HIERARCHICAL:
        raw_rule = (
            {"mode": document.process_rule.mode, "rules": document.process_rule.rules}
            if document.process_rule is not None
            else None
        )
        normalized_rule = normalize_process_rule(raw_rule, doc_form=document.doc_form)
        chunk_tree = split_into_chunks([cleaned_content], doc_form=document.doc_form, process_rule=normalized_rule)
        children_data = chunk_tree[0]["child_chunks"] if chunk_tree else []
        for child in children_data:
            KnowledgeChildChunk.objects.create(
                dataset=document.dataset,
                document=document,
                segment=segment,
                position=child["position"],
                content=child["content"],
                word_count=child["word_count"],
                index_node_id=child["index_node_id"],
                index_node_hash=child["index_node_hash"],
                chunk_type=KnowledgeChildChunk.TYPE_AUTOMATIC,
                created_by=user,
            )
    return index_single_segment(segment, explicit_keywords=keywords)


def _refresh_document_stats(document: KnowledgeDocument) -> None:
    segments = list(document.segments.all())
    document.word_count = sum(segment.word_count for segment in segments)
    document.tokens = sum(segment.tokens for segment in segments)
    document.save(update_fields=["word_count", "tokens", "updated_at"])
