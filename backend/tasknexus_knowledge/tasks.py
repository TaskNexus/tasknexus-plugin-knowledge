from __future__ import annotations

from celery import shared_task


@shared_task(
    name="knowledge.index_document",
    acks_late=False,
    reject_on_worker_lost=False,
    ignore_result=True,
)
def index_document_task(document_id: str, skip_if_unchanged: bool = False) -> None:
    from .rag.indexing import index_document

    index_document(str(document_id), skip_if_unchanged=bool(skip_if_unchanged))


@shared_task(
    name="knowledge.reindex_segment",
    acks_late=False,
    reject_on_worker_lost=False,
    ignore_result=True,
)
def reindex_segment_task(segment_id: str) -> None:
    from .models import KnowledgeSegment
    from .rag.indexing import index_single_segment

    segment = KnowledgeSegment.objects.select_related("dataset", "document").filter(id=segment_id).first()
    if segment is not None:
        index_single_segment(segment, explicit_keywords=segment.keywords or None)


@shared_task(
    name="knowledge.reindex_dataset",
    acks_late=False,
    reject_on_worker_lost=False,
    ignore_result=True,
)
def reindex_dataset_task(dataset_id: str) -> None:
    from .rag.indexing import reindex_dataset

    reindex_dataset(str(dataset_id))
