from __future__ import annotations

from datetime import datetime
from typing import Any

from ..models import KnowledgeDataset, KnowledgeDocument


BUILT_IN_FIELDS = (
    {"id": "built-in", "name": "document_name", "field_type": "string"},
    {"id": "built-in", "name": "uploader", "field_type": "string"},
    {"id": "built-in", "name": "upload_date", "field_type": "time"},
    {"id": "built-in", "name": "last_update_date", "field_type": "time"},
    {"id": "built-in", "name": "source", "field_type": "string"},
)


def _to_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        return value.timestamp()
    try:
        return float(str(value).strip())
    except ValueError:
        try:
            return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None


def _effective_document_metadata(document: KnowledgeDocument, *, built_in_enabled: bool) -> dict[str, Any]:
    metadata = dict(document.doc_metadata or {})
    if built_in_enabled:
        metadata.setdefault("document_name", document.name)
        metadata.setdefault("uploader", document.created_by.username if document.created_by_id else "")
        metadata.setdefault("upload_date", document.created_at.timestamp() if document.created_at else 0.0)
        metadata.setdefault("last_update_date", document.updated_at.timestamp() if document.updated_at else 0.0)
        metadata.setdefault("source", document.data_source_type)
    return metadata


def _evaluate_condition(actual: Any, operator: str, expected: Any) -> bool:
    if operator == "empty":
        return actual in (None, "", [])
    if operator == "not empty":
        return actual not in (None, "", [])

    if operator in {"=", "≠", ">", "<", "≥", "≤", "before", "after"}:
        actual_num = _to_float(actual)
        expected_num = _to_float(expected)
        if actual_num is None or expected_num is None:
            return False
        if operator == "=":
            return actual_num == expected_num
        if operator == "≠":
            return actual_num != expected_num
        if operator in {">", "after"}:
            return actual_num > expected_num
        if operator in {"<", "before"}:
            return actual_num < expected_num
        if operator == "≥":
            return actual_num >= expected_num
        if operator == "≤":
            return actual_num <= expected_num

    actual_str = "" if actual is None else str(actual)
    expected_str = "" if expected is None else str(expected)
    if operator == "is":
        return actual_str == expected_str
    if operator == "is not":
        return actual_str != expected_str
    if operator == "contains":
        if isinstance(actual, list):
            return expected_str in [str(item) for item in actual]
        return expected_str in actual_str
    if operator == "not contains":
        if isinstance(actual, list):
            return expected_str not in [str(item) for item in actual]
        return expected_str not in actual_str
    if operator == "start with":
        return actual_str.startswith(expected_str)
    if operator == "end with":
        return actual_str.endswith(expected_str)
    if operator == "in":
        items = [str(item) for item in expected] if isinstance(expected, list) else [expected_str]
        return actual_str in items
    if operator == "not in":
        items = [str(item) for item in expected] if isinstance(expected, list) else [expected_str]
        return actual_str not in items
    return False


def filter_document_ids_by_metadata(
    dataset: KnowledgeDataset,
    metadata_conditions: dict[str, Any] | None,
) -> list[str] | None:
    if not metadata_conditions or not isinstance(metadata_conditions, dict):
        return None
    conditions = metadata_conditions.get("conditions")
    if not isinstance(conditions, list) or not conditions:
        return None

    logical_operator = str(metadata_conditions.get("logical_operator") or "and").lower()
    documents = list(
        KnowledgeDocument.objects.select_related("created_by").filter(
            dataset=dataset,
            enabled=True,
            archived=False,
            indexing_status=KnowledgeDocument.STATUS_COMPLETED,
        )
    )
    matched_ids: list[str] = []
    for document in documents:
        metadata = _effective_document_metadata(document, built_in_enabled=dataset.built_in_field_enabled)
        outcomes = [
            _evaluate_condition(
                metadata.get(str(condition.get("name") or "")),
                str(condition.get("comparison_operator") or "is"),
                condition.get("value"),
            )
            for condition in conditions
            if isinstance(condition, dict) and condition.get("name")
        ]
        if not outcomes:
            matched_ids.append(str(document.id))
            continue
        passed = all(outcomes) if logical_operator == "and" else any(outcomes)
        if passed:
            matched_ids.append(str(document.id))
    return matched_ids
