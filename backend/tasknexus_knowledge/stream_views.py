from __future__ import annotations

import json
from typing import Any

from asgiref.sync import sync_to_async
from django.http import HttpResponse, JsonResponse

from .models import KnowledgeDataset, KnowledgeDocument, KnowledgeMcpLease, KnowledgeQueryLog
from .rag.retrieval import retrieve_datasets
from .services import verify_mcp_lease


JSONRPC_PARSE_ERROR = -32700
JSONRPC_INVALID_REQUEST = -32600
JSONRPC_METHOD_NOT_FOUND = -32601
JSONRPC_INVALID_PARAMS = -32602
JSONRPC_INTERNAL_ERROR = -32603
PROTOCOL_VERSION = "2024-11-05"
DEFAULT_SEARCH_TOP_K = 3
DEFAULT_SEARCH_MAX_CHARS = 1200
MAX_SEARCH_MAX_CHARS = 6000
MIN_SEARCH_MAX_CHARS = 200

TOOLS_DEFINITION = [
    {
        "name": "knowledge_list_bound",
        "description": "List the knowledge bases bound to the current AI Agent session.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "knowledge_search",
        "description": "Search the bound knowledge bases for relevant segments and citations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text."},
                "dataset_id": {"type": "string", "description": "Optional bound dataset UUID to restrict search."},
                "top_k": {"type": "integer", "description": "Maximum chunks to return (1-20, default 3)."},
                "score_threshold": {"type": "number", "description": "Optional minimum relevance score (0-1)."},
                "max_chars": {"type": "integer", "description": "Optional maximum characters per chunk content (200-6000, default 1200)."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "knowledge_read_document",
        "description": "Read full segments of a document belonging to one of the bound knowledge bases.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "document_id": {"type": "string"},
                "offset": {"type": "integer"},
                "limit": {"type": "integer"},
            },
            "required": ["document_id"],
            "additionalProperties": False,
        },
    },
]


def _extract_bearer(request) -> str:
    header = str(request.headers.get("Authorization") or "").strip()
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return ""


def _compact_search_record(record: dict[str, Any], max_chars: int) -> dict[str, Any]:
    raw_content = str(record.get("content") or "")
    truncated = len(raw_content) > max_chars
    content = (
        f"{raw_content[:max_chars]}...（已截断，完整内容请调用 knowledge_read_document）"
        if truncated
        else raw_content
    )
    compact: dict[str, Any] = {
        "document_id": str(record.get("document_id") or ""),
        "document_name": str(record.get("document_name") or ""),
        "position": record.get("position"),
        "score": round(float(record.get("score") or 0.0), 4),
        "content": content,
    }
    answer = str(record.get("answer") or "").strip()
    if answer:
        compact["answer"] = answer[:max_chars]
    if truncated:
        compact["truncated"] = True
    return compact


def _execute_tool(lease: KnowledgeMcpLease, tool_name: str, arguments: dict[str, Any]) -> Any:
    bound_ids = [str(item) for item in (lease.dataset_ids or [])]
    if tool_name == "knowledge_list_bound":
        datasets = KnowledgeDataset.objects.filter(id__in=bound_ids)
        return {
            "datasets": [
                {
                    "id": str(dataset.id),
                    "name": dataset.name,
                    "description": dataset.description,
                    "doc_form": dataset.doc_form,
                }
                for dataset in datasets
            ]
        }

    if tool_name == "knowledge_search":
        query = str(arguments.get("query") or "").strip()
        if not query:
            raise ValueError("query 不能为空。")
        requested_dataset = str(arguments.get("dataset_id") or "").strip()
        if requested_dataset:
            if requested_dataset not in bound_ids:
                raise PermissionError("目标知识库不在当前会话授权范围内。")
            target_ids = [requested_dataset]
        else:
            target_ids = bound_ids
        top_k = max(1, min(20, int(arguments.get("top_k") or DEFAULT_SEARCH_TOP_K)))
        max_chars = max(
            MIN_SEARCH_MAX_CHARS,
            min(MAX_SEARCH_MAX_CHARS, int(arguments.get("max_chars") or DEFAULT_SEARCH_MAX_CHARS)),
        )
        raw_threshold = arguments.get("score_threshold")
        score_threshold = float(raw_threshold) if raw_threshold not in (None, "") else None
        records = retrieve_datasets(
            user=lease.user,
            dataset_ids=target_ids,
            query=query,
            top_k=top_k,
            score_threshold=score_threshold,
            source=KnowledgeQueryLog.SOURCE_MCP,
        )
        return {
            "query": query,
            "records": [_compact_search_record(item, max_chars) for item in records],
        }

    if tool_name == "knowledge_read_document":
        document_id = str(arguments.get("document_id") or "").strip()
        if not document_id:
            raise ValueError("document_id 不能为空。")
        document = KnowledgeDocument.objects.filter(id=document_id, dataset_id__in=bound_ids).first()
        if document is None:
            raise PermissionError("文档不存在或不在当前会话授权范围内。")
        offset = max(0, int(arguments.get("offset") or 0))
        limit = max(1, min(50, int(arguments.get("limit") or 20)))
        segments = list(document.segments.filter(enabled=True).order_by("position")[offset : offset + limit])
        return {
            "document_id": str(document.id),
            "name": document.name,
            "segments": [
                {
                    "position": segment.position,
                    "content": segment.content,
                    "answer": segment.answer,
                }
                for segment in segments
            ],
        }

    raise LookupError(f"未知的工具名称：{tool_name}")


def _dispatch_rpc_sync(lease: KnowledgeMcpLease, payload: dict[str, Any]) -> tuple[dict[str, Any] | None, bool]:
    request_id = payload.get("id")
    method = str(payload.get("method") or "")
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}

    if method == "notifications/initialized":
        return None, True
    if method == "ping":
        return {"jsonrpc": "2.0", "id": request_id, "result": {}}, False
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "tasknexus-knowledge", "version": "0.1.0"},
            },
        }, False
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {"tools": TOOLS_DEFINITION},
        }, False
    if method == "tools/call":
        tool_name = str(params.get("name") or "")
        arguments = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        try:
            data = _execute_tool(lease, tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [
                        {"type": "text", "text": json.dumps(data, ensure_ascii=False, separators=(",", ":"))},
                    ],
                    "isError": False,
                },
            }, False
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                },
            }, False

    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": JSONRPC_METHOD_NOT_FOUND, "message": f"不支持的方法：{method}"},
    }, False


async def knowledge_mcp_stream_view(request, lease_id: str):
    if request.method != "POST":
        return JsonResponse({"detail": "请使用 POST 提交 JSON-RPC 2.0 请求。"}, status=405)
    raw_token = _extract_bearer(request)
    if not raw_token:
        return JsonResponse({"detail": "缺少 Bearer 令牌。"}, status=401)
    lease = await sync_to_async(verify_mcp_lease)(lease_id, raw_token)
    if lease is None:
        return JsonResponse({"detail": "知识库 MCP 租约无效、已过期或已吊销。"}, status=403)
    try:
        payload = json.loads(request.body.decode("utf-8") if request.body else "{}")
    except (UnicodeDecodeError, ValueError) as exc:
        return JsonResponse(
            {"jsonrpc": "2.0", "id": None, "error": {"code": JSONRPC_PARSE_ERROR, "message": str(exc)}},
            status=400,
        )
    if not isinstance(payload, dict):
        return JsonResponse(
            {"jsonrpc": "2.0", "id": None, "error": {"code": JSONRPC_INVALID_REQUEST, "message": "请求体必须是 JSON 对象。"}},
            status=400,
        )
    body, notification_only = await sync_to_async(_dispatch_rpc_sync)(lease, payload)
    if notification_only:
        return HttpResponse(status=204)
    return JsonResponse(body, status=200)


knowledge_mcp_stream_view.csrf_exempt = True
