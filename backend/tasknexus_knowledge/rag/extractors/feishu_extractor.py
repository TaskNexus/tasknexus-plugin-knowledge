from __future__ import annotations

from typing import Any

from plugin_system.sdk.services import get_service


def extract_from_feishu(*, project, user, document_url_or_token: str) -> dict[str, Any]:
    feishu_docs = get_service("feishu.docs")
    if not isinstance(feishu_docs, dict) or not callable(feishu_docs.get("fetch_document_content")):
        raise RuntimeError("未检测到飞书插件的文档同步服务（feishu.docs），请确认已安装并启用最新版飞书插件。")
    result = feishu_docs["fetch_document_content"](
        project=project,
        user=user,
        document_url_or_token=document_url_or_token,
    )
    title = str(result.get("title") or "").strip() or "飞书文档"
    content = str(result.get("content") or "").strip()
    if not content:
        raise ValueError("飞书文档正文为空，无法建立索引。")
    return {
        "title": title,
        "texts": [content],
        "source_meta": {
            "token": str(result.get("token") or ""),
            "obj_type": str(result.get("obj_type") or "docx"),
            "url": str(result.get("url") or document_url_or_token),
        },
    }
