from __future__ import annotations

import copy
import re
from typing import Any

from plugin_system.base import PluginGlobalConfigHandler
from plugin_system.crypto import decrypt_secret, encrypt_secret
from plugin_system.models import PluginGlobalConfig

PLUGIN_ID = "knowledge"
SECRET_MASK = "***"
SECRET_KEEP_SENTINEL = "__TN_SECRET_KEEP__"
VECTOR_BACKENDS = ("pg_builtin", "pgvector", "qdrant")
PROVIDER_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

DEFAULT_GLOBAL_CONFIG: dict[str, Any] = {
    "vector_store": {
        "backend": "pg_builtin",
        "qdrant_url": "",
        "qdrant_collection_prefix": "tasknexus_kb",
        "pgvector_table": "knowledge_pgvector_entries",
    },
    "embedding_providers": [],
    "rerank_providers": [],
    "default_embedding_provider": "",
    "default_embedding_model": "",
    "default_rerank_provider": "",
    "default_rerank_model": "",
    "web_crawler": {
        "block_private_networks": True,
        "allowed_hosts": [],
        "timeout_seconds": 20,
        "max_content_bytes": 5 * 1024 * 1024,
    },
    "max_upload_file_mb": 30,
}


def _clean_str(value: Any) -> str:
    return str(value or "").strip()


def _clean_int(value: Any, name: str, *, minimum: int, maximum: int, default: int) -> int:
    if value in (None, ""):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是整数。") from exc
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{name} 必须在 {minimum} 到 {maximum} 之间。")
    return parsed


def _clean_url(value: Any, name: str, *, required: bool = False) -> str:
    text = _clean_str(value).rstrip("/")
    if not text:
        if required:
            raise ValueError(f"{name} 不能为空。")
        return ""
    if not (text.startswith("http://") or text.startswith("https://")):
        raise ValueError(f"{name} 必须以 http:// 或 https:// 开头。")
    return text


def _keep_or_encrypt(raw_value: Any, existing_encrypted: Any) -> str:
    if raw_value in (SECRET_MASK, SECRET_KEEP_SENTINEL):
        return str(existing_encrypted or "")
    text = _clean_str(raw_value)
    if not text:
        return ""
    return encrypt_secret(text)


def _normalize_provider_list(
    raw_items: Any,
    existing_secrets: dict[str, Any],
    *,
    secret_prefix: str,
    label: str,
    allow_batch_size: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if raw_items in (None, ""):
        return [], {}
    if not isinstance(raw_items, list):
        raise ValueError(f"{label} 必须是数组。")
    normalized: list[dict[str, Any]] = []
    secrets_out: dict[str, str] = {}
    seen_ids: set[str] = set()
    for index, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise ValueError(f"{label} 第 {index + 1} 项必须是对象。")
        provider_id = _clean_str(item.get("id")).lower()
        if not PROVIDER_ID_PATTERN.match(provider_id):
            raise ValueError(f"{label} ID '{provider_id}' 格式非法，仅支持小写字母、数字、下划线和连字符。")
        if provider_id in seen_ids:
            raise ValueError(f"{label} ID '{provider_id}' 重复。")
        seen_ids.add(provider_id)
        name = _clean_str(item.get("name")) or provider_id
        base_url = _clean_url(item.get("base_url"), f"{name} 接口地址", required=True)
        raw_models = item.get("models")
        if isinstance(raw_models, str):
            models = [part.strip() for part in raw_models.split(",") if part.strip()]
        elif isinstance(raw_models, list):
            models = [str(part).strip() for part in raw_models if str(part).strip()]
        else:
            models = []
        if not models:
            raise ValueError(f"{label} '{name}' 至少需要配置一个模型名称。")
        timeout_seconds = _clean_int(
            item.get("timeout_seconds"),
            f"{name} 超时时间",
            minimum=5,
            maximum=180,
            default=30,
        )
        secret_key = f"{secret_prefix}:{provider_id}"
        encrypted_api_key = _keep_or_encrypt(item.get("api_key"), existing_secrets.get(secret_key))
        if encrypted_api_key:
            secrets_out[secret_key] = encrypted_api_key
        entry: dict[str, Any] = {
            "id": provider_id,
            "name": name,
            "base_url": base_url,
            "models": models,
            "timeout_seconds": timeout_seconds,
            "enabled": bool(item.get("enabled", True)),
            "has_api_key": bool(encrypted_api_key),
        }
        if allow_batch_size:
            entry["batch_size"] = _clean_int(
                item.get("batch_size"),
                f"{name} 批次大小",
                minimum=1,
                maximum=256,
                default=32,
            )
            dimension = item.get("dimensions")
            if dimension not in (None, ""):
                entry["dimensions"] = _clean_int(
                    dimension,
                    f"{name} 向量维度",
                    minimum=32,
                    maximum=8192,
                    default=1536,
                )
        normalized.append(entry)
    return normalized, secrets_out


class KnowledgeGlobalConfigHandler(PluginGlobalConfigHandler):
    plugin_id = PLUGIN_ID

    def get_default_config(self) -> dict[str, Any]:
        return copy.deepcopy(DEFAULT_GLOBAL_CONFIG)

    def normalize_config(self, value: object) -> dict[str, Any]:
        if value in (None, ""):
            return self.get_default_config()
        if not isinstance(value, dict):
            raise ValueError("知识库全局配置必须是 JSON 对象。")
        merged = self.get_default_config()
        merged.update(value)
        vector_store = dict(DEFAULT_GLOBAL_CONFIG["vector_store"])
        if isinstance(value.get("vector_store"), dict):
            vector_store.update(value["vector_store"])
        merged["vector_store"] = vector_store
        web_crawler = dict(DEFAULT_GLOBAL_CONFIG["web_crawler"])
        if isinstance(value.get("web_crawler"), dict):
            web_crawler.update(value["web_crawler"])
        merged["web_crawler"] = web_crawler
        return merged

    def serialize_with_secrets(self, config: dict, secrets: dict) -> dict:
        normalized = self.normalize_config(config)
        vector_store = dict(normalized["vector_store"])
        has_qdrant_key = bool(secrets.get("qdrant_api_key"))
        vector_store["has_qdrant_api_key"] = has_qdrant_key
        vector_store["qdrant_api_key"] = SECRET_MASK if has_qdrant_key else ""
        normalized["vector_store"] = vector_store

        embedding_providers = []
        for item in normalized.get("embedding_providers", []):
            entry = dict(item)
            has_key = bool(secrets.get(f"embedding:{entry.get('id')}"))
            entry["has_api_key"] = has_key
            entry["api_key"] = SECRET_MASK if has_key else ""
            embedding_providers.append(entry)
        normalized["embedding_providers"] = embedding_providers

        rerank_providers = []
        for item in normalized.get("rerank_providers", []):
            entry = dict(item)
            has_key = bool(secrets.get(f"rerank:{entry.get('id')}"))
            entry["has_api_key"] = has_key
            entry["api_key"] = SECRET_MASK if has_key else ""
            rerank_providers.append(entry)
        normalized["rerank_providers"] = rerank_providers
        return normalized

    def validate_and_split(
        self,
        raw_config: object,
        existing_config: dict,
        existing_secrets: dict,
    ) -> tuple[dict, dict]:
        normalized = self.normalize_config(raw_config)
        new_secrets: dict[str, str] = {}

        raw_vector = normalized["vector_store"]
        backend = _clean_str(raw_vector.get("backend") or "pg_builtin")
        if backend not in VECTOR_BACKENDS:
            raise ValueError(f"不支持的向量存储后端：{backend}。")
        qdrant_url = _clean_url(
            raw_vector.get("qdrant_url"),
            "Qdrant 服务地址",
            required=(backend == "qdrant"),
        )
        qdrant_api_key = _keep_or_encrypt(
            raw_vector.get("qdrant_api_key"),
            existing_secrets.get("qdrant_api_key"),
        )
        if qdrant_api_key:
            new_secrets["qdrant_api_key"] = qdrant_api_key

        pgvector_table = _clean_str(raw_vector.get("pgvector_table") or "knowledge_pgvector_entries")
        if not re.match(r"^[a-z_][a-z0-9_]{0,62}$", pgvector_table):
            raise ValueError("pgvector 表名仅允许小写字母、数字和下划线。")

        collection_prefix = _clean_str(raw_vector.get("qdrant_collection_prefix") or "tasknexus_kb")
        if not re.match(r"^[A-Za-z0-9_-]{1,64}$", collection_prefix):
            raise ValueError("Qdrant 集合前缀仅允许字母、数字、下划线和连字符。")

        embedding_providers, embedding_secrets = _normalize_provider_list(
            normalized.get("embedding_providers"),
            existing_secrets,
            secret_prefix="embedding",
            label="Embedding 模型源",
            allow_batch_size=True,
        )
        rerank_providers, rerank_secrets = _normalize_provider_list(
            normalized.get("rerank_providers"),
            existing_secrets,
            secret_prefix="rerank",
            label="Rerank 模型源",
            allow_batch_size=False,
        )
        new_secrets.update(embedding_secrets)
        new_secrets.update(rerank_secrets)

        raw_crawler = normalized["web_crawler"]
        allowed_hosts_raw = raw_crawler.get("allowed_hosts")
        if isinstance(allowed_hosts_raw, str):
            allowed_hosts = [part.strip().lower() for part in allowed_hosts_raw.split(",") if part.strip()]
        elif isinstance(allowed_hosts_raw, list):
            allowed_hosts = [str(part).strip().lower() for part in allowed_hosts_raw if str(part).strip()]
        else:
            allowed_hosts = []

        cleaned = {
            "vector_store": {
                "backend": backend,
                "qdrant_url": qdrant_url,
                "qdrant_collection_prefix": collection_prefix,
                "pgvector_table": pgvector_table,
                "has_qdrant_api_key": bool(qdrant_api_key),
            },
            "embedding_providers": embedding_providers,
            "rerank_providers": rerank_providers,
            "default_embedding_provider": _clean_str(normalized.get("default_embedding_provider")),
            "default_embedding_model": _clean_str(normalized.get("default_embedding_model")),
            "default_rerank_provider": _clean_str(normalized.get("default_rerank_provider")),
            "default_rerank_model": _clean_str(normalized.get("default_rerank_model")),
            "web_crawler": {
                "block_private_networks": bool(raw_crawler.get("block_private_networks", True)),
                "allowed_hosts": allowed_hosts,
                "timeout_seconds": _clean_int(
                    raw_crawler.get("timeout_seconds"),
                    "网页抓取超时时间",
                    minimum=5,
                    maximum=120,
                    default=20,
                ),
                "max_content_bytes": _clean_int(
                    raw_crawler.get("max_content_bytes"),
                    "网页最大抓取字节数",
                    minimum=64 * 1024,
                    maximum=20 * 1024 * 1024,
                    default=5 * 1024 * 1024,
                ),
            },
            "max_upload_file_mb": _clean_int(
                normalized.get("max_upload_file_mb"),
                "单文件上传上限（MB）",
                minimum=1,
                maximum=200,
                default=30,
            ),
        }
        return cleaned, new_secrets


def get_runtime_global_config(*, include_secrets: bool = False) -> dict[str, Any]:
    handler = KnowledgeGlobalConfigHandler()
    record = PluginGlobalConfig.objects.filter(plugin_id=PLUGIN_ID).first()
    if record is None:
        config = handler.get_default_config()
        secrets: dict[str, Any] = {}
    else:
        config = handler.normalize_config(record.config)
        secrets = dict(record.secrets or {})
    if not include_secrets:
        return handler.serialize_with_secrets(config, secrets)

    runtime = copy.deepcopy(config)
    qdrant_encrypted = secrets.get("qdrant_api_key")
    runtime["vector_store"]["qdrant_api_key"] = decrypt_secret(qdrant_encrypted) if qdrant_encrypted else ""
    for item in runtime.get("embedding_providers", []):
        encrypted = secrets.get(f"embedding:{item['id']}")
        item["api_key"] = decrypt_secret(encrypted) if encrypted else ""
    for item in runtime.get("rerank_providers", []):
        encrypted = secrets.get(f"rerank:{item['id']}")
        item["api_key"] = decrypt_secret(encrypted) if encrypted else ""
    return runtime


def resolve_embedding_provider(provider_id: str, model_name: str = "") -> dict[str, Any]:
    runtime = get_runtime_global_config(include_secrets=True)
    target_id = _clean_str(provider_id) or _clean_str(runtime.get("default_embedding_provider"))
    if not target_id:
        raise ValueError("尚未配置 Embedding 模型源，请先在全局设置中配置知识库引擎。")
    for item in runtime.get("embedding_providers", []):
        if item["id"] == target_id and item.get("enabled", True):
            chosen_model = _clean_str(model_name) or _clean_str(runtime.get("default_embedding_model")) or item["models"][0]
            return {**item, "model": chosen_model}
    raise ValueError(f"未找到已启用的 Embedding 模型源：{target_id}。")


def resolve_rerank_provider(provider_id: str, model_name: str = "") -> dict[str, Any]:
    runtime = get_runtime_global_config(include_secrets=True)
    target_id = _clean_str(provider_id) or _clean_str(runtime.get("default_rerank_provider"))
    if not target_id:
        raise ValueError("尚未配置 Rerank 模型源，请先在全局设置中配置知识库引擎。")
    for item in runtime.get("rerank_providers", []):
        if item["id"] == target_id and item.get("enabled", True):
            chosen_model = _clean_str(model_name) or _clean_str(runtime.get("default_rerank_model")) or item["models"][0]
            return {**item, "model": chosen_model}
    raise ValueError(f"未找到已启用的 Rerank 模型源：{target_id}。")
