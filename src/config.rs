use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use axum::{
    Json,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use regex::Regex;
use serde_json::{Map, Value, json};
use sqlx::Row;

use crate::KnowledgePluginState;
use crate::auth::{PLUGIN_ID, PluginError, verify_internal_token};

pub const SECRET_MASK: &str = "***";
pub const SECRET_KEEP_SENTINEL: &str = "__TN_SECRET_KEEP__";
pub const VECTOR_BACKENDS: &[&str] = &["pg_builtin", "pgvector", "qdrant"];

#[derive(Debug, Clone)]
pub struct VectorStoreRuntimeConfig {
    pub backend: String,
    pub qdrant_url: String,
    pub qdrant_api_key: String,
    pub qdrant_collection_prefix: String,
    pub pgvector_table: String,
}

#[derive(Debug, Clone)]
pub struct EmbeddingProviderRuntimeConfig {
    pub id: String,
    pub name: String,
    pub base_url: String,
    pub api_key: String,
    pub models: Vec<String>,
    pub batch_size: usize,
    pub timeout_seconds: u64,
    pub dimensions: Option<i32>,
}

#[derive(Debug, Clone)]
pub struct RerankProviderRuntimeConfig {
    pub id: String,
    pub name: String,
    pub base_url: String,
    pub api_key: String,
    pub models: Vec<String>,
    pub timeout_seconds: u64,
}

#[derive(Debug, Clone)]
pub struct WebCrawlerRuntimeConfig {
    pub block_private_networks: bool,
    pub allowed_hosts: Vec<String>,
    pub timeout_seconds: u64,
    pub max_content_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct RuntimeGlobalConfig {
    pub vector_store: VectorStoreRuntimeConfig,
    pub embedding_providers: Vec<EmbeddingProviderRuntimeConfig>,
    pub rerank_providers: Vec<RerankProviderRuntimeConfig>,
    pub default_embedding_provider: String,
    pub default_embedding_model: String,
    pub default_rerank_provider: String,
    pub default_rerank_model: String,
    pub web_crawler: WebCrawlerRuntimeConfig,
    pub max_upload_file_mb: u64,
}

impl RuntimeGlobalConfig {
    pub fn resolve_embedding_provider(
        &self,
        provider_id: &str,
        model_name: &str,
    ) -> Result<(EmbeddingProviderRuntimeConfig, String), String> {
        let target_id = if !provider_id.trim().is_empty() {
            provider_id.trim()
        } else {
            self.default_embedding_provider.trim()
        };
        if target_id.is_empty() {
            return Err("尚未配置 Embedding 模型源，请先在全局设置中配置知识库引擎。".to_string());
        }
        let provider = self
            .embedding_providers
            .iter()
            .find(|item| item.id == target_id)
            .ok_or_else(|| format!("未找到已启用的 Embedding 模型源：{target_id}。"))?;
        let chosen_model = if !model_name.trim().is_empty() {
            model_name.trim().to_string()
        } else if !self.default_embedding_model.trim().is_empty() {
            self.default_embedding_model.trim().to_string()
        } else {
            provider
                .models
                .first()
                .cloned()
                .ok_or_else(|| format!("Embedding 模型源 '{target_id}' 未配置可用模型。"))?
        };
        Ok((provider.clone(), chosen_model))
    }

    pub fn resolve_rerank_provider(
        &self,
        provider_id: &str,
        model_name: &str,
    ) -> Result<(RerankProviderRuntimeConfig, String), String> {
        let target_id = if !provider_id.trim().is_empty() {
            provider_id.trim()
        } else {
            self.default_rerank_provider.trim()
        };
        if target_id.is_empty() {
            return Err("尚未配置 Rerank 模型源，请先在全局设置中配置知识库引擎。".to_string());
        }
        let provider = self
            .rerank_providers
            .iter()
            .find(|item| item.id == target_id)
            .ok_or_else(|| format!("未找到已启用的 Rerank 模型源：{target_id}。"))?;
        let chosen_model = if !model_name.trim().is_empty() {
            model_name.trim().to_string()
        } else if !self.default_rerank_model.trim().is_empty() {
            self.default_rerank_model.trim().to_string()
        } else {
            provider
                .models
                .first()
                .cloned()
                .ok_or_else(|| format!("Rerank 模型源 '{target_id}' 未配置可用模型。"))?
        };
        Ok((provider.clone(), chosen_model))
    }
}

pub fn default_global_config() -> Value {
    json!({
        "vector_store": {
            "backend": "pg_builtin",
            "qdrant_url": "",
            "qdrant_collection_prefix": "tasknexus_kb",
            "pgvector_table": "knowledge_pgvector_entries"
        },
        "embedding_providers": [],
        "rerank_providers": [],
        "default_embedding_provider": "",
        "default_embedding_model": "",
        "default_rerank_provider": "",
        "default_rerank_model": "",
        "web_crawler": {
            "block_private_networks": true,
            "allowed_hosts": [],
            "timeout_seconds": 20,
            "max_content_bytes": 5 * 1024 * 1024
        },
        "max_upload_file_mb": 30
    })
}

pub fn normalize_global_config(raw_value: &Value) -> Result<Value, String> {
    if raw_value.is_null() || raw_value.as_str().is_some_and(|text| text.is_empty()) {
        return Ok(default_global_config());
    }
    let Some(incoming) = raw_value.as_object() else {
        return Err("知识库全局配置必须是 JSON 对象。".to_string());
    };
    let mut merged = default_global_config()
        .as_object()
        .cloned()
        .unwrap_or_default();
    for (key, value) in incoming {
        merged.insert(key.clone(), value.clone());
    }

    let mut vector_store = default_global_config()["vector_store"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    if let Some(incoming_vector) = incoming.get("vector_store").and_then(Value::as_object) {
        for (key, value) in incoming_vector {
            vector_store.insert(key.clone(), value.clone());
        }
    }
    merged.insert("vector_store".to_string(), Value::Object(vector_store));

    let mut web_crawler = default_global_config()["web_crawler"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    if let Some(incoming_crawler) = incoming.get("web_crawler").and_then(Value::as_object) {
        for (key, value) in incoming_crawler {
            web_crawler.insert(key.clone(), value.clone());
        }
    }
    merged.insert("web_crawler".to_string(), Value::Object(web_crawler));

    Ok(Value::Object(merged))
}

fn secret_is_non_empty(secrets: &Value, key: &str) -> bool {
    secrets
        .get(key)
        .and_then(Value::as_str)
        .is_some_and(|text| !text.trim().is_empty())
}

pub fn serialize_global_config_with_secrets(
    raw_config: &Value,
    secrets: &Value,
) -> Result<Value, String> {
    let mut normalized = normalize_global_config(raw_config)?;
    let has_qdrant_key = secret_is_non_empty(secrets, "qdrant_api_key");
    if let Some(vector_store) = normalized
        .get_mut("vector_store")
        .and_then(Value::as_object_mut)
    {
        vector_store.insert("has_qdrant_api_key".to_string(), json!(has_qdrant_key));
        vector_store.insert(
            "qdrant_api_key".to_string(),
            json!(if has_qdrant_key { SECRET_MASK } else { "" }),
        );
    }

    if let Some(embedding_providers) = normalized
        .get_mut("embedding_providers")
        .and_then(Value::as_array_mut)
    {
        for provider in embedding_providers.iter_mut() {
            if let Some(entry) = provider.as_object_mut() {
                let provider_id = entry
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let secret_key = format!("embedding:{provider_id}");
                let has_key = secret_is_non_empty(secrets, &secret_key);
                entry.insert("has_api_key".to_string(), json!(has_key));
                entry.insert(
                    "api_key".to_string(),
                    json!(if has_key { SECRET_MASK } else { "" }),
                );
            }
        }
    }

    if let Some(rerank_providers) = normalized
        .get_mut("rerank_providers")
        .and_then(Value::as_array_mut)
    {
        for provider in rerank_providers.iter_mut() {
            if let Some(entry) = provider.as_object_mut() {
                let provider_id = entry
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let secret_key = format!("rerank:{provider_id}");
                let has_key = secret_is_non_empty(secrets, &secret_key);
                entry.insert("has_api_key".to_string(), json!(has_key));
                entry.insert(
                    "api_key".to_string(),
                    json!(if has_key { SECRET_MASK } else { "" }),
                );
            }
        }
    }

    if let Some(root) = normalized.as_object_mut() {
        root.remove("api_key");
        root.remove("rerank_api_key");
        root.remove("qdrant_api_key");
        if secret_is_non_empty(secrets, "api_key") {
            root.insert("has_api_key".to_string(), json!(true));
            root.insert("api_key".to_string(), json!(SECRET_MASK));
        }
        if secret_is_non_empty(secrets, "rerank_api_key") {
            root.insert("has_rerank_api_key".to_string(), json!(true));
            root.insert("rerank_api_key".to_string(), json!(SECRET_MASK));
        }
    }

    Ok(normalized)
}

fn clean_string_value(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.trim().to_string(),
        Some(other) => other.to_string().trim().to_string(),
    }
}

fn clean_integer_value(
    value: Option<&Value>,
    field_name: &str,
    minimum: i64,
    maximum: i64,
    default_value: i64,
) -> Result<i64, String> {
    let parsed = match value {
        None | Some(Value::Null) => return Ok(default_value),
        Some(Value::String(text)) if text.trim().is_empty() => return Ok(default_value),
        Some(Value::Number(number)) => number
            .as_i64()
            .ok_or_else(|| format!("{field_name} 必须是整数。"))?,
        Some(Value::String(text)) => text
            .trim()
            .parse::<i64>()
            .map_err(|_| format!("{field_name} 必须是整数。"))?,
        Some(_) => return Err(format!("{field_name} 必须是整数。")),
    };
    if parsed < minimum || parsed > maximum {
        return Err(format!("{field_name} 必须在 {minimum} 到 {maximum} 之间。"));
    }
    Ok(parsed)
}

fn clean_http_url(value: Option<&Value>, field_name: &str, required: bool) -> Result<String, String> {
    let text = clean_string_value(value)
        .trim_end_matches('/')
        .to_string();
    if text.is_empty() {
        if required {
            return Err(format!("{field_name} 不能为空。"));
        }
        return Ok(String::new());
    }
    if !(text.starts_with("http://") || text.starts_with("https://")) {
        return Err(format!("{field_name} 必须以 http:// 或 https:// 开头。"));
    }
    Ok(text)
}

pub fn is_fernet_ciphertext(value: &str) -> bool {
    value.trim().starts_with("gAAAAA")
}

pub async fn encrypt_secret_text(
    http_client: &reqwest::Client,
    host_url: &str,
    plaintext: &str,
) -> Result<String, PluginError> {
    if plaintext.is_empty() {
        return Ok(String::new());
    }
    let trimmed_host = host_url.trim().trim_end_matches('/');
    if trimmed_host.is_empty() {
        return Err(PluginError::internal("未配置宿主加密服务地址。"));
    }
    let url = format!("{trimmed_host}/_internal/host/crypto/encrypt");
    let response = http_client
        .post(&url)
        .timeout(Duration::from_secs(5))
        .json(&json!({ "plaintext": plaintext }))
        .send()
        .await
        .map_err(|error| PluginError::bad_gateway(format!("调用宿主加密服务失败：{error}")))?;
    if !response.status().is_success() {
        return Err(PluginError::bad_gateway(format!(
            "宿主加密服务返回状态码：{}",
            response.status()
        )));
    }
    let body: Value = response
        .json()
        .await
        .map_err(|error| PluginError::bad_gateway(format!("解析宿主加密结果失败：{error}")))?;
    body.get("ciphertext")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| PluginError::bad_gateway("宿主加密结果缺少 ciphertext。"))
}

pub async fn decrypt_secret_text(
    http_client: &reqwest::Client,
    host_url: &str,
    ciphertext: &str,
) -> Result<String, PluginError> {
    let trimmed = ciphertext.trim();
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    if !is_fernet_ciphertext(trimmed) {
        return Ok(trimmed.to_string());
    }
    let trimmed_host = host_url.trim().trim_end_matches('/');
    if trimmed_host.is_empty() {
        return Err(PluginError::internal("未配置宿主解密服务地址，无法解密密钥。"));
    }
    let url = format!("{trimmed_host}/_internal/host/crypto/decrypt");
    let response = http_client
        .post(&url)
        .timeout(Duration::from_secs(5))
        .json(&json!({ "ciphertext": trimmed }))
        .send()
        .await
        .map_err(|error| PluginError::bad_gateway(format!("调用宿主解密服务失败：{error}")))?;
    if !response.status().is_success() {
        return Err(PluginError::bad_gateway(format!(
            "宿主解密服务返回状态码：{}",
            response.status()
        )));
    }
    let body: Value = response
        .json()
        .await
        .map_err(|error| PluginError::bad_gateway(format!("解析宿主解密结果失败：{error}")))?;
    body.get("plaintext")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| PluginError::bad_gateway("宿主解密结果缺少 plaintext。"))
}

pub async fn decrypt_secret_map_via_host(
    http_client: &reqwest::Client,
    host_url: &str,
    raw_secrets: &Value,
) -> Result<Value, PluginError> {
    let Some(object) = raw_secrets.as_object() else {
        return Ok(json!({}));
    };
    let mut output = Map::new();
    for (key, value) in object {
        if let Some(raw_text) = value.as_str() {
            if is_fernet_ciphertext(raw_text) {
                let plaintext = decrypt_secret_text(http_client, host_url, raw_text).await?;
                output.insert(key.clone(), Value::String(plaintext));
            } else {
                output.insert(key.clone(), Value::String(raw_text.to_string()));
            }
        } else {
            output.insert(key.clone(), value.clone());
        }
    }
    Ok(Value::Object(output))
}

async fn resolve_secret_for_storage(
    http_client: &reqwest::Client,
    host_url: &str,
    raw_value: Option<&Value>,
    existing_raw_value: Option<&str>,
    existing_fallback_value: Option<&str>,
) -> Result<String, String> {
    let incoming_text = clean_string_value(raw_value);
    if incoming_text == SECRET_MASK || incoming_text == SECRET_KEEP_SENTINEL {
        if let Some(existing_raw) = existing_raw_value.filter(|text| !text.trim().is_empty()) {
            if is_fernet_ciphertext(existing_raw) {
                return Ok(existing_raw.trim().to_string());
            }
            if !host_url.trim().is_empty() {
                return encrypt_secret_text(http_client, host_url, existing_raw.trim())
                    .await
                    .map_err(|error| error.message);
            }
            return Ok(existing_raw.trim().to_string());
        }
        if let Some(existing_fallback) = existing_fallback_value.filter(|text| !text.trim().is_empty())
        {
            if is_fernet_ciphertext(existing_fallback) {
                return Ok(existing_fallback.trim().to_string());
            }
            if !host_url.trim().is_empty() {
                return encrypt_secret_text(http_client, host_url, existing_fallback.trim())
                    .await
                    .map_err(|error| error.message);
            }
            return Ok(existing_fallback.trim().to_string());
        }
        return Ok(String::new());
    }
    if incoming_text.is_empty() {
        return Ok(String::new());
    }
    if is_fernet_ciphertext(&incoming_text) {
        return Ok(incoming_text);
    }
    if !host_url.trim().is_empty() {
        return encrypt_secret_text(http_client, host_url, &incoming_text)
            .await
            .map_err(|error| error.message);
    }
    Ok(incoming_text)
}

async fn normalize_provider_list(
    http_client: &reqwest::Client,
    host_url: &str,
    raw_items: Option<&Value>,
    existing_raw_secrets: &Value,
    existing_secrets: &Value,
    secret_prefix: &str,
    label: &str,
    allow_batch_size: bool,
) -> Result<(Vec<Value>, Map<String, Value>), String> {
    let items = match raw_items {
        None | Some(Value::Null) => return Ok((Vec::new(), Map::new())),
        Some(Value::String(text)) if text.trim().is_empty() => return Ok((Vec::new(), Map::new())),
        Some(Value::Array(list)) => list,
        Some(_) => return Err(format!("{label} 必须是数组。")),
    };

    let provider_id_regex =
        Regex::new(r"^[a-z0-9][a-z0-9_-]{0,63}$").map_err(|error| error.to_string())?;
    let mut normalized_items = Vec::new();
    let mut secrets_out = Map::new();
    let mut seen_ids = HashSet::new();

    for (index, item) in items.iter().enumerate() {
        let Some(object) = item.as_object() else {
            return Err(format!("{label} 第 {} 项必须是对象。", index + 1));
        };
        let provider_id = clean_string_value(object.get("id")).to_ascii_lowercase();
        if !provider_id_regex.is_match(&provider_id) {
            return Err(format!(
                "{label} ID '{provider_id}' 格式非法，仅支持小写字母、数字、下划线和连字符。"
            ));
        }
        if !seen_ids.insert(provider_id.clone()) {
            return Err(format!("{label} ID '{provider_id}' 重复。"));
        }
        let name = {
            let candidate = clean_string_value(object.get("name"));
            if candidate.is_empty() {
                provider_id.clone()
            } else {
                candidate
            }
        };
        let base_url = clean_http_url(object.get("base_url"), &format!("{name} 接口地址"), true)?;
        let models: Vec<String> = match object.get("models") {
            Some(Value::String(text)) => text
                .split(',')
                .map(str::trim)
                .filter(|part| !part.is_empty())
                .map(str::to_string)
                .collect(),
            Some(Value::Array(list)) => list
                .iter()
                .map(|part| clean_string_value(Some(part)))
                .filter(|part| !part.is_empty())
                .collect(),
            _ => Vec::new(),
        };
        if models.is_empty() {
            return Err(format!("{label} '{name}' 至少需要配置一个模型名称。"));
        }
        let timeout_seconds = clean_integer_value(
            object.get("timeout_seconds"),
            &format!("{name} 超时时间"),
            5,
            180,
            30,
        )?;

        let secret_key = format!("{secret_prefix}:{provider_id}");
        let raw_secret_field = if secret_prefix == "rerank" {
            object.get("api_key").or_else(|| object.get("rerank_api_key"))
        } else {
            object.get("api_key")
        };
        let stored_api_key = resolve_secret_for_storage(
            http_client,
            host_url,
            raw_secret_field,
            existing_raw_secrets.get(&secret_key).and_then(Value::as_str),
            existing_secrets.get(&secret_key).and_then(Value::as_str),
        )
        .await?;
        let has_api_key = !stored_api_key.is_empty();
        if has_api_key {
            secrets_out.insert(secret_key, Value::String(stored_api_key));
        }

        let mut entry = Map::new();
        entry.insert("id".to_string(), json!(provider_id));
        entry.insert("name".to_string(), json!(name));
        entry.insert("base_url".to_string(), json!(base_url));
        entry.insert("models".to_string(), json!(models));
        entry.insert("timeout_seconds".to_string(), json!(timeout_seconds));
        entry.insert(
            "enabled".to_string(),
            json!(object.get("enabled").and_then(Value::as_bool).unwrap_or(true)),
        );
        entry.insert("has_api_key".to_string(), json!(has_api_key));

        if allow_batch_size {
            let batch_size = clean_integer_value(
                object.get("batch_size"),
                &format!("{name} 批次大小"),
                1,
                256,
                32,
            )?;
            entry.insert("batch_size".to_string(), json!(batch_size));
            if let Some(dimension_value) = object.get("dimensions") {
                let is_blank = dimension_value.is_null()
                    || dimension_value
                        .as_str()
                        .is_some_and(|text| text.trim().is_empty());
                if !is_blank {
                    let dimensions = clean_integer_value(
                        Some(dimension_value),
                        &format!("{name} 向量维度"),
                        32,
                        8192,
                        1536,
                    )?;
                    entry.insert("dimensions".to_string(), json!(dimensions));
                }
            }
        }
        normalized_items.push(Value::Object(entry));
    }

    Ok((normalized_items, secrets_out))
}

pub async fn validate_and_split_global_config(
    http_client: &reqwest::Client,
    host_url: &str,
    raw_config: &Value,
    existing_raw_secrets: &Value,
    existing_secrets: &Value,
) -> Result<(Value, Value, Vec<String>), String> {
    let normalized = normalize_global_config(raw_config)?;
    let mut new_secrets = Map::new();

    let raw_vector = normalized
        .get("vector_store")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let backend = {
        let candidate = clean_string_value(raw_vector.get("backend"));
        if candidate.is_empty() {
            "pg_builtin".to_string()
        } else {
            candidate
        }
    };
    if !VECTOR_BACKENDS.contains(&backend.as_str()) {
        return Err(format!("不支持的向量存储后端：{backend}。"));
    }
    let qdrant_url = clean_http_url(
        raw_vector.get("qdrant_url"),
        "Qdrant 服务地址",
        backend == "qdrant",
    )?;
    let raw_qdrant_key = raw_vector
        .get("qdrant_api_key")
        .or_else(|| raw_config.get("qdrant_api_key"));
    let stored_qdrant_key = resolve_secret_for_storage(
        http_client,
        host_url,
        raw_qdrant_key,
        existing_raw_secrets.get("qdrant_api_key").and_then(Value::as_str),
        existing_secrets.get("qdrant_api_key").and_then(Value::as_str),
    )
    .await?;
    let has_qdrant_api_key = !stored_qdrant_key.is_empty();
    if has_qdrant_api_key {
        new_secrets.insert(
            "qdrant_api_key".to_string(),
            Value::String(stored_qdrant_key),
        );
    }

    let pgvector_table = {
        let candidate = clean_string_value(raw_vector.get("pgvector_table"));
        if candidate.is_empty() {
            "knowledge_pgvector_entries".to_string()
        } else {
            candidate
        }
    };
    let table_regex = Regex::new(r"^[a-z_][a-z0-9_]{0,62}$").map_err(|error| error.to_string())?;
    if !table_regex.is_match(&pgvector_table) {
        return Err("pgvector 表名仅允许小写字母、数字和下划线。".to_string());
    }

    let collection_prefix = {
        let candidate = clean_string_value(raw_vector.get("qdrant_collection_prefix"));
        if candidate.is_empty() {
            "tasknexus_kb".to_string()
        } else {
            candidate
        }
    };
    let prefix_regex = Regex::new(r"^[A-Za-z0-9_-]{1,64}$").map_err(|error| error.to_string())?;
    if !prefix_regex.is_match(&collection_prefix) {
        return Err("Qdrant 集合前缀仅允许字母、数字、下划线和连字符。".to_string());
    }

    let (embedding_providers, embedding_secrets) = normalize_provider_list(
        http_client,
        host_url,
        normalized.get("embedding_providers"),
        existing_raw_secrets,
        existing_secrets,
        "embedding",
        "Embedding 模型源",
        true,
    )
    .await?;
    let (rerank_providers, rerank_secrets) = normalize_provider_list(
        http_client,
        host_url,
        normalized.get("rerank_providers"),
        existing_raw_secrets,
        existing_secrets,
        "rerank",
        "Rerank 模型源",
        false,
    )
    .await?;
    for (key, value) in embedding_secrets {
        new_secrets.insert(key, value);
    }
    for (key, value) in rerank_secrets {
        new_secrets.insert(key, value);
    }

    let top_level_api_key = resolve_secret_for_storage(
        http_client,
        host_url,
        raw_config.get("api_key"),
        existing_raw_secrets.get("api_key").and_then(Value::as_str),
        existing_secrets.get("api_key").and_then(Value::as_str),
    )
    .await?;
    if !top_level_api_key.is_empty() {
        new_secrets.insert("api_key".to_string(), Value::String(top_level_api_key));
    }

    let top_level_rerank_key = resolve_secret_for_storage(
        http_client,
        host_url,
        raw_config.get("rerank_api_key"),
        existing_raw_secrets.get("rerank_api_key").and_then(Value::as_str),
        existing_secrets.get("rerank_api_key").and_then(Value::as_str),
    )
    .await?;
    if !top_level_rerank_key.is_empty() {
        new_secrets.insert(
            "rerank_api_key".to_string(),
            Value::String(top_level_rerank_key),
        );
    }

    let raw_crawler = normalized
        .get("web_crawler")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let allowed_hosts: Vec<String> = match raw_crawler.get("allowed_hosts") {
        Some(Value::String(text)) => text
            .split(',')
            .map(|part| part.trim().to_ascii_lowercase())
            .filter(|part| !part.is_empty())
            .collect(),
        Some(Value::Array(list)) => list
            .iter()
            .map(|part| clean_string_value(Some(part)).to_ascii_lowercase())
            .filter(|part| !part.is_empty())
            .collect(),
        _ => Vec::new(),
    };
    let crawler_timeout = clean_integer_value(
        raw_crawler.get("timeout_seconds"),
        "网页抓取超时时间",
        5,
        120,
        20,
    )?;
    let max_content_bytes = clean_integer_value(
        raw_crawler.get("max_content_bytes"),
        "网页最大抓取字节数",
        64 * 1024,
        20 * 1024 * 1024,
        5 * 1024 * 1024,
    )?;
    let max_upload_file_mb = clean_integer_value(
        normalized.get("max_upload_file_mb"),
        "单文件上传上限（MB）",
        1,
        200,
        30,
    )?;

    let mut clear_secret_keys = Vec::new();
    for existing_map in [existing_raw_secrets.as_object(), existing_secrets.as_object()]
        .into_iter()
        .flatten()
    {
        for existing_key in existing_map.keys() {
            if !new_secrets.contains_key(existing_key)
                && !clear_secret_keys.contains(existing_key)
            {
                clear_secret_keys.push(existing_key.clone());
            }
        }
    }

    let cleaned = json!({
        "vector_store": {
            "backend": backend,
            "qdrant_url": qdrant_url,
            "qdrant_collection_prefix": collection_prefix,
            "pgvector_table": pgvector_table,
            "has_qdrant_api_key": has_qdrant_api_key
        },
        "embedding_providers": embedding_providers,
        "rerank_providers": rerank_providers,
        "default_embedding_provider": clean_string_value(normalized.get("default_embedding_provider")),
        "default_embedding_model": clean_string_value(normalized.get("default_embedding_model")),
        "default_rerank_provider": clean_string_value(normalized.get("default_rerank_provider")),
        "default_rerank_model": clean_string_value(normalized.get("default_rerank_model")),
        "web_crawler": {
            "block_private_networks": raw_crawler
                .get("block_private_networks")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            "allowed_hosts": allowed_hosts,
            "timeout_seconds": crawler_timeout,
            "max_content_bytes": max_content_bytes
        },
        "max_upload_file_mb": max_upload_file_mb
    });

    Ok((cleaned, Value::Object(new_secrets), clear_secret_keys))
}

pub fn build_runtime_global_config(config: &Value, secrets: &Value) -> RuntimeGlobalConfig {
    let normalized = normalize_global_config(config).unwrap_or_else(|_| default_global_config());
    let vector_store_obj = normalized.get("vector_store");
    let vector_store = VectorStoreRuntimeConfig {
        backend: vector_store_obj
            .and_then(|item| item.get("backend"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("pg_builtin")
            .to_string(),
        qdrant_url: vector_store_obj
            .and_then(|item| item.get("qdrant_url"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .trim_end_matches('/')
            .to_string(),
        qdrant_api_key: secrets
            .get("qdrant_api_key")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string(),
        qdrant_collection_prefix: vector_store_obj
            .and_then(|item| item.get("qdrant_collection_prefix"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("tasknexus_kb")
            .to_string(),
        pgvector_table: vector_store_obj
            .and_then(|item| item.get("pgvector_table"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or("knowledge_pgvector_entries")
            .to_string(),
    };

    let embedding_providers: Vec<EmbeddingProviderRuntimeConfig> = normalized
        .get("embedding_providers")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter(|item| item.get("enabled").and_then(Value::as_bool).unwrap_or(true))
                .filter_map(|item| {
                    let id = item.get("id")?.as_str()?.trim().to_string();
                    let base_url = item.get("base_url")?.as_str()?.trim().to_string();
                    if id.is_empty() || base_url.is_empty() {
                        return None;
                    }
                    let name = item
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .unwrap_or(&id)
                        .to_string();
                    let models: Vec<String> = item
                        .get("models")
                        .and_then(Value::as_array)
                        .map(|values| {
                            values
                                .iter()
                                .filter_map(|value| value.as_str().map(str::trim))
                                .filter(|value| !value.is_empty())
                                .map(str::to_string)
                                .collect()
                        })
                        .unwrap_or_default();
                    let batch_size = item
                        .get("batch_size")
                        .and_then(Value::as_u64)
                        .unwrap_or(32)
                        .clamp(1, 256) as usize;
                    let timeout_seconds = item
                        .get("timeout_seconds")
                        .and_then(Value::as_u64)
                        .unwrap_or(30)
                        .clamp(5, 180);
                    let dimensions = item
                        .get("dimensions")
                        .and_then(Value::as_i64)
                        .filter(|value| *value >= 32)
                        .map(|value| value as i32);
                    let secret_key = format!("embedding:{id}");
                    let api_key = secrets
                        .get(&secret_key)
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    Some(EmbeddingProviderRuntimeConfig {
                        id,
                        name,
                        base_url,
                        api_key,
                        models,
                        batch_size,
                        timeout_seconds,
                        dimensions,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let rerank_providers: Vec<RerankProviderRuntimeConfig> = normalized
        .get("rerank_providers")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter(|item| item.get("enabled").and_then(Value::as_bool).unwrap_or(true))
                .filter_map(|item| {
                    let id = item.get("id")?.as_str()?.trim().to_string();
                    let base_url = item.get("base_url")?.as_str()?.trim().to_string();
                    if id.is_empty() || base_url.is_empty() {
                        return None;
                    }
                    let name = item
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .unwrap_or(&id)
                        .to_string();
                    let models: Vec<String> = item
                        .get("models")
                        .and_then(Value::as_array)
                        .map(|values| {
                            values
                                .iter()
                                .filter_map(|value| value.as_str().map(str::trim))
                                .filter(|value| !value.is_empty())
                                .map(str::to_string)
                                .collect()
                        })
                        .unwrap_or_default();
                    let timeout_seconds = item
                        .get("timeout_seconds")
                        .and_then(Value::as_u64)
                        .unwrap_or(30)
                        .clamp(5, 180);
                    let secret_key = format!("rerank:{id}");
                    let api_key = secrets
                        .get(&secret_key)
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    Some(RerankProviderRuntimeConfig {
                        id,
                        name,
                        base_url,
                        api_key,
                        models,
                        timeout_seconds,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let crawler_obj = normalized.get("web_crawler");
    let web_crawler = WebCrawlerRuntimeConfig {
        block_private_networks: crawler_obj
            .and_then(|item| item.get("block_private_networks"))
            .and_then(Value::as_bool)
            .unwrap_or(true),
        allowed_hosts: crawler_obj
            .and_then(|item| item.get("allowed_hosts"))
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(|host| host.trim().to_ascii_lowercase())
                    .filter(|host| !host.is_empty())
                    .collect()
            })
            .unwrap_or_default(),
        timeout_seconds: crawler_obj
            .and_then(|item| item.get("timeout_seconds"))
            .and_then(Value::as_u64)
            .unwrap_or(20)
            .clamp(5, 120),
        max_content_bytes: crawler_obj
            .and_then(|item| item.get("max_content_bytes"))
            .and_then(Value::as_u64)
            .unwrap_or(5 * 1024 * 1024)
            .clamp(64 * 1024, 20 * 1024 * 1024) as usize,
    };

    RuntimeGlobalConfig {
        vector_store,
        embedding_providers,
        rerank_providers,
        default_embedding_provider: clean_string_value(normalized.get("default_embedding_provider")),
        default_embedding_model: clean_string_value(normalized.get("default_embedding_model")),
        default_rerank_provider: clean_string_value(normalized.get("default_rerank_provider")),
        default_rerank_model: clean_string_value(normalized.get("default_rerank_model")),
        web_crawler,
        max_upload_file_mb: normalized
            .get("max_upload_file_mb")
            .and_then(Value::as_u64)
            .unwrap_or(30)
            .clamp(1, 200),
    }
}

pub async fn load_global_config_with_secrets(
    state: &KnowledgePluginState,
) -> Result<(Value, Value), PluginError> {
    let trimmed_host = state.host_url.trim().trim_end_matches('/');
    if !trimmed_host.is_empty() {
        let url = format!("{trimmed_host}/_internal/host/plugins/{PLUGIN_ID}/config");
        if let Ok(response) = state
            .http_client
            .get(&url)
            .timeout(Duration::from_secs(3))
            .send()
            .await
            && response.status().is_success()
            && let Ok(body) = response.json::<Value>().await
        {
            let config = body.get("config").cloned().unwrap_or_else(|| json!({}));
            let secrets = body.get("secrets").cloned().unwrap_or_else(|| json!({}));
            let decrypted_secrets =
                decrypt_secret_map_via_host(&state.http_client, &state.host_url, &secrets).await?;
            return Ok((config, decrypted_secrets));
        }
    }

    let row = sqlx::query(
        "SELECT config, secrets FROM public.plugin_system_pluginglobalconfig WHERE plugin_id = $1 LIMIT 1",
    )
    .bind(PLUGIN_ID)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询知识库全局配置失败：{error}")))?;
    match row {
        Some(record) => {
            let config = record
                .try_get::<Value, _>("config")
                .unwrap_or_else(|_| json!({}));
            let raw_secrets = record
                .try_get::<Value, _>("secrets")
                .unwrap_or_else(|_| json!({}));
            let decrypted_secrets =
                decrypt_secret_map_via_host(&state.http_client, &state.host_url, &raw_secrets)
                    .await?;
            Ok((config, decrypted_secrets))
        }
        None => Ok((default_global_config(), json!({}))),
    }
}

pub async fn load_runtime_global_config(
    state: &KnowledgePluginState,
) -> Result<RuntimeGlobalConfig, PluginError> {
    let (config, secrets) = load_global_config_with_secrets(state).await?;
    Ok(build_runtime_global_config(&config, &secrets))
}

pub async fn internal_config_global_serialize(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(error) = verify_internal_token(&headers, &state.internal_token) {
        return error.into_response();
    }
    let raw_config = body.get("config").cloned().unwrap_or_else(|| json!({}));
    let secrets = body
        .get("secrets")
        .or_else(|| body.get("raw_secrets"))
        .cloned()
        .unwrap_or_else(|| json!({}));
    match serialize_global_config_with_secrets(&raw_config, &secrets) {
        Ok(serialized) => Json(json!({ "config": serialized })).into_response(),
        Err(message) => PluginError::bad_request(message).into_response(),
    }
}

pub async fn internal_config_global_validate_and_split(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Response {
    if let Err(error) = verify_internal_token(&headers, &state.internal_token) {
        return error.into_response();
    }
    let raw_config = body
        .get("raw_config")
        .or_else(|| body.get("config"))
        .cloned()
        .unwrap_or(Value::Null);
    let existing_raw_secrets = body
        .get("existing_raw_secrets")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let existing_secrets = body
        .get("existing_secrets")
        .cloned()
        .unwrap_or_else(|| json!({}));
    match validate_and_split_global_config(
        &state.http_client,
        &state.host_url,
        &raw_config,
        &existing_raw_secrets,
        &existing_secrets,
    )
    .await
    {
        Ok((config, secrets, clear_secret_keys)) => Json(json!({
            "config": config,
            "secrets": secrets,
            "replace_secrets": true,
            "clear_secret_keys": clear_secret_keys
        }))
        .into_response(),
        Err(message) => {
            let status = if message.contains("加密") {
                StatusCode::BAD_GATEWAY
            } else {
                StatusCode::BAD_REQUEST
            };
            PluginError { status, message }.into_response()
        }
    }
}

pub async fn internal_config_global_after_save(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Json(_body): Json<Value>,
) -> Response {
    if let Err(error) = verify_internal_token(&headers, &state.internal_token) {
        return error.into_response();
    }
    Json(json!({ "ok": true })).into_response()
}
