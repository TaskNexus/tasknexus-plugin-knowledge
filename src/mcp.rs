use std::sync::Arc;

use axum::{
    Json,
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use chrono::{Duration, Utc};
use rand::RngCore;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sqlx::{PgPool, Row};
use uuid::Uuid;

use crate::auth::{
    AuthenticatedCaller, PluginError, authenticate_mcp_caller, load_active_caller,
    require_dataset_view, resolve_service_caller, verify_internal_token,
};
use crate::config::load_runtime_global_config;
use crate::rag::{compute_text_hash, format_records_for_prompt, retrieve_dataset_from_pg};
use crate::{
    KnowledgePluginState, load_dataset_retrieval_context, query_accessible_datasets,
};

pub const DEFAULT_INTERNAL_STREAM_URL: &str = "http://websocket:8001";
pub const LEASE_TOKEN_PREFIX: &str = "tnkbl_";
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
pub const DEFAULT_SEARCH_TOP_K: usize = 3;
pub const DEFAULT_SEARCH_MAX_CHARS: usize = 1200;
pub const MIN_SEARCH_MAX_CHARS: usize = 200;
pub const MAX_SEARCH_MAX_CHARS: usize = 6000;

pub fn resolve_internal_stream_url() -> String {
    let configured = std::env::var("TASKNEXUS_INTERNAL_STREAM_URL")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| {
            std::env::var("TASKNEXUS_INTERNAL_WEBSOCKET_URL")
                .ok()
                .filter(|value| !value.trim().is_empty())
        })
        .unwrap_or_else(|| DEFAULT_INTERNAL_STREAM_URL.to_string());
    configured.trim().trim_end_matches('/').to_string()
}

pub fn stream_mcp_tools_definition() -> Value {
    json!([
        {
            "name": "knowledge_list_bound",
            "description": "List the knowledge bases bound to the current AI Agent session.",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }
        },
        {
            "name": "knowledge_search",
            "description": "Search the bound knowledge bases for relevant segments and citations.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "Search query text." },
                    "dataset_id": { "type": "string", "description": "Optional bound dataset UUID to restrict search." },
                    "top_k": { "type": "integer", "description": "Maximum chunks to return (1-20, default 3)." },
                    "score_threshold": { "type": "number", "description": "Optional minimum relevance score (0-1)." },
                    "max_chars": { "type": "integer", "description": "Optional maximum characters per chunk content (200-6000, default 1200)." }
                },
                "required": ["query"],
                "additionalProperties": false
            }
        },
        {
            "name": "knowledge_read_document",
            "description": "Read full segments of a document belonging to one of the bound knowledge bases.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "document_id": { "type": "string" },
                    "offset": { "type": "integer" },
                    "limit": { "type": "integer" }
                },
                "required": ["document_id"],
                "additionalProperties": false
            }
        }
    ])
}

pub fn compact_search_record(record: &Value, max_chars: usize) -> Value {
    let clamped_limit = max_chars.clamp(MIN_SEARCH_MAX_CHARS, MAX_SEARCH_MAX_CHARS);
    let raw_content = record
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("");
    let content_char_count = raw_content.chars().count();
    let truncated = content_char_count > clamped_limit;
    let content = if truncated {
        let prefix: String = raw_content.chars().take(clamped_limit).collect();
        format!("{prefix}...（已截断，完整内容请调用 knowledge_read_document）")
    } else {
        raw_content.to_string()
    };
    let score = record.get("score").and_then(Value::as_f64).unwrap_or(0.0);
    let rounded_score = (score * 10_000.0).round() / 10_000.0;

    let mut compact = Map::new();
    compact.insert(
        "document_id".to_string(),
        json!(record.get("document_id").and_then(Value::as_str).unwrap_or("")),
    );
    compact.insert(
        "document_name".to_string(),
        json!(record.get("document_name").and_then(Value::as_str).unwrap_or("")),
    );
    compact.insert(
        "position".to_string(),
        record.get("position").cloned().unwrap_or(Value::Null),
    );
    compact.insert("score".to_string(), json!(rounded_score));
    compact.insert("content".to_string(), json!(content));

    let answer = record
        .get("answer")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if !answer.is_empty() {
        let truncated_answer: String = answer.chars().take(clamped_limit).collect();
        compact.insert("answer".to_string(), json!(truncated_answer));
    }
    if truncated {
        compact.insert("truncated".to_string(), json!(true));
    }
    Value::Object(compact)
}

pub fn generate_mcp_lease_credentials() -> (String, String, String) {
    let lease_id = Uuid::now_v7().simple().to_string();
    let mut random_bytes = [0u8; 32];
    rand::rngs::OsRng.fill_bytes(&mut random_bytes);
    let raw_token = format!("{LEASE_TOKEN_PREFIX}{}", URL_SAFE_NO_PAD.encode(random_bytes));
    let token_hash = compute_text_hash(&raw_token);
    (lease_id, raw_token, token_hash)
}

pub async fn create_mcp_lease(
    pool: &PgPool,
    caller: &AuthenticatedCaller,
    project_id: i32,
    dataset_ids: &[String],
    ttl_seconds: i64,
) -> Result<Value, PluginError> {
    let requested_ids: Vec<Uuid> = dataset_ids
        .iter()
        .filter_map(|item| Uuid::parse_str(item.trim()).ok())
        .collect();
    if requested_ids.is_empty() {
        return Err(PluginError::bad_request(
            "未找到当前用户有权限访问的目标知识库。",
        ));
    }

    let accessible =
        query_accessible_datasets(pool, caller, Some(project_id), "all", "").await?;
    let mut bound_ids = Vec::new();
    let mut bound_names = Vec::new();
    for item in accessible {
        if let Some(id_text) = item.get("id").and_then(Value::as_str)
            && let Ok(parsed_id) = Uuid::parse_str(id_text)
            && requested_ids.contains(&parsed_id)
        {
            bound_ids.push(parsed_id.to_string());
            bound_names.push(
                item.get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
            );
        }
    }
    if bound_ids.is_empty() {
        return Err(PluginError::bad_request(
            "未找到当前用户有权限访问的目标知识库。",
        ));
    }

    let (lease_id, raw_token, token_hash) = generate_mcp_lease_credentials();
    let effective_ttl = ttl_seconds.max(60);
    let expires_at = Utc::now() + Duration::seconds(effective_ttl);
    let bound_ids_json = serde_json::to_value(&bound_ids).unwrap_or_else(|_| json!([]));

    let _ = sqlx::query(
        "INSERT INTO public.knowledge_mcp_lease
         (id, lease_id, token_hash, project_id, user_id, dataset_ids, expires_at, revoked, created_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, false, NOW())",
    )
    .bind(Uuid::now_v7())
    .bind(&lease_id)
    .bind(&token_hash)
    .bind(project_id)
    .bind(caller.id)
    .bind(&bound_ids_json)
    .bind(expires_at)
    .execute(pool)
    .await
    .map_err(|error| PluginError::internal(format!("创建知识库 MCP 租约失败：{error}")))?;

    let endpoint = format!(
        "{}/api/stream/knowledge/mcp/{lease_id}/",
        resolve_internal_stream_url()
    );
    Ok(json!({
        "lease_id": lease_id,
        "token": raw_token,
        "endpoint": endpoint,
        "dataset_ids": bound_ids,
        "dataset_names": bound_names,
        "expires_at": expires_at.to_rfc3339()
    }))
}

pub struct VerifiedMcpLease {
    pub lease_id: String,
    pub user_id: i64,
    pub project_id: i32,
    pub dataset_ids: Vec<Uuid>,
}

pub async fn verify_mcp_lease(
    pool: &PgPool,
    lease_id: &str,
    raw_token: &str,
) -> Result<Option<VerifiedMcpLease>, PluginError> {
    let trimmed_lease = lease_id.trim();
    let trimmed_token = raw_token.trim();
    if trimmed_lease.is_empty() || trimmed_token.is_empty() {
        return Ok(None);
    }
    let token_hash = compute_text_hash(trimmed_token);
    let row = sqlx::query(
        "SELECT lease_id, user_id::bigint AS user_id, project_id, dataset_ids
         FROM public.knowledge_mcp_lease
         WHERE lease_id = $1 AND token_hash = $2 AND revoked = false AND expires_at > NOW()
         LIMIT 1",
    )
    .bind(trimmed_lease)
    .bind(&token_hash)
    .fetch_optional(pool)
    .await
    .map_err(|error| PluginError::internal(format!("校验知识库 MCP 租约失败：{error}")))?;

    let Some(record) = row else {
        return Ok(None);
    };
    let dataset_ids: Vec<Uuid> = record
        .try_get::<Value, _>("dataset_ids")
        .ok()
        .and_then(|value| value.as_array().cloned())
        .map(|items| {
            items
                .into_iter()
                .filter_map(|item| item.as_str().and_then(|text| Uuid::parse_str(text).ok()))
                .collect()
        })
        .unwrap_or_default();

    Ok(Some(VerifiedMcpLease {
        lease_id: record.try_get("lease_id").unwrap_or_else(|_| trimmed_lease.to_string()),
        user_id: record.try_get("user_id").unwrap_or_default(),
        project_id: record.try_get("project_id").unwrap_or_default(),
        dataset_ids,
    }))
}

pub async fn revoke_mcp_lease(pool: &PgPool, lease_id: &str) -> Result<bool, PluginError> {
    let trimmed = lease_id.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    let result = sqlx::query(
        "UPDATE public.knowledge_mcp_lease SET revoked = true WHERE lease_id = $1",
    )
    .bind(trimmed)
    .execute(pool)
    .await
    .map_err(|error| PluginError::internal(format!("吊销知识库 MCP 租约失败：{error}")))?;
    Ok(result.rows_affected() > 0)
}

pub fn build_prepare_run_mcp_response(lease: &Value) -> Value {
    let lease_id = lease
        .get("lease_id")
        .and_then(Value::as_str)
        .unwrap_or("");
    let endpoint = lease
        .get("endpoint")
        .and_then(Value::as_str)
        .unwrap_or("");
    let token = lease.get("token").and_then(Value::as_str).unwrap_or("");
    let dataset_ids = lease
        .get("dataset_ids")
        .cloned()
        .unwrap_or_else(|| json!([]));

    json!({
        "mcp_servers": [
            {
                "name": "tasknexus-knowledge",
                "transport": "http",
                "url": endpoint,
                "headers": {
                    "Authorization": format!("Bearer {token}")
                }
            }
        ],
        "cleanup_handlers": [
            {
                "handler": "knowledge",
                "payload": {
                    "lease_id": lease_id
                }
            }
        ],
        "meta": {
            "knowledge_mcp_lease_id": lease_id,
            "knowledge_dataset_ids": dataset_ids
        }
    })
}

pub fn build_prepare_run_inject_response(dataset_ids: &[String], records: &[Value]) -> Value {
    if records.is_empty() {
        return json!({});
    }
    let context_text = format_records_for_prompt(records);
    let prompt_prefix = if context_text.trim().is_empty() {
        String::new()
    } else {
        format!("{}\n\n---\n用户问题：", context_text.trim())
    };
    let citations: Vec<Value> = records
        .iter()
        .map(|item| {
            let content: String = item
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .chars()
                .take(400)
                .collect();
            json!({
                "dataset_id": item.get("dataset_id").and_then(Value::as_str).unwrap_or(""),
                "dataset_name": item.get("dataset_name").and_then(Value::as_str).unwrap_or(""),
                "document_id": item.get("document_id").and_then(Value::as_str).unwrap_or(""),
                "document_name": item.get("document_name").and_then(Value::as_str).unwrap_or(""),
                "segment_id": item.get("segment_id").and_then(Value::as_str).unwrap_or(""),
                "position": item.get("position").and_then(Value::as_i64).unwrap_or(0),
                "score": item.get("score").and_then(Value::as_f64).unwrap_or(0.0),
                "content": content
            })
        })
        .collect();
    json!({
        "prompt_prefix": prompt_prefix,
        "citations": citations,
        "meta": {
            "knowledge_dataset_ids": dataset_ids
        }
    })
}

pub fn should_use_mcp_mode(retrieval_mode: &str, supports_dynamic_mcp: bool) -> bool {
    let normalized = match retrieval_mode.trim() {
        "auto" | "mcp" | "inject" => retrieval_mode.trim(),
        _ => "auto",
    };
    normalized == "mcp" || (normalized == "auto" && supports_dynamic_mcp)
}

pub async fn stream_scoped_mcp(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(lease_id): Path<String>,
    body: axum::body::Bytes,
) -> Response {
    let bearer = headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        .and_then(|text| {
            let trimmed = text.trim();
            trimmed
                .strip_prefix("Bearer ")
                .or_else(|| trimmed.strip_prefix("bearer "))
        })
        .map(str::trim)
        .unwrap_or("");
    if bearer.is_empty() {
        return (
            StatusCode::UNAUTHORIZED,
            Json(json!({ "detail": "缺少 Bearer 令牌。" })),
        )
            .into_response();
    }

    let lease = match verify_mcp_lease(&state.pool, &lease_id, bearer).await {
        Ok(Some(verified)) => verified,
        Ok(None) => {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({ "detail": "知识库 MCP 租约无效、已过期或已吊销。" })),
            )
                .into_response();
        }
        Err(error) => return error.into_response(),
    };

    let lease_caller = match load_active_caller(&state.pool, lease.user_id, "").await {
        Ok(caller) => caller,
        Err(_) => {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({ "detail": "租约所属用户已失效或被禁用。" })),
            )
                .into_response();
        }
    };

    let request: Value = if body.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice::<Value>(&body) {
            Ok(parsed) => parsed,
            Err(error) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": { "code": -32700, "message": format!("解析 JSON-RPC 请求失败：{error}") }
                    })),
                )
                    .into_response();
            }
        }
    };
    if !request.is_object() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32600, "message": "请求体必须是 JSON 对象。" }
            })),
        )
            .into_response();
    }

    let request_id = request.get("id").cloned().unwrap_or(Value::Null);
    let method = request
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or_default();

    if method == "notifications/initialized" {
        return StatusCode::NO_CONTENT.into_response();
    }
    if method == "ping" {
        return Json(json!({ "jsonrpc": "2.0", "id": request_id, "result": {} })).into_response();
    }
    if method == "initialize" {
        return Json(json!({
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "tasknexus-knowledge", "version": env!("CARGO_PKG_VERSION") }
            }
        }))
        .into_response();
    }
    if method == "tools/list" {
        return Json(json!({
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "tools": stream_mcp_tools_definition()
            }
        }))
        .into_response();
    }
    if method == "tools/call" {
        let tool_name = request
            .pointer("/params/name")
            .and_then(Value::as_str)
            .unwrap_or("");
        let arguments = request
            .pointer("/params/arguments")
            .filter(|value| value.is_object())
            .cloned()
            .unwrap_or_else(|| json!({}));

        let result_value = execute_stream_mcp_tool(
            &state,
            &lease_caller,
            &lease.dataset_ids,
            tool_name,
            &arguments,
        )
        .await;

        return match result_value {
            Ok(data) => Json(json!({
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{ "type": "text", "text": serde_json::to_string(&data).unwrap_or_default() }],
                    "isError": false
                }
            }))
            .into_response(),
            Err(error_message) => Json(json!({
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{ "type": "text", "text": error_message }],
                    "isError": true
                }
            }))
            .into_response(),
        };
    }

    Json(json!({
        "jsonrpc": "2.0",
        "id": request_id,
        "error": { "code": -32601, "message": format!("不支持的方法：{method}") }
    }))
    .into_response()
}

async fn execute_stream_mcp_tool(
    state: &KnowledgePluginState,
    caller: &AuthenticatedCaller,
    bound_ids: &[Uuid],
    tool_name: &str,
    arguments: &Value,
) -> Result<Value, String> {
    match tool_name {
        "knowledge_list_bound" => {
            let rows = sqlx::query(
                "SELECT id, name, description, doc_form
                 FROM public.knowledge_dataset
                 WHERE id = ANY($1)",
            )
            .bind(bound_ids)
            .fetch_all(&state.pool)
            .await
            .map_err(|error| format!("查询绑定知识库列表失败：{error}"))?;
            let datasets: Vec<Value> = rows
                .into_iter()
                .map(|row| {
                    let id: Uuid = row.try_get("id").unwrap_or_else(|_| Uuid::nil());
                    json!({
                        "id": id.to_string(),
                        "name": row.try_get::<String, _>("name").unwrap_or_default(),
                        "description": row.try_get::<String, _>("description").unwrap_or_default(),
                        "doc_form": row.try_get::<String, _>("doc_form").unwrap_or_default()
                    })
                })
                .collect();
            Ok(json!({ "datasets": datasets }))
        }
        "knowledge_search" => {
            let query = arguments
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if query.is_empty() {
                return Err("query 不能为空。".to_string());
            }
            let target_ids: Vec<Uuid> = if let Some(raw_dataset_id) = arguments
                .get("dataset_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
            {
                let parsed_id = Uuid::parse_str(raw_dataset_id)
                    .map_err(|_| "目标知识库不在当前会话授权范围内。".to_string())?;
                if !bound_ids.contains(&parsed_id) {
                    return Err("目标知识库不在当前会话授权范围内。".to_string());
                }
                vec![parsed_id]
            } else {
                bound_ids.to_vec()
            };

            let top_k = arguments
                .get("top_k")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_SEARCH_TOP_K as u64)
                .clamp(1, 20) as usize;
            let max_chars = arguments
                .get("max_chars")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_SEARCH_MAX_CHARS as u64)
                .clamp(MIN_SEARCH_MAX_CHARS as u64, MAX_SEARCH_MAX_CHARS as u64)
                as usize;
            let mut override_map = Map::new();
            override_map.insert("top_k".to_string(), json!(top_k));
            if let Some(threshold) = arguments.get("score_threshold").and_then(Value::as_f64) {
                override_map.insert("score_threshold_enabled".to_string(), json!(true));
                override_map.insert("score_threshold".to_string(), json!(threshold));
            }
            let override_value = Value::Object(override_map);

            let runtime_config = load_runtime_global_config(state)
                .await
                .map_err(|error| error.message)?;
            let mut all_records = Vec::new();
            for dataset_id in target_ids {
                if require_dataset_view(&state.pool, caller, dataset_id)
                    .await
                    .is_err()
                {
                    continue;
                }
                let context = load_dataset_retrieval_context(&state.pool, dataset_id)
                    .await
                    .map_err(|error| error.message)?;
                let mut records = retrieve_dataset_from_pg(
                    &state.pool,
                    &state.http_client,
                    &state.host_url,
                    &context,
                    &runtime_config,
                    query,
                    Some(&override_value),
                    None,
                    "mcp",
                    Some(caller.id),
                    true,
                    true,
                )
                .await?;
                all_records.append(&mut records);
            }
            all_records.sort_by(|left, right| {
                let left_score = left.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                let right_score = right.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                right_score.total_cmp(&left_score)
            });
            all_records.truncate(top_k);
            let compact_records: Vec<Value> = all_records
                .iter()
                .map(|record| compact_search_record(record, max_chars))
                .collect();
            Ok(json!({ "query": query, "records": compact_records }))
        }
        "knowledge_read_document" => {
            let document_id = arguments
                .get("document_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| "document_id 不能为空。".to_string())?;
            let parsed_document_id = Uuid::parse_str(document_id)
                .map_err(|_| "文档不存在或不在当前会话授权范围内。".to_string())?;
            let document_row = sqlx::query(
                "SELECT dataset_id, name FROM public.knowledge_document
                 WHERE id = $1 AND dataset_id = ANY($2) LIMIT 1",
            )
            .bind(parsed_document_id)
            .bind(bound_ids)
            .fetch_optional(&state.pool)
            .await
            .map_err(|error| format!("查询知识库文档失败：{error}"))?
            .ok_or_else(|| "文档不存在或不在当前会话授权范围内。".to_string())?;
            let dataset_id: Uuid = document_row
                .try_get("dataset_id")
                .unwrap_or_else(|_| Uuid::nil());
            require_dataset_view(&state.pool, caller, dataset_id)
                .await
                .map_err(|error| error.message)?;
            let name: String = document_row.try_get("name").unwrap_or_default();

            let offset = arguments
                .get("offset")
                .and_then(Value::as_i64)
                .unwrap_or(0)
                .max(0);
            let limit = arguments
                .get("limit")
                .and_then(Value::as_i64)
                .unwrap_or(20)
                .clamp(1, 50);
            let rows = sqlx::query(
                "SELECT position, content, answer
                 FROM public.knowledge_segment
                 WHERE document_id = $1 AND enabled = true
                 ORDER BY position ASC
                 OFFSET $2 LIMIT $3",
            )
            .bind(parsed_document_id)
            .bind(offset)
            .bind(limit)
            .fetch_all(&state.pool)
            .await
            .map_err(|error| format!("查询知识库文档分段失败：{error}"))?;
            let segments: Vec<Value> = rows
                .into_iter()
                .map(|row| {
                    json!({
                        "position": row.try_get::<i32, _>("position").unwrap_or(1),
                        "content": row.try_get::<String, _>("content").unwrap_or_default(),
                        "answer": row.try_get::<String, _>("answer").unwrap_or_default()
                    })
                })
                .collect();
            Ok(json!({
                "document_id": parsed_document_id.to_string(),
                "name": name,
                "segments": segments
            }))
        }
        other => Err(format!("未知的工具名称：{other}")),
    }
}

pub async fn internal_call_mcp(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(tool_name): Path<String>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_mcp_caller(&state.pool, &headers, &state.internal_token).await?;
    let arguments = body.get("arguments").cloned().unwrap_or_else(|| json!({}));

    match tool_name.as_str() {
        "knowledge_list" => {
            let project_id = arguments
                .get("project_id")
                .and_then(|value| value.as_i64().map(|id| id as i32));
            let include_shared = arguments
                .get("include_shared")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let scope = if include_shared { "all" } else { "project" };
            let datasets =
                query_accessible_datasets(&state.pool, &caller, project_id, scope, "").await?;
            let brief: Vec<Value> = datasets
                .into_iter()
                .map(|item| {
                    json!({
                        "id": item["id"],
                        "project_id": item["project_id"],
                        "name": item["name"],
                        "description": item["description"],
                        "provider": item["provider"],
                        "indexing_technique": item["indexing_technique"],
                        "doc_form": item["doc_form"],
                        "is_shared": item["is_shared"],
                        "document_count": item["document_count"]
                    })
                })
                .collect();
            Ok(Json(json!({ "datasets": brief })))
        }
        "knowledge_retrieve" => {
            let query = arguments
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if query.is_empty() {
                return Err(PluginError::bad_request("请提供检索 query 参数。"));
            }
            let mut dataset_ids: Vec<Uuid> = arguments
                .get("dataset_ids")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|item| {
                            item.as_str()
                                .and_then(|text| Uuid::parse_str(text.trim()).ok())
                        })
                        .collect()
                })
                .unwrap_or_default();
            if dataset_ids.is_empty() {
                if let Some(single_id) = arguments
                    .get("dataset_id")
                    .and_then(Value::as_str)
                    .and_then(|text| Uuid::parse_str(text.trim()).ok())
                {
                    dataset_ids.push(single_id);
                } else {
                    let project_id = arguments
                        .get("project_id")
                        .and_then(|value| value.as_i64().map(|id| id as i32));
                    let accessible =
                        query_accessible_datasets(&state.pool, &caller, project_id, "all", "")
                            .await?;
                    for item in accessible {
                        if let Some(id) = item
                            .get("id")
                            .and_then(Value::as_str)
                            .and_then(|text| Uuid::parse_str(text).ok())
                        {
                            dataset_ids.push(id);
                        }
                    }
                }
            }
            let top_k = arguments
                .get("top_k")
                .and_then(Value::as_u64)
                .unwrap_or(5)
                .clamp(1, 20) as usize;
            let mut override_map = Map::new();
            override_map.insert("top_k".to_string(), json!(top_k));
            if let Some(threshold) = arguments.get("score_threshold").and_then(Value::as_f64) {
                override_map.insert("score_threshold_enabled".to_string(), json!(true));
                override_map.insert("score_threshold".to_string(), json!(threshold));
            }
            let metadata_conditions = arguments
                .get("metadata_conditions")
                .filter(|value| value.is_object());
            let runtime_config = load_runtime_global_config(&state).await?;

            let mut all_records = Vec::new();
            for dataset_id in dataset_ids {
                if require_dataset_view(&state.pool, &caller, dataset_id)
                    .await
                    .is_err()
                {
                    continue;
                }
                let context = load_dataset_retrieval_context(&state.pool, dataset_id).await?;
                let mut records = retrieve_dataset_from_pg(
                    &state.pool,
                    &state.http_client,
                    &state.host_url,
                    &context,
                    &runtime_config,
                    query,
                    Some(&Value::Object(override_map.clone())),
                    metadata_conditions,
                    "mcp",
                    Some(caller.id),
                    true,
                    true,
                )
                .await
                .map_err(PluginError::bad_request)?;
                all_records.append(&mut records);
            }
            all_records.sort_by(|left, right| {
                let left_score = left.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                let right_score = right.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                right_score.total_cmp(&left_score)
            });
            all_records.truncate(top_k);
            Ok(Json(json!({ "query": query, "records": all_records })))
        }
        "knowledge_get_document" => {
            let document_id = arguments
                .get("document_id")
                .and_then(Value::as_str)
                .and_then(|text| Uuid::parse_str(text.trim()).ok())
                .ok_or_else(|| PluginError::bad_request("请提供有效的 document_id 参数。"))?;
            let document_row = sqlx::query(
                "SELECT id, dataset_id, name, data_source_type, word_count, doc_metadata
                 FROM public.knowledge_document WHERE id = $1 LIMIT 1",
            )
            .bind(document_id)
            .fetch_optional(&state.pool)
            .await
            .map_err(|error| PluginError::internal(format!("查询文档失败：{error}")))?
            .ok_or_else(|| PluginError::not_found("文档不存在。"))?;
            let dataset_id: Uuid = document_row
                .try_get("dataset_id")
                .unwrap_or_else(|_| Uuid::nil());
            let _ = require_dataset_view(&state.pool, &caller, dataset_id).await?;

            let offset = arguments
                .get("offset")
                .and_then(Value::as_i64)
                .unwrap_or(0)
                .max(0);
            let limit = arguments
                .get("limit")
                .and_then(Value::as_i64)
                .unwrap_or(20)
                .clamp(1, 50);
            let segment_rows = sqlx::query(
                "SELECT id, position, content, answer, keywords
                 FROM public.knowledge_segment
                 WHERE document_id = $1 AND enabled = true
                 ORDER BY position ASC
                 OFFSET $2 LIMIT $3",
            )
            .bind(document_id)
            .bind(offset)
            .bind(limit)
            .fetch_all(&state.pool)
            .await
            .map_err(|error| PluginError::internal(format!("查询文档分段失败：{error}")))?;
            let segments: Vec<Value> = segment_rows
                .into_iter()
                .map(|row| {
                    let id: Uuid = row.try_get("id").unwrap_or_else(|_| Uuid::nil());
                    json!({
                        "id": id.to_string(),
                        "position": row.try_get::<i32, _>("position").unwrap_or(1),
                        "content": row.try_get::<String, _>("content").unwrap_or_default(),
                        "answer": row.try_get::<String, _>("answer").unwrap_or_default(),
                        "keywords": row.try_get::<Value, _>("keywords").unwrap_or_else(|_| json!([]))
                    })
                })
                .collect();
            Ok(Json(json!({
                "document_id": document_id.to_string(),
                "dataset_id": dataset_id.to_string(),
                "name": document_row.try_get::<String, _>("name").unwrap_or_default(),
                "data_source_type": document_row.try_get::<String, _>("data_source_type").unwrap_or_default(),
                "word_count": document_row.try_get::<i32, _>("word_count").unwrap_or(0),
                "metadata": document_row.try_get::<Value, _>("doc_metadata").unwrap_or_else(|_| json!({})),
                "segments": segments
            })))
        }
        other => Err(PluginError::not_found(format!(
            "未知知识库 MCP 工具：{other}"
        ))),
    }
}

#[derive(Deserialize)]
pub struct ServiceCallBody {
    pub method: String,
    #[serde(default)]
    pub payload: Value,
}

async fn retrieve_multiple_datasets(
    state: &KnowledgePluginState,
    caller: &AuthenticatedCaller,
    dataset_ids: &[String],
    query: &str,
    top_k: usize,
    score_threshold: Option<f64>,
    metadata_conditions: Option<&Value>,
    source: &str,
) -> Result<Vec<Value>, PluginError> {
    let runtime_config = load_runtime_global_config(state).await?;
    let mut override_map = Map::new();
    override_map.insert("top_k".to_string(), json!(top_k));
    if let Some(threshold) = score_threshold {
        override_map.insert("score_threshold_enabled".to_string(), json!(true));
        override_map.insert("score_threshold".to_string(), json!(threshold));
    }
    let override_value = Value::Object(override_map);

    let mut all_records = Vec::new();
    for raw_id in dataset_ids {
        let Ok(dataset_id) = Uuid::parse_str(raw_id.trim()) else {
            continue;
        };
        if require_dataset_view(&state.pool, caller, dataset_id)
            .await
            .is_err()
        {
            continue;
        }
        let context = load_dataset_retrieval_context(&state.pool, dataset_id).await?;
        let mut records = retrieve_dataset_from_pg(
            &state.pool,
            &state.http_client,
            &state.host_url,
            &context,
            &runtime_config,
            query,
            Some(&override_value),
            metadata_conditions,
            source,
            Some(caller.id),
            true,
            true,
        )
        .await
        .map_err(PluginError::bad_request)?;
        all_records.append(&mut records);
    }
    all_records.sort_by(|left, right| {
        let left_score = left.get("score").and_then(Value::as_f64).unwrap_or(0.0);
        let right_score = right.get("score").and_then(Value::as_f64).unwrap_or(0.0);
        right_score.total_cmp(&left_score)
    });
    all_records.truncate(top_k.max(1));
    Ok(all_records)
}

pub async fn internal_service_call(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(service_name): Path<String>,
    Json(body): Json<ServiceCallBody>,
) -> Result<Json<Value>, PluginError> {
    verify_internal_token(&headers, &state.internal_token)?;

    match (service_name.as_str(), body.method.as_str()) {
        ("ai.run_cleanup.knowledge", _) | ("knowledge.mcp", "revoke_lease") => {
            let lease_id = body
                .payload
                .get("lease_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            let revoked = revoke_mcp_lease(&state.pool, lease_id).await?;
            Ok(Json(json!({ "ok": true, "revoked": revoked })))
        }
        ("knowledge.mcp", "verify_lease") => {
            let lease_id = body
                .payload
                .get("lease_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            let raw_token = body
                .payload
                .get("token")
                .and_then(Value::as_str)
                .unwrap_or("");
            match verify_mcp_lease(&state.pool, lease_id, raw_token).await? {
                Some(verified) => Ok(Json(json!({
                    "valid": true,
                    "lease_id": verified.lease_id,
                    "user_id": verified.user_id,
                    "project_id": verified.project_id,
                    "dataset_ids": verified.dataset_ids.into_iter().map(|id| id.to_string()).collect::<Vec<_>>()
                }))),
                None => Ok(Json(json!({ "valid": false }))),
            }
        }
        ("knowledge.retrieval", "format_context_for_prompt") => {
            let records = body
                .payload
                .get("records")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            Ok(Json(json!({
                "context_text": format_records_for_prompt(&records)
            })))
        }
        ("ai.context_provider.knowledge", "list_project_resources")
        | ("knowledge.retrieval", "list_accessible_datasets") => {
            let caller = resolve_service_caller(&state.pool, &headers, &body.payload).await?;
            let project_id = body
                .payload
                .get("project_id")
                .and_then(|value| value.as_i64().map(|id| id as i32));
            let include_shared = body
                .payload
                .get("include_shared")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let scope = if include_shared { "all" } else { "project" };
            let datasets =
                query_accessible_datasets(&state.pool, &caller, project_id, scope, "").await?;
            let resources: Vec<Value> = datasets
                .into_iter()
                .map(|item| {
                    json!({
                        "id": item["id"],
                        "project_id": item["project_id"],
                        "name": item["name"],
                        "description": item["description"],
                        "provider": item["provider"],
                        "indexing_technique": item["indexing_technique"],
                        "doc_form": item["doc_form"],
                        "is_shared": item["is_shared"],
                        "document_count": item["document_count"]
                    })
                })
                .collect();
            Ok(Json(Value::Array(resources)))
        }
        ("knowledge.retrieval", "retrieve") => {
            let caller = resolve_service_caller(&state.pool, &headers, &body.payload).await?;
            let query = body
                .payload
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if query.is_empty() {
                return Err(PluginError::bad_request("检索查询词不能为空。"));
            }
            let top_k = body
                .payload
                .get("top_k")
                .and_then(Value::as_u64)
                .unwrap_or(5)
                .clamp(1, 20) as usize;
            let score_threshold = body.payload.get("score_threshold").and_then(Value::as_f64);
            let source = body
                .payload
                .get("source")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .unwrap_or("ai_chat");
            let dataset_ids: Vec<String> = body
                .payload
                .get("dataset_ids")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let all_records = retrieve_multiple_datasets(
                &state,
                &caller,
                &dataset_ids,
                query,
                top_k,
                score_threshold,
                body.payload.get("metadata_conditions"),
                source,
            )
            .await?;
            let context_text = format_records_for_prompt(&all_records);
            Ok(Json(json!({
                "query": query,
                "records": all_records,
                "context_text": context_text
            })))
        }
        ("knowledge.mcp", "create_lease") => {
            let caller = resolve_service_caller(&state.pool, &headers, &body.payload).await?;
            let project_id = body
                .payload
                .get("project_id")
                .and_then(|value| {
                    value
                        .as_i64()
                        .or_else(|| value.as_str().and_then(|text| text.trim().parse::<i64>().ok()))
                })
                .ok_or_else(|| PluginError::bad_request("无效的 project_id。"))?
                as i32;
            let dataset_ids: Vec<String> = body
                .payload
                .get("dataset_ids")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let ttl_seconds = body
                .payload
                .get("ttl_seconds")
                .and_then(Value::as_i64)
                .unwrap_or(3600);
            let lease =
                create_mcp_lease(&state.pool, &caller, project_id, &dataset_ids, ttl_seconds)
                    .await?;
            Ok(Json(lease))
        }
        ("ai.context_provider.knowledge", "prepare_run") => {
            let caller = resolve_service_caller(&state.pool, &headers, &body.payload).await?;
            let project_id = body
                .payload
                .get("project_id")
                .and_then(|value| {
                    value
                        .as_i64()
                        .or_else(|| value.as_str().and_then(|text| text.trim().parse::<i64>().ok()))
                })
                .ok_or_else(|| PluginError::bad_request("无效的 project_id。"))?
                as i32;
            let config = body
                .payload
                .get("config")
                .or_else(|| body.payload.get("attachment_config"))
                .cloned()
                .unwrap_or_else(|| json!({}));
            let raw_ids = config
                .get("dataset_ids")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let mut dataset_ids = Vec::new();
            for item in raw_ids {
                if let Some(text) = item.as_str().map(str::trim).filter(|value| !value.is_empty()) {
                    let owned = text.to_string();
                    if !dataset_ids.contains(&owned) {
                        dataset_ids.push(owned);
                    }
                }
            }
            if dataset_ids.is_empty() {
                return Ok(Json(json!({})));
            }

            let retrieval_mode = config
                .get("retrieval_mode")
                .and_then(Value::as_str)
                .unwrap_or("auto");
            let supports_dynamic_mcp = body
                .payload
                .pointer("/agent_meta/supports_dynamic_mcp")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let timeout_seconds = body
                .payload
                .get("timeout_seconds")
                .and_then(Value::as_i64)
                .unwrap_or(300);

            if should_use_mcp_mode(retrieval_mode, supports_dynamic_mcp) {
                let lease = create_mcp_lease(
                    &state.pool,
                    &caller,
                    project_id,
                    &dataset_ids,
                    timeout_seconds + 600,
                )
                .await?;
                return Ok(Json(build_prepare_run_mcp_response(&lease)));
            }

            let prompt = body
                .payload
                .get("prompt")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if prompt.is_empty() {
                return Ok(Json(json!({})));
            }
            let top_k = config
                .get("top_k")
                .and_then(Value::as_u64)
                .unwrap_or(5)
                .clamp(1, 20) as usize;
            let records = retrieve_multiple_datasets(
                &state,
                &caller,
                &dataset_ids,
                prompt,
                top_k,
                None,
                None,
                "ai_chat",
            )
            .await?;
            Ok(Json(build_prepare_run_inject_response(&dataset_ids, &records)))
        }
        _ => Err(PluginError::not_found(format!(
            "知识库插件不支持服务调用：{service_name}.{}",
            body.method
        ))),
    }
}
