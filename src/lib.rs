pub mod auth;
pub mod cleanup;
pub mod config;
pub mod extractors;
pub mod indexing;
pub mod mcp;
pub mod rag;
pub mod security;
pub mod vector_store;

#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::{
    Json, Router,
    extract::{Multipart, Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, patch, post},
};
use chrono::{DateTime, Utc};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use sqlx::{PgPool, Row};
use tower::Layer;
use tower_http::cors::CorsLayer;
use tower_http::normalize_path::{NormalizePath, NormalizePathLayer};
use uuid::Uuid;

pub use crate::auth::{
    AuthenticatedCaller, PLUGIN_ID, PluginAccessPolicy, PluginActionRule, PluginError,
    decode_header_value, evaluate_action_permission, evaluate_plugin_access, parse_access_policy,
    verify_internal_token,
};
pub use crate::rag::{TextChunk, compute_hashed_embedding, cosine_similarity, split_text_chunks};

use crate::auth::{
    authenticate_http_caller, can_manage_dataset, list_user_project_ids, load_dataset_access_meta,
    require_dataset_manage, require_dataset_view, require_platform_permission,
    require_project_action,
};
use crate::cleanup::{internal_cleanup_preview, internal_cleanup_providers, internal_cleanup_run};
use crate::config::{
    SECRET_MASK, VectorStoreRuntimeConfig, encrypt_secret_text, internal_config_global_after_save,
    internal_config_global_serialize, internal_config_global_validate_and_split,
    load_global_config_with_secrets, load_runtime_global_config,
};
use crate::extractors::{
    SUPPORTED_FILE_EXTENSIONS, call_host_plugin_service, clean_text, extract_from_file,
};
use crate::indexing::{
    CallerForwardHeaders, index_document, index_single_segment, refresh_document_stats,
    remove_dataset_from_index, remove_document_from_index, remove_segment_from_index,
    spawn_index_document, spawn_reindex_dataset,
};
use crate::mcp::{internal_call_mcp, internal_service_call, stream_scoped_mcp};
use crate::rag::{
    DatasetRetrievalContext, built_in_metadata_fields, compute_text_hash, estimate_token_count,
    normalize_process_rule, normalized_retrieval_model, retrieve_dataset_from_pg,
    split_into_prepared_segments, split_texts_into_prepared_segments,
};
use crate::security::{
    delete_stored_file, resolve_stored_file, resolve_uploads_root, save_uploaded_file_bytes,
    validate_outbound_url,
};
use crate::vector_store::{VectorStore, embed_texts_remote};

const PLUGIN_VERSION: &str = env!("CARGO_PKG_VERSION");

pub struct KnowledgePluginState {
    pub pool: PgPool,
    pub http_client: reqwest::Client,
    pub host_url: String,
    pub internal_token: String,
    pub data_directory: Option<PathBuf>,
}

impl KnowledgePluginState {
    pub fn new(
        pool: PgPool,
        host_url: String,
        internal_token: String,
        data_directory: Option<PathBuf>,
    ) -> Self {
        Self {
            pool,
            http_client: reqwest::Client::new(),
            host_url,
            internal_token,
            data_directory,
        }
    }
}

pub fn format_user_avatar_url(user_id: i64, avatar_file: &str) -> String {
    let trimmed = avatar_file.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let file_name = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
    let stem = file_name
        .rsplit_once('.')
        .map(|(prefix, _)| prefix)
        .unwrap_or(file_name);
    let version = stem.rsplit('_').next().unwrap_or(stem);
    format!("/api/auth/users/{user_id}/avatar/?v={version}")
}

fn format_user_display_name(first_name: &str, username: &str) -> String {
    let trimmed_first = first_name.trim();
    if trimmed_first.is_empty() {
        username.to_string()
    } else {
        trimmed_first.to_string()
    }
}

pub fn compute_document_display_status(
    indexing_status: &str,
    enabled: bool,
    archived: bool,
    is_paused: bool,
) -> &'static str {
    if !matches!(indexing_status, "completed" | "error") && is_paused {
        return "paused";
    }
    match indexing_status {
        "waiting" => "queuing",
        "parsing" | "cleaning" | "splitting" | "indexing" => "indexing",
        "error" => "error",
        "completed" if archived => "archived",
        "completed" if !enabled => "disabled",
        _ => "available",
    }
}

pub fn normalize_gitlab_tree_response(branches_raw: &Value, tree_raw: &Value) -> Value {
    let branches: Vec<String> = if let Some(items) = branches_raw
        .get("branches")
        .and_then(Value::as_array)
        .or_else(|| branches_raw.as_array())
    {
        items
            .iter()
            .filter_map(|item| {
                item.as_str()
                    .or_else(|| item.get("name").and_then(Value::as_str))
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .map(str::to_string)
            })
            .collect()
    } else if let Some(items) = branches_raw.get("items").and_then(Value::as_array) {
        items
            .iter()
            .filter_map(|item| {
                item.as_str()
                    .or_else(|| item.get("name").and_then(Value::as_str))
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .map(str::to_string)
            })
            .collect()
    } else {
        Vec::new()
    };

    let raw_entries = tree_raw
        .get("entries")
        .and_then(Value::as_array)
        .or_else(|| tree_raw.get("items").and_then(Value::as_array))
        .or_else(|| tree_raw.as_array());

    let entries: Vec<Value> = raw_entries
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let object = item.as_object()?;
                    let path = object
                        .get("path")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    if path.is_empty() {
                        return None;
                    }
                    let name = object
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .unwrap_or_else(|| path.rsplit('/').next().unwrap_or(path));
                    let entry_type = object
                        .get("type")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .unwrap_or("blob");
                    Some(json!({
                        "path": path,
                        "name": name,
                        "type": entry_type
                    }))
                })
                .collect()
        })
        .unwrap_or_default();

    json!({
        "branches": branches,
        "entries": entries
    })
}

async fn serialize_dataset_by_id(
    pool: &PgPool,
    caller: &AuthenticatedCaller,
    dataset_id: Uuid,
) -> Result<Value, PluginError> {
    let row = sqlx::query(
        "SELECT d.id, d.project_id, COALESCE(p.name, '') AS project_name, d.name, d.description,
                d.provider, d.permission, d.is_shared, d.indexing_technique, d.doc_form,
                d.embedding_provider, d.embedding_model, d.vector_dimension, d.retrieval_model,
                d.built_in_field_enabled, d.enable_api, d.created_by_id::bigint AS created_by_id,
                d.created_at, d.updated_at,
                COALESCE(u.username, '') AS created_by_username,
                COALESCE(u.first_name, '') AS created_by_first_name,
                COALESCE(u.avatar_file, '') AS created_by_avatar_file,
                (SELECT COUNT(*)::bigint FROM public.knowledge_document doc
                 WHERE doc.dataset_id = d.id AND doc.archived = false) AS document_count,
                (SELECT COALESCE(SUM(doc.word_count), 0)::bigint FROM public.knowledge_document doc
                 WHERE doc.dataset_id = d.id AND doc.archived = false) AS word_count,
                eb.external_api_id,
                eb.external_knowledge_id,
                COALESCE(ea.name, '') AS external_api_name,
                COALESCE(ea.endpoint, '') AS external_api_endpoint
         FROM public.knowledge_dataset d
         LEFT JOIN public.projects_project p ON p.id = d.project_id
         LEFT JOIN public.users_user u ON u.id = d.created_by_id
         LEFT JOIN public.knowledge_external_binding eb ON eb.dataset_id = d.id
         LEFT JOIN public.knowledge_external_api ea ON ea.id = eb.external_api_id
         WHERE d.id = $1
         LIMIT 1",
    )
    .bind(dataset_id)
    .fetch_optional(pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询知识库详情失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("知识库不存在。"))?;

    let manageable_projects = list_user_project_ids(pool, caller, "knowledge.manage").await?;
    let meta = load_dataset_access_meta(pool, dataset_id).await?;
    let can_manage = can_manage_dataset(pool, caller, &meta, &manageable_projects).await?;
    Ok(serialize_dataset_row(&row, can_manage))
}

fn serialize_dataset_row(row: &sqlx::postgres::PgRow, can_manage: bool) -> Value {
    let id: Uuid = row.try_get("id").unwrap_or_else(|_| Uuid::nil());
    let provider: String = row.try_get("provider").unwrap_or_default();
    let indexing_technique: String = row.try_get("indexing_technique").unwrap_or_default();
    let stored_retrieval: Value = row
        .try_get("retrieval_model")
        .unwrap_or_else(|_| json!({}));
    let retrieval_model = normalized_retrieval_model(&indexing_technique, &stored_retrieval);
    let created_by_id: i64 = row.try_get("created_by_id").unwrap_or_default();
    let created_by_username: String = row.try_get("created_by_username").unwrap_or_default();
    let created_by_first_name: String = row.try_get("created_by_first_name").unwrap_or_default();
    let created_by_avatar_file: String = row.try_get("created_by_avatar_file").unwrap_or_default();

    let external_knowledge_info = if provider == "external" {
        row.try_get::<Option<Uuid>, _>("external_api_id")
            .ok()
            .flatten()
            .map(|api_id| {
                json!({
                    "external_knowledge_api_id": api_id.to_string(),
                    "external_knowledge_api_name": row.try_get::<String, _>("external_api_name").unwrap_or_default(),
                    "external_knowledge_api_endpoint": row.try_get::<String, _>("external_api_endpoint").unwrap_or_default(),
                    "external_knowledge_id": row.try_get::<Option<String>, _>("external_knowledge_id").ok().flatten().unwrap_or_default()
                })
            })
            .unwrap_or(Value::Null)
    } else {
        Value::Null
    };

    let created_at: Option<DateTime<Utc>> = row.try_get("created_at").ok();
    let updated_at: Option<DateTime<Utc>> = row.try_get("updated_at").ok();

    json!({
        "id": id.to_string(),
        "project_id": row.try_get::<i32, _>("project_id").unwrap_or_default(),
        "project_name": row.try_get::<String, _>("project_name").unwrap_or_default(),
        "name": row.try_get::<String, _>("name").unwrap_or_default(),
        "description": row.try_get::<String, _>("description").unwrap_or_default(),
        "provider": provider,
        "permission": row.try_get::<String, _>("permission").unwrap_or_default(),
        "is_shared": row.try_get::<bool, _>("is_shared").unwrap_or(false),
        "indexing_technique": indexing_technique,
        "doc_form": row.try_get::<String, _>("doc_form").unwrap_or_default(),
        "embedding_provider": row.try_get::<String, _>("embedding_provider").unwrap_or_default(),
        "embedding_model": row.try_get::<String, _>("embedding_model").unwrap_or_default(),
        "vector_dimension": row.try_get::<Option<i32>, _>("vector_dimension").ok().flatten(),
        "retrieval_model": retrieval_model,
        "built_in_field_enabled": row.try_get::<bool, _>("built_in_field_enabled").unwrap_or(false),
        "enable_api": row.try_get::<bool, _>("enable_api").unwrap_or(true),
        "document_count": row.try_get::<i64, _>("document_count").unwrap_or(0),
        "word_count": row.try_get::<i64, _>("word_count").unwrap_or(0),
        "external_knowledge_info": external_knowledge_info,
        "can_manage": can_manage,
        "created_by": {
            "id": created_by_id,
            "username": created_by_username,
            "display_name": format_user_display_name(&created_by_first_name, &created_by_username),
            "avatar_url": format_user_avatar_url(created_by_id, &created_by_avatar_file)
        },
        "created_at": created_at.map(|value| value.to_rfc3339()),
        "updated_at": updated_at.map(|value| value.to_rfc3339())
    })
}

fn serialize_document_row(row: &sqlx::postgres::PgRow) -> Value {
    let id: Uuid = row.try_get("id").unwrap_or_else(|_| Uuid::nil());
    let dataset_id: Uuid = row.try_get("dataset_id").unwrap_or_else(|_| Uuid::nil());
    let indexing_status: String = row.try_get("indexing_status").unwrap_or_default();
    let enabled: bool = row.try_get("enabled").unwrap_or(true);
    let archived: bool = row.try_get("archived").unwrap_or(false);
    let is_paused: bool = row.try_get("is_paused").unwrap_or(false);
    let display_status =
        compute_document_display_status(&indexing_status, enabled, archived, is_paused);

    let process_rule = row
        .try_get::<Option<Uuid>, _>("process_rule_id")
        .ok()
        .flatten()
        .map(|rule_id| {
            let rule_created_at: Option<DateTime<Utc>> =
                row.try_get("process_rule_created_at").ok().flatten();
            json!({
                "id": rule_id.to_string(),
                "mode": row.try_get::<Option<String>, _>("process_rule_mode").ok().flatten().unwrap_or_default(),
                "rules": row.try_get::<Option<Value>, _>("process_rule_rules").ok().flatten().unwrap_or_else(|| json!({})),
                "created_at": rule_created_at.map(|value| value.to_rfc3339())
            })
        })
        .unwrap_or(Value::Null);

    let created_by_id: i64 = row.try_get("created_by_id").unwrap_or_default();
    let created_by_username: String = row.try_get("created_by_username").unwrap_or_default();
    let created_by_first_name: String = row.try_get("created_by_first_name").unwrap_or_default();
    let created_by_avatar_file: String = row.try_get("created_by_avatar_file").unwrap_or_default();
    let last_synced_at: Option<DateTime<Utc>> = row.try_get("last_synced_at").ok().flatten();
    let completed_at: Option<DateTime<Utc>> = row.try_get("completed_at").ok().flatten();
    let created_at: Option<DateTime<Utc>> = row.try_get("created_at").ok();
    let updated_at: Option<DateTime<Utc>> = row.try_get("updated_at").ok();

    json!({
        "id": id.to_string(),
        "dataset_id": dataset_id.to_string(),
        "position": row.try_get::<i32, _>("position").unwrap_or(1),
        "batch": row.try_get::<String, _>("batch").unwrap_or_default(),
        "name": row.try_get::<String, _>("name").unwrap_or_default(),
        "data_source_type": row.try_get::<String, _>("data_source_type").unwrap_or_default(),
        "data_source_info": row.try_get::<Value, _>("data_source_info").unwrap_or_else(|_| json!({})),
        "doc_form": row.try_get::<String, _>("doc_form").unwrap_or_default(),
        "indexing_status": indexing_status,
        "display_status": display_status,
        "word_count": row.try_get::<i32, _>("word_count").unwrap_or(0),
        "tokens": row.try_get::<i32, _>("tokens").unwrap_or(0),
        "indexing_latency": row.try_get::<Option<f64>, _>("indexing_latency").ok().flatten(),
        "enabled": enabled,
        "archived": archived,
        "is_paused": is_paused,
        "error": row.try_get::<String, _>("error").unwrap_or_default(),
        "doc_metadata": row.try_get::<Value, _>("doc_metadata").unwrap_or_else(|_| json!({})),
        "segment_count": row.try_get::<i64, _>("segment_count").unwrap_or(0),
        "hit_count": row.try_get::<i64, _>("hit_count").unwrap_or(0),
        "process_rule": process_rule,
        "created_by": {
            "id": created_by_id,
            "username": created_by_username,
            "display_name": format_user_display_name(&created_by_first_name, &created_by_username),
            "avatar_url": format_user_avatar_url(created_by_id, &created_by_avatar_file)
        },
        "last_synced_at": last_synced_at.map(|value| value.to_rfc3339()),
        "completed_at": completed_at.map(|value| value.to_rfc3339()),
        "created_at": created_at.map(|value| value.to_rfc3339()),
        "updated_at": updated_at.map(|value| value.to_rfc3339())
    })
}

async fn serialize_document_by_id(
    pool: &PgPool,
    dataset_id: Uuid,
    document_id: Uuid,
) -> Result<Value, PluginError> {
    let row = sqlx::query(
        "SELECT d.id, d.dataset_id, d.position, d.batch, d.name, d.data_source_type,
                d.data_source_info, d.doc_form, d.indexing_status, d.word_count, d.tokens,
                d.indexing_latency, d.enabled, d.archived, d.is_paused, d.error, d.doc_metadata,
                d.created_by_id::bigint AS created_by_id, d.process_rule_id,
                d.last_synced_at, d.completed_at, d.created_at, d.updated_at,
                pr.mode AS process_rule_mode, pr.rules AS process_rule_rules,
                pr.created_at AS process_rule_created_at,
                COALESCE(u.username, '') AS created_by_username,
                COALESCE(u.first_name, '') AS created_by_first_name,
                COALESCE(u.avatar_file, '') AS created_by_avatar_file,
                (SELECT COUNT(*)::bigint FROM public.knowledge_segment s WHERE s.document_id = d.id) AS segment_count,
                (SELECT COALESCE(SUM(s.hit_count), 0)::bigint FROM public.knowledge_segment s WHERE s.document_id = d.id) AS hit_count
         FROM public.knowledge_document d
         LEFT JOIN public.knowledge_process_rule pr ON pr.id = d.process_rule_id
         LEFT JOIN public.users_user u ON u.id = d.created_by_id
         WHERE d.id = $1 AND d.dataset_id = $2
         LIMIT 1",
    )
    .bind(document_id)
    .bind(dataset_id)
    .fetch_optional(pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询知识库文档失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("文档不存在。"))?;

    Ok(serialize_document_row(&row))
}

fn serialize_child_chunk_row(row: &sqlx::postgres::PgRow) -> Value {
    let id: Uuid = row.try_get("id").unwrap_or_else(|_| Uuid::nil());
    let segment_id: Uuid = row.try_get("segment_id").unwrap_or_else(|_| Uuid::nil());
    let created_at: Option<DateTime<Utc>> = row.try_get("created_at").ok();
    let updated_at: Option<DateTime<Utc>> = row.try_get("updated_at").ok();
    json!({
        "id": id.to_string(),
        "segment_id": segment_id.to_string(),
        "position": row.try_get::<i32, _>("position").unwrap_or(1),
        "content": row.try_get::<String, _>("content").unwrap_or_default(),
        "word_count": row.try_get::<i32, _>("word_count").unwrap_or(0),
        "chunk_type": row.try_get::<String, _>("chunk_type").unwrap_or_else(|_| "automatic".to_string()),
        "created_at": created_at.map(|value| value.to_rfc3339()),
        "updated_at": updated_at.map(|value| value.to_rfc3339())
    })
}

fn serialize_segment_row(row: &sqlx::postgres::PgRow, child_chunks: Vec<Value>) -> Value {
    let id: Uuid = row.try_get("id").unwrap_or_else(|_| Uuid::nil());
    let dataset_id: Uuid = row.try_get("dataset_id").unwrap_or_else(|_| Uuid::nil());
    let document_id: Uuid = row.try_get("document_id").unwrap_or_else(|_| Uuid::nil());
    let created_at: Option<DateTime<Utc>> = row.try_get("created_at").ok();
    let updated_at: Option<DateTime<Utc>> = row.try_get("updated_at").ok();
    json!({
        "id": id.to_string(),
        "dataset_id": dataset_id.to_string(),
        "document_id": document_id.to_string(),
        "position": row.try_get::<i32, _>("position").unwrap_or(1),
        "content": row.try_get::<String, _>("content").unwrap_or_default(),
        "answer": row.try_get::<String, _>("answer").unwrap_or_default(),
        "word_count": row.try_get::<i32, _>("word_count").unwrap_or(0),
        "tokens": row.try_get::<i32, _>("tokens").unwrap_or(0),
        "keywords": row.try_get::<Value, _>("keywords").unwrap_or_else(|_| json!([])),
        "enabled": row.try_get::<bool, _>("enabled").unwrap_or(true),
        "status": row.try_get::<String, _>("status").unwrap_or_else(|_| "completed".to_string()),
        "hit_count": row.try_get::<i32, _>("hit_count").unwrap_or(0),
        "error": row.try_get::<String, _>("error").unwrap_or_default(),
        "child_chunks": child_chunks,
        "created_at": created_at.map(|value| value.to_rfc3339()),
        "updated_at": updated_at.map(|value| value.to_rfc3339())
    })
}

async fn serialize_segment_by_id(
    pool: &PgPool,
    dataset_id: Uuid,
    document_id: Uuid,
    segment_id: Uuid,
) -> Result<Value, PluginError> {
    let row = sqlx::query(
        "SELECT id, dataset_id, document_id, position, content, answer, word_count, tokens,
                keywords, enabled, status, hit_count, error, created_at, updated_at
         FROM public.knowledge_segment
         WHERE id = $1 AND dataset_id = $2 AND document_id = $3
         LIMIT 1",
    )
    .bind(segment_id)
    .bind(dataset_id)
    .bind(document_id)
    .fetch_optional(pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询分段详情失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("分段不存在。"))?;

    let child_rows = sqlx::query(
        "SELECT id, segment_id, position, content, word_count, chunk_type, created_at, updated_at
         FROM public.knowledge_child_chunk
         WHERE segment_id = $1
         ORDER BY position ASC, created_at ASC",
    )
    .bind(segment_id)
    .fetch_all(pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询子分段失败：{error}")))?;
    let children: Vec<Value> = child_rows.iter().map(serialize_child_chunk_row).collect();
    Ok(serialize_segment_row(&row, children))
}

pub fn build_router(state: Arc<KnowledgePluginState>) -> Router {
    Router::new()
        .route("/_internal/health", get(internal_health))
        .route("/_internal/manifest", get(internal_manifest))
        .route(
            "/_internal/config/global/serialize",
            post(internal_config_global_serialize),
        )
        .route(
            "/_internal/config/global/validate_and_split",
            post(internal_config_global_validate_and_split),
        )
        .route(
            "/_internal/config/global/after_save",
            post(internal_config_global_after_save),
        )
        .route(
            "/_internal/cleanup/providers",
            get(internal_cleanup_providers),
        )
        .route("/_internal/cleanup/preview", post(internal_cleanup_preview))
        .route("/_internal/cleanup/run", post(internal_cleanup_run))
        .route("/_internal/mcp/{tool_name}/call", post(internal_call_mcp))
        .route(
            "/_internal/services/{service_name}/call",
            post(internal_service_call),
        )
        .route("/api/knowledge/options", get(get_options))
        .route("/api/knowledge/files/upload", post(upload_file))
        .route(
            "/api/knowledge/datasets/indexing-estimate",
            post(estimate_indexing),
        )
        .route(
            "/api/knowledge/datasets",
            get(list_datasets).post(create_dataset),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}",
            get(get_dataset)
                .patch(update_dataset)
                .delete(delete_dataset),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/permissions",
            get(get_permissions).put(put_permissions),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents",
            get(list_documents),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/create-by-text",
            post(create_document_by_text),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/create-by-file",
            post(create_documents_by_file),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/create-by-feishu",
            post(create_documents_by_feishu),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/create-by-gitlab",
            post(create_documents_by_gitlab),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/create-by-web",
            post(create_documents_by_web),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/metadata",
            post(batch_update_document_metadata),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/batch/{batch}/indexing-status",
            get(get_batch_indexing_status),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/{document_id}",
            get(get_document)
                .patch(update_document)
                .delete(delete_document),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/{document_id}/action",
            post(document_action),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/{document_id}/segments",
            get(list_segments).post(create_segment),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/{document_id}/segments/{segment_id}",
            patch(update_segment).delete(delete_segment),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/{document_id}/segments/{segment_id}/child-chunks",
            get(list_child_chunks).post(create_child_chunk),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/{document_id}/segments/{segment_id}/child-chunks/{child_id}",
            patch(update_child_chunk).delete(delete_child_chunk),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/metadata",
            get(list_metadata).post(create_metadata),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/metadata/{field_id}",
            patch(update_metadata).delete(delete_metadata),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/hit-testing",
            post(hit_testing),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/retrieve",
            post(hit_testing),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/queries",
            get(list_queries),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/query-logs",
            get(list_queries),
        )
        .route(
            "/api/knowledge/external-apis",
            get(list_external_apis).post(create_external_api),
        )
        .route(
            "/api/knowledge/external-apis/{api_id}",
            patch(update_external_api).delete(delete_external_api),
        )
        .route(
            "/api/knowledge/external-datasets",
            post(create_external_dataset),
        )
        .route(
            "/api/knowledge/sources/gitlab/repositories",
            get(list_gitlab_repositories),
        )
        .route("/api/knowledge/sources/gitlab/tree", get(list_gitlab_tree))
        .route(
            "/api/knowledge/sources/feishu/wiki-children",
            get(list_feishu_wiki_children),
        )
        .route(
            "/api/knowledge/admin/test-embedding",
            post(admin_test_embedding),
        )
        .route("/api/knowledge/admin/test-rerank", post(admin_test_rerank))
        .route(
            "/api/knowledge/admin/test-vector-store",
            post(admin_test_vector_store),
        )
        .route("/api/public/knowledge/retrieval", post(public_retrieval))
        .route(
            "/api/stream/knowledge/mcp/{lease_id}",
            post(stream_scoped_mcp),
        )
        .layer(CorsLayer::permissive())
        .with_state(state)
}

pub fn build_service(state: Arc<KnowledgePluginState>) -> NormalizePath<Router> {
    NormalizePathLayer::trim_trailing_slash().layer(build_router(state))
}

async fn internal_health() -> Json<Value> {
    Json(json!({ "ok": true, "plugin_id": PLUGIN_ID, "version": PLUGIN_VERSION }))
}

async fn internal_manifest(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, PluginError> {
    verify_internal_token(&headers, &state.internal_token)?;
    let manifest: Value = serde_json::from_str(include_str!("../plugin.json"))
        .map_err(|error| PluginError::internal(format!("解析插件清单失败：{error}")))?;
    Ok(Json(manifest))
}

async fn get_options(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let viewable_project_ids = list_user_project_ids(&state.pool, &caller, "knowledge.view").await?;
    let manageable_project_ids =
        list_user_project_ids(&state.pool, &caller, "knowledge.manage").await?;
    let viewable_list: Vec<i64> = viewable_project_ids.iter().map(|id| i64::from(*id)).collect();

    let project_rows = if viewable_list.is_empty() {
        Vec::new()
    } else {
        sqlx::query(
            "SELECT id::bigint AS id, name
             FROM public.projects_project
             WHERE id = ANY($1)
             ORDER BY id ASC",
        )
        .bind(&viewable_list)
        .fetch_all(&state.pool)
        .await
        .map_err(|error| PluginError::internal(format!("查询项目列表失败：{error}")))?
    };

    let projects: Vec<Value> = project_rows
        .into_iter()
        .map(|row| {
            let id: i64 = row.try_get("id").unwrap_or_default();
            json!({
                "id": id,
                "name": row.try_get::<String, _>("name").unwrap_or_default(),
                "can_manage": manageable_project_ids.contains(&(id as i32))
            })
        })
        .collect();

    let (config, _) = load_global_config_with_secrets(&state).await?;
    let vector_backend = config
        .pointer("/vector_store/backend")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .unwrap_or("pg_builtin");

    let summarize_providers = |key: &str| -> Vec<Value> {
        config
            .get(key)
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter(|item| item.get("enabled").and_then(Value::as_bool).unwrap_or(true))
                    .map(|item| {
                        json!({
                            "id": item.get("id").and_then(Value::as_str).unwrap_or(""),
                            "name": item.get("name").and_then(Value::as_str).unwrap_or(""),
                            "models": item.get("models").cloned().unwrap_or_else(|| json!([])),
                            "enabled": item.get("enabled").and_then(Value::as_bool).unwrap_or(true)
                        })
                    })
                    .collect()
            })
            .unwrap_or_default()
    };

    let integration_rows = sqlx::query(
        "SELECT plugin_id, enabled
         FROM public.plugin_system_installedplugin
         WHERE plugin_id IN ('feishu', 'gitlab')",
    )
    .fetch_all(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询集成插件状态失败：{error}")))?;
    let mut feishu_enabled = false;
    let mut gitlab_enabled = false;
    for row in integration_rows {
        let plugin_id: String = row.try_get("plugin_id").unwrap_or_default();
        let enabled: bool = row.try_get("enabled").unwrap_or(false);
        if plugin_id == "feishu" {
            feishu_enabled = enabled;
        } else if plugin_id == "gitlab" {
            gitlab_enabled = enabled;
        }
    }

    let max_upload_file_mb = config
        .get("max_upload_file_mb")
        .and_then(Value::as_i64)
        .unwrap_or(30);

    Ok(Json(json!({
        "projects": projects,
        "vector_backend": vector_backend,
        "embedding_providers": summarize_providers("embedding_providers"),
        "rerank_providers": summarize_providers("rerank_providers"),
        "default_embedding_provider": config.get("default_embedding_provider").and_then(Value::as_str).unwrap_or(""),
        "default_embedding_model": config.get("default_embedding_model").and_then(Value::as_str).unwrap_or(""),
        "default_rerank_provider": config.get("default_rerank_provider").and_then(Value::as_str).unwrap_or(""),
        "default_rerank_model": config.get("default_rerank_model").and_then(Value::as_str).unwrap_or(""),
        "integrations": {
            "feishu_docs": feishu_enabled,
            "gitlab_repositories": gitlab_enabled
        },
        "max_upload_file_mb": max_upload_file_mb
    })))
}

async fn upload_file(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Result<(StatusCode, Json<Value>), PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let runtime_config = load_runtime_global_config(&state).await?;
    let max_mb = runtime_config.max_upload_file_mb;
    let max_bytes = (max_mb * 1024 * 1024) as usize;

    let mut dataset_scope = "staging".to_string();
    let mut uploaded_name = String::new();
    let mut uploaded_bytes: Option<Vec<u8>> = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|error| PluginError::bad_request(format!("读取上传表单失败：{error}")))?
    {
        let field_name = field.name().unwrap_or("").to_string();
        if field_name == "dataset_id" {
            let text = field.text().await.unwrap_or_default();
            if !text.trim().is_empty() {
                dataset_scope = text.trim().to_string();
            }
        } else if field_name == "file" {
            uploaded_name = field
                .file_name()
                .unwrap_or("upload.txt")
                .trim()
                .to_string();
            let data = field
                .bytes()
                .await
                .map_err(|error| PluginError::bad_request(format!("读取上传文件内容失败：{error}")))?;
            if data.len() > max_bytes {
                return Err(PluginError::bad_request(format!(
                    "文件体积超过限制（最大 {max_mb} MB）。"
                )));
            }
            uploaded_bytes = Some(data.to_vec());
        }
    }

    if let Ok(dataset_id) = Uuid::parse_str(&dataset_scope) {
        let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;
    } else if !caller.is_platform_owner() {
        let manageable_projects =
            list_user_project_ids(&state.pool, &caller, "knowledge.manage").await?;
        if manageable_projects.is_empty() {
            return Err(PluginError::forbidden("当前用户没有上传知识库文件的权限。"));
        }
    }

    let bytes = uploaded_bytes.ok_or_else(|| PluginError::bad_request("请选择需要上传的文件。"))?;
    let extension = uploaded_name
        .rsplit_once('.')
        .map(|(_, suffix)| format!(".{}", suffix.to_ascii_lowercase()))
        .unwrap_or_default();
    if !SUPPORTED_FILE_EXTENSIONS.contains(&extension.as_str()) {
        return Err(PluginError::bad_request(format!(
            "不支持的文件格式 {extension}。"
        )));
    }

    let root = resolve_uploads_root(state.data_directory.as_deref())
        .map_err(PluginError::internal)?;
    let saved = save_uploaded_file_bytes(&root, &dataset_scope, &uploaded_name, &bytes)
        .map_err(PluginError::bad_request)?;

    Ok((
        StatusCode::CREATED,
        Json(json!({
            "file_id": saved.file_id,
            "file_name": saved.file_name,
            "relative_path": saved.relative_path,
            "extension": saved.extension,
            "size_bytes": saved.size_bytes
        })),
    ))
}

async fn estimate_indexing(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    if let Some(raw_dataset_id) = payload
        .get("dataset_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        let dataset_id = Uuid::parse_str(raw_dataset_id)
            .map_err(|_| PluginError::bad_request("无效的 dataset_id。"))?;
        let _ = require_dataset_view(&state.pool, &caller, dataset_id).await?;
    }

    let doc_form = payload
        .get("doc_form")
        .and_then(Value::as_str)
        .unwrap_or("text_model")
        .trim();
    let normalized_rule = normalize_process_rule(payload.get("process_rule"), doc_form);
    let preview_limit = payload
        .get("preview_limit")
        .and_then(Value::as_u64)
        .unwrap_or(20)
        .clamp(1, 100) as usize;

    let (raw_texts, parsed_qa) = if let Some(relative_path) = payload
        .get("relative_path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        let root = resolve_uploads_root(state.data_directory.as_deref())
            .map_err(PluginError::internal)?;
        let stored_path = resolve_stored_file(&root, relative_path)
            .map_err(PluginError::bad_request)?;
        let extracted = extract_from_file(&stored_path, doc_form)
            .map_err(PluginError::bad_request)?;
        (extracted.texts, extracted.qa_pairs)
    } else {
        let raw_text = payload
            .get("text")
            .or_else(|| payload.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let texts = if raw_text.trim().is_empty() {
            Vec::new()
        } else {
            vec![raw_text.to_string()]
        };
        let qa_pairs: Vec<(String, String)> = payload
            .get("qa_pairs")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| {
                        let question = item.get("question")?.as_str()?.trim().to_string();
                        if question.is_empty() {
                            return None;
                        }
                        let answer = item
                            .get("answer")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        Some((question, answer))
                    })
                    .collect()
            })
            .unwrap_or_default();
        (texts, qa_pairs)
    };

    let cleaned_texts: Vec<String> = raw_texts
        .iter()
        .filter(|text| !text.trim().is_empty())
        .map(|text| clean_text(text, Some(&normalized_rule)))
        .filter(|text| !text.trim().is_empty())
        .collect();
    let cleaned_qa: Vec<(String, String)> = parsed_qa
        .iter()
        .map(|(question, answer)| {
            (
                clean_text(question, Some(&normalized_rule)),
                clean_text(answer, Some(&normalized_rule)),
            )
        })
        .filter(|(question, _)| !question.trim().is_empty())
        .collect();

    let all_segments = split_texts_into_prepared_segments(
        &cleaned_texts,
        doc_form,
        &normalized_rule,
        &cleaned_qa,
        None,
    );
    let total_segments = all_segments.len();
    let total_words: i64 = all_segments
        .iter()
        .map(|segment| i64::from(segment.word_count))
        .sum();
    let total_tokens: i64 = all_segments
        .iter()
        .map(|segment| i64::from(segment.tokens))
        .sum();
    let preview: Vec<Value> = all_segments
        .into_iter()
        .take(preview_limit)
        .map(|segment| {
            json!({
                "position": segment.position,
                "content": segment.content,
                "answer": segment.answer,
                "word_count": segment.word_count,
                "tokens": segment.tokens,
                "child_chunks": segment.child_chunks.into_iter().map(|child| json!({
                    "position": child.position,
                    "content": child.content,
                    "word_count": child.word_count
                })).collect::<Vec<_>>()
            })
        })
        .collect();

    Ok(Json(json!({
        "total_segments": total_segments,
        "total_words": total_words,
        "total_tokens": total_tokens,
        "preview": preview
    })))
}

#[derive(Deserialize)]
struct DatasetListQuery {
    project_id: Option<String>,
    scope: Option<String>,
    keyword: Option<String>,
}

pub async fn query_accessible_datasets(
    pool: &PgPool,
    caller: &AuthenticatedCaller,
    project_id: Option<i32>,
    scope: &str,
    keyword: &str,
) -> Result<Vec<Value>, PluginError> {
    let include_shared = scope != "project";
    let effective_project_id = if matches!(scope, "all" | "project") {
        project_id
    } else {
        None
    };
    let pattern = if keyword.trim().is_empty() {
        None
    } else {
        Some(format!("%{}%", keyword.trim()))
    };
    let only_shared = scope == "shared";
    let only_external = scope == "external";

    let viewable_projects = list_user_project_ids(pool, caller, "knowledge.view").await?;
    let manageable_projects = list_user_project_ids(pool, caller, "knowledge.manage").await?;

    let rows = sqlx::query(
        "SELECT d.id, d.project_id, COALESCE(p.name, '') AS project_name, d.name, d.description,
                d.provider, d.permission, d.is_shared, d.indexing_technique, d.doc_form,
                d.embedding_provider, d.embedding_model, d.vector_dimension, d.retrieval_model,
                d.built_in_field_enabled, d.enable_api, d.created_by_id::bigint AS created_by_id,
                d.created_at, d.updated_at,
                COALESCE(u.username, '') AS created_by_username,
                COALESCE(u.first_name, '') AS created_by_first_name,
                COALESCE(u.avatar_file, '') AS created_by_avatar_file,
                (SELECT COUNT(*)::bigint FROM public.knowledge_document doc
                 WHERE doc.dataset_id = d.id AND doc.archived = false) AS document_count,
                (SELECT COALESCE(SUM(doc.word_count), 0)::bigint FROM public.knowledge_document doc
                 WHERE doc.dataset_id = d.id AND doc.archived = false) AS word_count,
                eb.external_api_id,
                eb.external_knowledge_id,
                COALESCE(ea.name, '') AS external_api_name,
                COALESCE(ea.endpoint, '') AS external_api_endpoint
         FROM public.knowledge_dataset d
         LEFT JOIN public.projects_project p ON p.id = d.project_id
         LEFT JOIN public.users_user u ON u.id = d.created_by_id
         LEFT JOIN public.knowledge_external_binding eb ON eb.dataset_id = d.id
         LEFT JOIN public.knowledge_external_api ea ON ea.id = eb.external_api_id
         WHERE ($1::int4 IS NULL OR d.project_id = $1 OR ($2::bool AND d.is_shared = true))
           AND (NOT $3::bool OR d.is_shared = true)
           AND (NOT $4::bool OR d.provider = 'external')
           AND ($5::text IS NULL OR d.name ILIKE $5 OR d.description ILIKE $5)
         ORDER BY d.updated_at DESC",
    )
    .bind(effective_project_id)
    .bind(include_shared)
    .bind(only_shared)
    .bind(only_external)
    .bind(&pattern)
    .fetch_all(pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询知识库列表失败：{error}")))?;

    let explicit_ids: HashSet<Uuid> = if caller.is_platform_owner() {
        HashSet::new()
    } else {
        sqlx::query_scalar::<_, Uuid>(
            "SELECT dataset_id FROM public.knowledge_dataset_permission WHERE user_id = $1",
        )
        .bind(caller.id)
        .fetch_all(pool)
        .await
        .map_err(|error| PluginError::internal(format!("查询知识库授权列表失败：{error}")))?
        .into_iter()
        .collect()
    };

    let has_any_viewable = !viewable_projects.is_empty();
    let mut items = Vec::new();
    for row in rows {
        let id: Uuid = row.try_get("id").unwrap_or_else(|_| Uuid::nil());
        let row_project_id: i32 = row.try_get("project_id").unwrap_or_default();
        let permission: String = row.try_get("permission").unwrap_or_default();
        let is_shared: bool = row.try_get("is_shared").unwrap_or(false);
        let created_by_id: i64 = row.try_get("created_by_id").unwrap_or_default();

        let can_view = if caller.is_platform_owner() || created_by_id == caller.id {
            true
        } else if permission == "only_me" {
            false
        } else if permission == "partial_members" {
            explicit_ids.contains(&id) || (include_shared && is_shared && has_any_viewable)
        } else {
            viewable_projects.contains(&row_project_id)
                || (include_shared && is_shared && has_any_viewable)
        };
        if !can_view {
            continue;
        }
        let can_manage = if caller.is_platform_owner() || created_by_id == caller.id {
            true
        } else {
            manageable_projects.contains(&row_project_id)
                && match permission.as_str() {
                    "only_me" => false,
                    "partial_members" => explicit_ids.contains(&id),
                    _ => true,
                }
        };
        items.push(serialize_dataset_row(&row, can_manage));
    }
    Ok(items)
}

async fn list_datasets(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Query(query): Query<DatasetListQuery>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let project_id = match query
        .project_id
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        Some(raw) => Some(
            raw.parse::<i32>()
                .map_err(|_| PluginError::bad_request("无效的 project_id。"))?,
        ),
        None => None,
    };
    let scope = query.scope.as_deref().unwrap_or("all").trim();
    let keyword = query.keyword.as_deref().unwrap_or("").trim();
    let items =
        query_accessible_datasets(&state.pool, &caller, project_id, scope, keyword).await?;
    Ok(Json(Value::Array(items)))
}

async fn create_dataset(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Result<(StatusCode, Json<Value>), PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let project_id = payload
        .get("project_id")
        .and_then(|value| {
            value
                .as_i64()
                .or_else(|| value.as_str().and_then(|text| text.trim().parse::<i64>().ok()))
        })
        .ok_or_else(|| PluginError::bad_request("无效的 project_id。"))? as i32;
    require_project_action(&state.pool, &caller, project_id, "knowledge.manage").await?;

    let name = payload
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if name.is_empty() {
        return Err(PluginError::bad_request("知识库名称不能为空。"));
    }
    let permission = payload
        .get("permission")
        .and_then(Value::as_str)
        .unwrap_or("project_members")
        .trim();
    if !matches!(permission, "only_me" | "project_members" | "partial_members") {
        return Err(PluginError::bad_request("无效的权限范围。"));
    }
    let indexing_technique = payload
        .get("indexing_technique")
        .and_then(Value::as_str)
        .unwrap_or("economy")
        .trim();
    if !matches!(indexing_technique, "high_quality" | "economy") {
        return Err(PluginError::bad_request("无效的索引模式。"));
    }
    let doc_form = payload
        .get("doc_form")
        .and_then(Value::as_str)
        .unwrap_or("text_model")
        .trim();
    if !matches!(doc_form, "text_model" | "hierarchical_model" | "qa_model") {
        return Err(PluginError::bad_request("无效的分段结构模式。"));
    }

    let mut embedding_provider = payload
        .get("embedding_provider")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let mut embedding_model = payload
        .get("embedding_model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if indexing_technique == "high_quality" {
        let (config, _) = load_global_config_with_secrets(&state).await?;
        if embedding_provider.is_empty() {
            embedding_provider = config
                .get("default_embedding_provider")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
        }
        if embedding_model.is_empty() {
            embedding_model = config
                .get("default_embedding_model")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
        }
        if embedding_provider.is_empty() {
            return Err(PluginError::bad_request(
                "高质量索引模式需要选择 Embedding 模型源，请先在全局设置中配置知识库引擎。",
            ));
        }
    }

    let dataset_id = Uuid::now_v7();
    let truncated_name: String = name.chars().take(255).collect();
    let description = payload
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let is_shared = payload
        .get("is_shared")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let retrieval_model = payload
        .get("retrieval_model")
        .filter(|value| value.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}));
    let built_in_field_enabled = payload
        .get("built_in_field_enabled")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let enable_api = payload
        .get("enable_api")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let _ = sqlx::query(
        "INSERT INTO public.knowledge_dataset
         (id, project_id, name, description, provider, permission, is_shared,
          indexing_technique, doc_form, embedding_provider, embedding_model, vector_dimension,
          retrieval_model, built_in_field_enabled, enable_api, created_by_id, updated_by_id,
          created_at, updated_at)
         VALUES ($1, $2, $3, $4, 'vendor', $5, $6, $7, $8, $9, $10, NULL, $11, $12, $13, $14, $14, NOW(), NOW())",
    )
    .bind(dataset_id)
    .bind(project_id)
    .bind(&truncated_name)
    .bind(&description)
    .bind(permission)
    .bind(is_shared)
    .bind(indexing_technique)
    .bind(doc_form)
    .bind(&embedding_provider)
    .bind(&embedding_model)
    .bind(&retrieval_model)
    .bind(built_in_field_enabled)
    .bind(enable_api)
    .bind(caller.id)
    .execute(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("创建知识库失败：{error}")))?;

    let serialized = serialize_dataset_by_id(&state.pool, &caller, dataset_id).await?;
    Ok((StatusCode::CREATED, Json(serialized)))
}

async fn get_dataset(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_view(&state.pool, &caller, dataset_id).await?;
    let serialized = serialize_dataset_by_id(&state.pool, &caller, dataset_id).await?;
    Ok(Json(serialized))
}

async fn update_dataset(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;

    let current = sqlx::query(
        "SELECT name, description, provider, permission, is_shared, indexing_technique,
                embedding_provider, embedding_model, retrieval_model,
                built_in_field_enabled, enable_api
         FROM public.knowledge_dataset
         WHERE id = $1
         LIMIT 1",
    )
    .bind(dataset_id)
    .fetch_one(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询知识库失败：{error}")))?;

    let provider: String = current.try_get("provider").unwrap_or_default();
    let mut name: String = current.try_get("name").unwrap_or_default();
    let mut description: String = current.try_get("description").unwrap_or_default();
    let mut permission: String = current.try_get("permission").unwrap_or_default();
    let mut is_shared: bool = current.try_get("is_shared").unwrap_or(false);
    let mut indexing_technique: String = current.try_get("indexing_technique").unwrap_or_default();
    let mut embedding_provider: String = current.try_get("embedding_provider").unwrap_or_default();
    let mut embedding_model: String = current.try_get("embedding_model").unwrap_or_default();
    let mut retrieval_model: Value = current
        .try_get("retrieval_model")
        .unwrap_or_else(|_| json!({}));
    let mut built_in_field_enabled: bool =
        current.try_get("built_in_field_enabled").unwrap_or(false);
    let mut enable_api: bool = current.try_get("enable_api").unwrap_or(true);
    let mut needs_reindex = false;

    if let Some(raw_name) = payload.get("name").and_then(Value::as_str) {
        let trimmed = raw_name.trim();
        if trimmed.is_empty() {
            return Err(PluginError::bad_request("知识库名称不能为空。"));
        }
        name = trimmed.chars().take(255).collect();
    }
    if let Some(raw_description) = payload.get("description").and_then(Value::as_str) {
        description = raw_description.trim().to_string();
    }
    if let Some(raw_permission) = payload.get("permission").and_then(Value::as_str) {
        let cleaned = raw_permission.trim();
        if !matches!(cleaned, "only_me" | "project_members" | "partial_members") {
            return Err(PluginError::bad_request("无效的权限范围。"));
        }
        permission = cleaned.to_string();
    }
    if let Some(flag) = payload.get("is_shared").and_then(Value::as_bool) {
        is_shared = flag;
    }
    if let Some(flag) = payload
        .get("built_in_field_enabled")
        .and_then(Value::as_bool)
    {
        built_in_field_enabled = flag;
    }
    if let Some(flag) = payload.get("enable_api").and_then(Value::as_bool) {
        enable_api = flag;
    }
    if let Some(override_retrieval) = payload.get("retrieval_model").and_then(Value::as_object) {
        let mut merged = normalized_retrieval_model(&indexing_technique, &retrieval_model);
        if let Some(map) = merged.as_object_mut() {
            for (key, value) in override_retrieval {
                map.insert(key.clone(), value.clone());
            }
        }
        retrieval_model = merged;
    }

    if payload.get("indexing_technique").is_some()
        || payload.get("embedding_provider").is_some()
        || payload.get("embedding_model").is_some()
    {
        let next_technique = payload
            .get("indexing_technique")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or(&indexing_technique)
            .to_string();
        if !matches!(next_technique.as_str(), "high_quality" | "economy") {
            return Err(PluginError::bad_request("无效的索引模式。"));
        }
        let next_provider = payload
            .get("embedding_provider")
            .and_then(Value::as_str)
            .map(str::trim)
            .map(str::to_string)
            .unwrap_or_else(|| embedding_provider.clone());
        let next_model = payload
            .get("embedding_model")
            .and_then(Value::as_str)
            .map(str::trim)
            .map(str::to_string)
            .unwrap_or_else(|| embedding_model.clone());
        if next_technique == "high_quality" && next_provider.is_empty() {
            return Err(PluginError::bad_request(
                "高质量索引模式必须指定 Embedding 模型源。",
            ));
        }
        if next_technique != indexing_technique
            || next_provider != embedding_provider
            || next_model != embedding_model
        {
            indexing_technique = next_technique;
            embedding_provider = next_provider;
            embedding_model = next_model;
            needs_reindex = true;
        }
    }

    let _ = sqlx::query(
        "UPDATE public.knowledge_dataset
         SET name = $2, description = $3, permission = $4, is_shared = $5,
             indexing_technique = $6, embedding_provider = $7, embedding_model = $8,
             retrieval_model = $9, built_in_field_enabled = $10, enable_api = $11,
             updated_by_id = $12, updated_at = NOW()
         WHERE id = $1",
    )
    .bind(dataset_id)
    .bind(&name)
    .bind(&description)
    .bind(&permission)
    .bind(is_shared)
    .bind(&indexing_technique)
    .bind(&embedding_provider)
    .bind(&embedding_model)
    .bind(&retrieval_model)
    .bind(built_in_field_enabled)
    .bind(enable_api)
    .bind(caller.id)
    .execute(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("更新知识库失败：{error}")))?;

    if needs_reindex && provider == "vendor" {
        spawn_reindex_dataset(Arc::clone(&state), dataset_id);
    }

    let mut serialized = serialize_dataset_by_id(&state.pool, &caller, dataset_id).await?;
    if let Some(object) = serialized.as_object_mut() {
        object.insert("reindexing".to_string(), json!(needs_reindex));
    }
    Ok(Json(serialized))
}

async fn delete_dataset(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
) -> Result<StatusCode, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;

    let provider: String = sqlx::query_scalar(
        "SELECT provider FROM public.knowledge_dataset WHERE id = $1 LIMIT 1",
    )
    .bind(dataset_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询知识库类型失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("知识库不存在。"))?;

    let upload_rows = sqlx::query(
        "SELECT data_source_info
         FROM public.knowledge_document
         WHERE dataset_id = $1 AND data_source_type = 'upload_file'",
    )
    .bind(dataset_id)
    .fetch_all(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询待清理上传文件失败：{error}")))?;
    let relative_paths: Vec<String> = upload_rows
        .into_iter()
        .filter_map(|row| {
            row.try_get::<Value, _>("data_source_info")
                .ok()
                .and_then(|value| {
                    value
                        .get("relative_path")
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|path| !path.is_empty())
                        .map(str::to_string)
                })
        })
        .collect();

    if provider == "vendor" {
        remove_dataset_from_index(&state, dataset_id).await?;
    }

    let mut transaction = state
        .pool
        .begin()
        .await
        .map_err(|error| PluginError::internal(format!("开启删除知识库事务失败：{error}")))?;

    for sql_statement in [
        "DELETE FROM public.knowledge_keyword_index WHERE dataset_id = $1",
        "DELETE FROM public.knowledge_vector_entry WHERE dataset_id = $1",
        "DELETE FROM public.knowledge_child_chunk WHERE dataset_id = $1",
        "DELETE FROM public.knowledge_segment WHERE dataset_id = $1",
        "DELETE FROM public.knowledge_document WHERE dataset_id = $1",
        "DELETE FROM public.knowledge_process_rule WHERE dataset_id = $1",
        "DELETE FROM public.knowledge_metadata_field WHERE dataset_id = $1",
        "DELETE FROM public.knowledge_dataset_permission WHERE dataset_id = $1",
        "DELETE FROM public.knowledge_query_log WHERE dataset_id = $1",
        "DELETE FROM public.knowledge_external_binding WHERE dataset_id = $1",
        "DELETE FROM public.knowledge_dataset WHERE id = $1",
    ] {
        let _ = sqlx::query(sql_statement)
            .bind(dataset_id)
            .execute(&mut *transaction)
            .await
            .map_err(|error| PluginError::internal(format!("删除知识库关联数据失败：{error}")))?;
    }

    transaction
        .commit()
        .await
        .map_err(|error| PluginError::internal(format!("提交删除知识库事务失败：{error}")))?;

    if !relative_paths.is_empty()
        && let Ok(root) = resolve_uploads_root(state.data_directory.as_deref())
    {
        for relative_path in relative_paths {
            delete_stored_file(&root, &relative_path);
        }
    }

    Ok(StatusCode::NO_CONTENT)
}

async fn get_permissions(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let meta = require_dataset_view(&state.pool, &caller, dataset_id).await?;

    let selected_user_ids: Vec<i64> = sqlx::query_scalar(
        "SELECT user_id::bigint FROM public.knowledge_dataset_permission WHERE dataset_id = $1",
    )
    .bind(dataset_id)
    .fetch_all(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询知识库成员权限失败：{error}")))?;

    let member_rows = sqlx::query(
        "SELECT m.user_id::bigint AS user_id, m.role, u.username,
                COALESCE(u.first_name, '') AS first_name,
                COALESCE(u.avatar_file, '') AS avatar_file
         FROM public.projects_projectmember m
         JOIN public.users_user u ON u.id = m.user_id
         WHERE m.project_id = $1
         ORDER BY m.user_id ASC",
    )
    .bind(i64::from(meta.project_id))
    .fetch_all(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询项目成员列表失败：{error}")))?;

    let project_members: Vec<Value> = member_rows
        .into_iter()
        .map(|row| {
            let user_id: i64 = row.try_get("user_id").unwrap_or_default();
            let username: String = row.try_get("username").unwrap_or_default();
            let first_name: String = row.try_get("first_name").unwrap_or_default();
            let avatar_file: String = row.try_get("avatar_file").unwrap_or_default();
            json!({
                "id": user_id,
                "username": username,
                "display_name": format_user_display_name(&first_name, &username),
                "avatar_url": format_user_avatar_url(user_id, &avatar_file),
                "role": row.try_get::<String, _>("role").unwrap_or_default()
            })
        })
        .collect();

    Ok(Json(json!({
        "permission": meta.permission,
        "is_shared": meta.is_shared,
        "selected_user_ids": selected_user_ids,
        "project_members": project_members
    })))
}

async fn put_permissions(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;

    let raw_ids = payload
        .get("user_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| PluginError::bad_request("user_ids 必须是用户 ID 数组。"))?;
    let user_ids: Vec<i64> = raw_ids.iter().filter_map(Value::as_i64).collect();

    let valid_ids: Vec<i64> = if user_ids.is_empty() {
        Vec::new()
    } else {
        sqlx::query_scalar("SELECT id::bigint FROM public.users_user WHERE id = ANY($1)")
            .bind(&user_ids)
            .fetch_all(&state.pool)
            .await
            .map_err(|error| PluginError::internal(format!("校验用户列表失败：{error}")))?
    };

    let mut transaction = state
        .pool
        .begin()
        .await
        .map_err(|error| PluginError::internal(format!("开启权限更新事务失败：{error}")))?;

    let _ = sqlx::query("DELETE FROM public.knowledge_dataset_permission WHERE dataset_id = $1")
        .bind(dataset_id)
        .execute(&mut *transaction)
        .await
        .map_err(|error| PluginError::internal(format!("清理旧知识库权限失败：{error}")))?;

    for user_id in &valid_ids {
        let _ = sqlx::query(
            "INSERT INTO public.knowledge_dataset_permission (id, dataset_id, user_id, created_at)
             VALUES ($1, $2, $3, NOW())
             ON CONFLICT (dataset_id, user_id) DO NOTHING",
        )
        .bind(Uuid::now_v7())
        .bind(dataset_id)
        .bind(*user_id)
        .execute(&mut *transaction)
        .await
        .map_err(|error| PluginError::internal(format!("写入知识库成员权限失败：{error}")))?;
    }

    if let Some(permission) = payload.get("permission").and_then(Value::as_str) {
        let cleaned = permission.trim();
        if !matches!(cleaned, "only_me" | "project_members" | "partial_members") {
            return Err(PluginError::bad_request("无效的权限范围。"));
        }
        let _ = sqlx::query(
            "UPDATE public.knowledge_dataset SET permission = $2, updated_by_id = $3, updated_at = NOW() WHERE id = $1",
        )
        .bind(dataset_id)
        .bind(cleaned)
        .bind(caller.id)
        .execute(&mut *transaction)
        .await
        .map_err(|error| PluginError::internal(format!("更新知识库权限模式失败：{error}")))?;
    }
    if let Some(is_shared) = payload.get("is_shared").and_then(Value::as_bool) {
        let _ = sqlx::query(
            "UPDATE public.knowledge_dataset SET is_shared = $2, updated_by_id = $3, updated_at = NOW() WHERE id = $1",
        )
        .bind(dataset_id)
        .bind(is_shared)
        .bind(caller.id)
        .execute(&mut *transaction)
        .await
        .map_err(|error| PluginError::internal(format!("更新知识库共享状态失败：{error}")))?;
    }

    transaction
        .commit()
        .await
        .map_err(|error| PluginError::internal(format!("提交权限更新事务失败：{error}")))?;

    Ok(Json(json!({ "selected_user_ids": valid_ids })))
}

#[derive(Deserialize)]
struct DocumentListQuery {
    keyword: Option<String>,
    status: Option<String>,
}

async fn list_documents(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
    Query(query): Query<DocumentListQuery>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_view(&state.pool, &caller, dataset_id).await?;
    let pattern = query
        .keyword
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| format!("%{value}%"));
    let status_filter = query
        .status
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty() && *value != "all");

    let rows = sqlx::query(
        "SELECT d.id, d.dataset_id, d.position, d.batch, d.name, d.data_source_type,
                d.data_source_info, d.doc_form, d.indexing_status, d.word_count, d.tokens,
                d.indexing_latency, d.enabled, d.archived, d.is_paused, d.error, d.doc_metadata,
                d.created_by_id::bigint AS created_by_id, d.process_rule_id,
                d.last_synced_at, d.completed_at, d.created_at, d.updated_at,
                pr.mode AS process_rule_mode, pr.rules AS process_rule_rules,
                pr.created_at AS process_rule_created_at,
                COALESCE(u.username, '') AS created_by_username,
                COALESCE(u.first_name, '') AS created_by_first_name,
                COALESCE(u.avatar_file, '') AS created_by_avatar_file,
                (SELECT COUNT(*)::bigint FROM public.knowledge_segment s WHERE s.document_id = d.id) AS segment_count,
                (SELECT COALESCE(SUM(s.hit_count), 0)::bigint FROM public.knowledge_segment s WHERE s.document_id = d.id) AS hit_count
         FROM public.knowledge_document d
         LEFT JOIN public.knowledge_process_rule pr ON pr.id = d.process_rule_id
         LEFT JOIN public.users_user u ON u.id = d.created_by_id
         WHERE d.dataset_id = $1
           AND ($2::text IS NULL OR d.name ILIKE $2)
         ORDER BY d.created_at DESC",
    )
    .bind(dataset_id)
    .bind(&pattern)
    .fetch_all(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询文档列表失败：{error}")))?;

    let items: Vec<Value> = rows
        .iter()
        .map(serialize_document_row)
        .filter(|document| {
            status_filter.is_none_or(|expected| {
                document.get("display_status").and_then(Value::as_str) == Some(expected)
            })
        })
        .collect();
    Ok(Json(Value::Array(items)))
}

async fn create_process_rule_record(
    pool: &PgPool,
    dataset_id: Uuid,
    caller_id: i64,
    raw_rule: Option<&Value>,
    doc_form: &str,
) -> Result<(Uuid, Value), PluginError> {
    let normalized = normalize_process_rule(raw_rule, doc_form);
    let rule_id = Uuid::now_v7();
    let mode = normalized
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("automatic");
    let rules = normalized
        .get("rules")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let _ = sqlx::query(
        "INSERT INTO public.knowledge_process_rule (id, dataset_id, mode, rules, created_by_id, created_at)
         VALUES ($1, $2, $3, $4, $5, NOW())",
    )
    .bind(rule_id)
    .bind(dataset_id)
    .bind(mode)
    .bind(&rules)
    .bind(caller_id)
    .execute(pool)
    .await
    .map_err(|error| PluginError::internal(format!("创建分段处理规则失败：{error}")))?;
    Ok((rule_id, normalized))
}

async fn next_document_position(pool: &PgPool, dataset_id: Uuid) -> Result<i32, PluginError> {
    let last: Option<i32> = sqlx::query_scalar(
        "SELECT MAX(position) FROM public.knowledge_document WHERE dataset_id = $1",
    )
    .bind(dataset_id)
    .fetch_one(pool)
    .await
    .map_err(|error| PluginError::internal(format!("计算文档排序位置失败：{error}")))?;
    Ok(last.unwrap_or(0) + 1)
}

async fn dataset_default_doc_form(pool: &PgPool, dataset_id: Uuid) -> Result<String, PluginError> {
    let form: Option<String> = sqlx::query_scalar(
        "SELECT doc_form FROM public.knowledge_dataset WHERE id = $1 LIMIT 1",
    )
    .bind(dataset_id)
    .fetch_optional(pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询知识库分段模式失败：{error}")))?;
    Ok(form.unwrap_or_else(|| "text_model".to_string()))
}

async fn insert_waiting_document(
    pool: &PgPool,
    caller_id: i64,
    dataset_id: Uuid,
    name: &str,
    data_source_type: &str,
    data_source_info: &Value,
    doc_form: &str,
    batch_id: &str,
    position: i32,
    process_rule_id: Uuid,
) -> Result<Uuid, PluginError> {
    let document_id = Uuid::now_v7();
    let truncated_name: String = name.chars().take(255).collect();
    let _ = sqlx::query(
        "INSERT INTO public.knowledge_document
         (id, dataset_id, position, batch, name, data_source_type, data_source_info,
          process_rule_id, doc_form, indexing_status, word_count, tokens, indexing_latency,
          enabled, archived, is_paused, error, doc_metadata, content_hash, created_by_id,
          created_at, updated_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, 'waiting', 0, 0, NULL,
                 true, false, false, '', '{}'::jsonb, '', $10, NOW(), NOW())",
    )
    .bind(document_id)
    .bind(dataset_id)
    .bind(position)
    .bind(batch_id)
    .bind(&truncated_name)
    .bind(data_source_type)
    .bind(data_source_info)
    .bind(process_rule_id)
    .bind(doc_form)
    .bind(caller_id)
    .execute(pool)
    .await
    .map_err(|error| PluginError::internal(format!("创建知识库文档记录失败：{error}")))?;
    Ok(document_id)
}

async fn dispatch_document_indexing(
    state: Arc<KnowledgePluginState>,
    document_id: Uuid,
    caller_headers: CallerForwardHeaders,
    skip_if_unchanged: bool,
    sync_execute: bool,
) -> Result<(), PluginError> {
    if sync_execute {
        index_document(state, document_id, caller_headers, skip_if_unchanged)
            .await
            .map_err(PluginError::bad_request)?;
    } else {
        spawn_index_document(state, document_id, caller_headers, skip_if_unchanged);
    }
    Ok(())
}

async fn create_document_by_text(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
    Json(payload): Json<Value>,
) -> Result<(StatusCode, Json<Value>), PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;

    let name = payload
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let text = payload
        .get("text")
        .or_else(|| payload.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let qa_pairs = payload
        .get("qa_pairs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    if name.is_empty() {
        return Err(PluginError::bad_request("文档名称不能为空。"));
    }
    if text.trim().is_empty() && qa_pairs.is_empty() {
        return Err(PluginError::bad_request("请填写文档正文或 Q&A 问答列表。"));
    }

    let default_form = dataset_default_doc_form(&state.pool, dataset_id).await?;
    let doc_form = payload
        .get("doc_form")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(&default_form);
    let (rule_id, _) = create_process_rule_record(
        &state.pool,
        dataset_id,
        caller.id,
        payload.get("process_rule"),
        doc_form,
    )
    .await?;
    let batch_id: String = Uuid::now_v7()
        .simple()
        .to_string()
        .chars()
        .take(16)
        .collect();
    let position = next_document_position(&state.pool, dataset_id).await?;
    let data_source_info = json!({
        "text": text,
        "qa_pairs": qa_pairs
    });
    let document_id = insert_waiting_document(
        &state.pool,
        caller.id,
        dataset_id,
        name,
        "manual_text",
        &data_source_info,
        doc_form,
        &batch_id,
        position,
        rule_id,
    )
    .await?;

    let sync_execute = payload
        .get("sync")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let caller_headers = CallerForwardHeaders::from_headers(&headers);
    dispatch_document_indexing(
        Arc::clone(&state),
        document_id,
        caller_headers,
        false,
        sync_execute,
    )
    .await?;

    let document = serialize_document_by_id(&state.pool, dataset_id, document_id).await?;
    Ok((
        StatusCode::CREATED,
        Json(json!({
            "batch": batch_id,
            "documents": [document]
        })),
    ))
}

async fn create_documents_by_file(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
    Json(payload): Json<Value>,
) -> Result<(StatusCode, Json<Value>), PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;
    let files = payload
        .get("files")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .ok_or_else(|| PluginError::bad_request("请至少提供一个已上传文件。"))?;

    let root =
        resolve_uploads_root(state.data_directory.as_deref()).map_err(PluginError::internal)?;
    for file_item in files {
        let relative_path = file_item
            .get("relative_path")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if relative_path.is_empty() {
            return Err(PluginError::bad_request("文件项缺少 relative_path。"));
        }
        let _ = resolve_stored_file(&root, relative_path).map_err(PluginError::bad_request)?;
    }

    let default_form = dataset_default_doc_form(&state.pool, dataset_id).await?;
    let doc_form = payload
        .get("doc_form")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(&default_form);
    let (rule_id, _) = create_process_rule_record(
        &state.pool,
        dataset_id,
        caller.id,
        payload.get("process_rule"),
        doc_form,
    )
    .await?;
    let batch_id: String = Uuid::now_v7()
        .simple()
        .to_string()
        .chars()
        .take(16)
        .collect();
    let mut position = next_document_position(&state.pool, dataset_id).await?;
    let sync_execute = payload
        .get("sync")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let caller_headers = CallerForwardHeaders::from_headers(&headers);
    let mut created_ids = Vec::new();

    for file_item in files {
        let relative_path = file_item
            .get("relative_path")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let file_name = file_item
            .get("file_name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| relative_path.rsplit('/').next().unwrap_or(relative_path));
        let data_source_info = json!({
            "file_id": file_item.get("file_id").and_then(Value::as_str).unwrap_or(""),
            "file_name": file_name,
            "relative_path": relative_path,
            "extension": file_item.get("extension").and_then(Value::as_str).unwrap_or(""),
            "size_bytes": file_item.get("size_bytes").and_then(Value::as_i64).unwrap_or(0)
        });
        let document_id = insert_waiting_document(
            &state.pool,
            caller.id,
            dataset_id,
            file_name,
            "upload_file",
            &data_source_info,
            doc_form,
            &batch_id,
            position,
            rule_id,
        )
        .await?;
        position += 1;
        created_ids.push(document_id);
    }

    let mut created_documents = Vec::with_capacity(created_ids.len());
    for document_id in created_ids {
        dispatch_document_indexing(
            Arc::clone(&state),
            document_id,
            caller_headers.clone(),
            false,
            sync_execute,
        )
        .await?;
        created_documents
            .push(serialize_document_by_id(&state.pool, dataset_id, document_id).await?);
    }

    Ok((
        StatusCode::CREATED,
        Json(json!({
            "batch": batch_id,
            "documents": created_documents
        })),
    ))
}

async fn create_documents_by_feishu(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
    Json(payload): Json<Value>,
) -> Result<(StatusCode, Json<Value>), PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;
    let mut items = payload
        .get("items")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if let Some(single_url) = payload
        .get("url_or_token")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        items = vec![json!({
            "url_or_token": single_url,
            "title": payload.get("title").and_then(Value::as_str).unwrap_or("")
        })];
    }
    if items.is_empty() {
        return Err(PluginError::bad_request(
            "请提供至少一个飞书文档链接或 Token。",
        ));
    }

    let default_form = dataset_default_doc_form(&state.pool, dataset_id).await?;
    let doc_form = payload
        .get("doc_form")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(&default_form);
    let (rule_id, _) = create_process_rule_record(
        &state.pool,
        dataset_id,
        caller.id,
        payload.get("process_rule"),
        doc_form,
    )
    .await?;
    let batch_id: String = Uuid::now_v7()
        .simple()
        .to_string()
        .chars()
        .take(16)
        .collect();
    let mut position = next_document_position(&state.pool, dataset_id).await?;
    let sync_execute = payload
        .get("sync")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let caller_headers = CallerForwardHeaders::from_headers(&headers);
    let mut created_ids = Vec::new();

    for item in items {
        let url_or_token = item
            .get("url_or_token")
            .or_else(|| item.get("url"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if url_or_token.is_empty() {
            continue;
        }
        let title = item
            .get("title")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| url_or_token.rsplit('/').next().unwrap_or("飞书文档"));
        let document_id = insert_waiting_document(
            &state.pool,
            caller.id,
            dataset_id,
            title,
            "feishu_doc",
            &json!({ "url_or_token": url_or_token }),
            doc_form,
            &batch_id,
            position,
            rule_id,
        )
        .await?;
        position += 1;
        created_ids.push(document_id);
    }

    if created_ids.is_empty() {
        return Err(PluginError::bad_request("未找到有效的飞书文档条目。"));
    }

    let mut created_documents = Vec::with_capacity(created_ids.len());
    for document_id in created_ids {
        dispatch_document_indexing(
            Arc::clone(&state),
            document_id,
            caller_headers.clone(),
            false,
            sync_execute,
        )
        .await?;
        created_documents
            .push(serialize_document_by_id(&state.pool, dataset_id, document_id).await?);
    }

    Ok((
        StatusCode::CREATED,
        Json(json!({
            "batch": batch_id,
            "documents": created_documents
        })),
    ))
}

async fn create_documents_by_gitlab(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
    Json(payload): Json<Value>,
) -> Result<(StatusCode, Json<Value>), PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;
    let repository_id = payload
        .get("repository_id")
        .filter(|value| !value.is_null())
        .ok_or_else(|| PluginError::bad_request("请选择 GitLab 仓库。"))?;
    let file_paths = payload
        .get("file_paths")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .ok_or_else(|| PluginError::bad_request("请至少选择一个 GitLab 文档路径。"))?;
    let reference_name = payload
        .get("ref")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let repository_name = payload
        .get("repository_name")
        .and_then(Value::as_str)
        .unwrap_or("");

    let default_form = dataset_default_doc_form(&state.pool, dataset_id).await?;
    let doc_form = payload
        .get("doc_form")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(&default_form);
    let (rule_id, _) = create_process_rule_record(
        &state.pool,
        dataset_id,
        caller.id,
        payload.get("process_rule"),
        doc_form,
    )
    .await?;
    let batch_id: String = Uuid::now_v7()
        .simple()
        .to_string()
        .chars()
        .take(16)
        .collect();
    let mut position = next_document_position(&state.pool, dataset_id).await?;
    let sync_execute = payload
        .get("sync")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let caller_headers = CallerForwardHeaders::from_headers(&headers);
    let mut created_ids = Vec::new();

    for raw_path in file_paths {
        let file_path = raw_path
            .as_str()
            .unwrap_or("")
            .trim()
            .trim_start_matches('/');
        if file_path.is_empty() {
            continue;
        }
        let document_id = insert_waiting_document(
            &state.pool,
            caller.id,
            dataset_id,
            file_path,
            "gitlab_repo",
            &json!({
                "repository_id": repository_id,
                "repository_name": repository_name,
                "ref": reference_name,
                "file_path": file_path
            }),
            doc_form,
            &batch_id,
            position,
            rule_id,
        )
        .await?;
        position += 1;
        created_ids.push(document_id);
    }

    if created_ids.is_empty() {
        return Err(PluginError::bad_request("未找到有效的 GitLab 文件路径。"));
    }

    let mut created_documents = Vec::with_capacity(created_ids.len());
    for document_id in created_ids {
        dispatch_document_indexing(
            Arc::clone(&state),
            document_id,
            caller_headers.clone(),
            false,
            sync_execute,
        )
        .await?;
        created_documents
            .push(serialize_document_by_id(&state.pool, dataset_id, document_id).await?);
    }

    Ok((
        StatusCode::CREATED,
        Json(json!({
            "batch": batch_id,
            "documents": created_documents
        })),
    ))
}

async fn create_documents_by_web(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
    Json(payload): Json<Value>,
) -> Result<(StatusCode, Json<Value>), PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;
    let mut urls: Vec<String> = payload
        .get("urls")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    item.as_str()
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .map(str::to_string)
                })
                .collect()
        })
        .unwrap_or_default();
    if let Some(single_url) = payload
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        urls = vec![single_url.to_string()];
    }
    if urls.is_empty() {
        return Err(PluginError::bad_request("请提供至少一个网页 URL。"));
    }

    let runtime_config = load_runtime_global_config(&state).await?;
    for target_url in &urls {
        let _ = validate_outbound_url(
            target_url,
            runtime_config.web_crawler.block_private_networks,
            &runtime_config.web_crawler.allowed_hosts,
        )
        .await
        .map_err(PluginError::bad_request)?;
    }

    let default_form = dataset_default_doc_form(&state.pool, dataset_id).await?;
    let doc_form = payload
        .get("doc_form")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(&default_form);
    let (rule_id, _) = create_process_rule_record(
        &state.pool,
        dataset_id,
        caller.id,
        payload.get("process_rule"),
        doc_form,
    )
    .await?;
    let batch_id: String = Uuid::now_v7()
        .simple()
        .to_string()
        .chars()
        .take(16)
        .collect();
    let mut position = next_document_position(&state.pool, dataset_id).await?;
    let sync_execute = payload
        .get("sync")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let caller_headers = CallerForwardHeaders::from_headers(&headers);
    let mut created_ids = Vec::new();

    for target_url in urls {
        let document_id = insert_waiting_document(
            &state.pool,
            caller.id,
            dataset_id,
            &target_url,
            "web_crawl",
            &json!({ "url": target_url }),
            doc_form,
            &batch_id,
            position,
            rule_id,
        )
        .await?;
        position += 1;
        created_ids.push(document_id);
    }

    let mut created_documents = Vec::with_capacity(created_ids.len());
    for document_id in created_ids {
        dispatch_document_indexing(
            Arc::clone(&state),
            document_id,
            caller_headers.clone(),
            false,
            sync_execute,
        )
        .await?;
        created_documents
            .push(serialize_document_by_id(&state.pool, dataset_id, document_id).await?);
    }

    Ok((
        StatusCode::CREATED,
        Json(json!({
            "batch": batch_id,
            "documents": created_documents
        })),
    ))
}

async fn get_batch_indexing_status(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, batch)): Path<(Uuid, String)>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_view(&state.pool, &caller, dataset_id).await?;
    let rows = sqlx::query(
        "SELECT d.id, d.name, d.indexing_status, d.enabled, d.archived, d.is_paused,
                d.word_count, d.error,
                (SELECT COUNT(*)::bigint FROM public.knowledge_segment s
                 WHERE s.document_id = d.id AND s.status = 'completed') AS completed_segments,
                (SELECT COUNT(*)::bigint FROM public.knowledge_segment s
                 WHERE s.document_id = d.id) AS total_segments
         FROM public.knowledge_document d
         WHERE d.dataset_id = $1 AND d.batch = $2
         ORDER BY d.position ASC",
    )
    .bind(dataset_id)
    .bind(&batch)
    .fetch_all(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询批次索引状态失败：{error}")))?;

    let data: Vec<Value> = rows
        .into_iter()
        .map(|row| {
            let id: Uuid = row.try_get("id").unwrap_or_else(|_| Uuid::nil());
            let indexing_status: String = row.try_get("indexing_status").unwrap_or_default();
            let enabled: bool = row.try_get("enabled").unwrap_or(true);
            let archived: bool = row.try_get("archived").unwrap_or(false);
            let is_paused: bool = row.try_get("is_paused").unwrap_or(false);
            json!({
                "id": id.to_string(),
                "name": row.try_get::<String, _>("name").unwrap_or_default(),
                "indexing_status": indexing_status,
                "display_status": compute_document_display_status(&indexing_status, enabled, archived, is_paused),
                "completed_segments": row.try_get::<i64, _>("completed_segments").unwrap_or(0),
                "total_segments": row.try_get::<i64, _>("total_segments").unwrap_or(0),
                "word_count": row.try_get::<i32, _>("word_count").unwrap_or(0),
                "error": row.try_get::<String, _>("error").unwrap_or_default()
            })
        })
        .collect();

    Ok(Json(json!({ "batch": batch, "data": data })))
}

async fn get_document(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, document_id)): Path<(Uuid, Uuid)>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_view(&state.pool, &caller, dataset_id).await?;
    let document = serialize_document_by_id(&state.pool, dataset_id, document_id).await?;
    Ok(Json(document))
}

async fn update_document(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, document_id)): Path<(Uuid, Uuid)>,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;

    let existing = sqlx::query(
        "SELECT name, doc_metadata FROM public.knowledge_document WHERE id = $1 AND dataset_id = $2 LIMIT 1",
    )
    .bind(document_id)
    .bind(dataset_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询文档失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("文档不存在。"))?;

    let mut name: String = existing.try_get("name").unwrap_or_default();
    let mut doc_metadata: Value = existing.try_get("doc_metadata").unwrap_or_else(|_| json!({}));

    if let Some(raw_name) = payload.get("name").and_then(Value::as_str) {
        let trimmed = raw_name.trim();
        if trimmed.is_empty() {
            return Err(PluginError::bad_request("文档名称不能为空。"));
        }
        name = trimmed.chars().take(255).collect();
    }
    if let Some(metadata) = payload.get("doc_metadata").filter(|value| value.is_object()) {
        doc_metadata = metadata.clone();
    }

    let _ = sqlx::query(
        "UPDATE public.knowledge_document
         SET name = $3, doc_metadata = $4, updated_at = NOW()
         WHERE id = $1 AND dataset_id = $2",
    )
    .bind(document_id)
    .bind(dataset_id)
    .bind(&name)
    .bind(&doc_metadata)
    .execute(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("更新文档失败：{error}")))?;

    let document = serialize_document_by_id(&state.pool, dataset_id, document_id).await?;
    Ok(Json(document))
}

async fn delete_document(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, document_id)): Path<(Uuid, Uuid)>,
) -> Result<StatusCode, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;

    let existing = sqlx::query(
        "SELECT data_source_type, data_source_info
         FROM public.knowledge_document
         WHERE id = $1 AND dataset_id = $2
         LIMIT 1",
    )
    .bind(document_id)
    .bind(dataset_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询待删除文档失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("文档不存在。"))?;

    let data_source_type: String = existing.try_get("data_source_type").unwrap_or_default();
    let relative_path = if data_source_type == "upload_file" {
        existing
            .try_get::<Value, _>("data_source_info")
            .ok()
            .and_then(|value| {
                value
                    .get("relative_path")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|path| !path.is_empty())
                    .map(str::to_string)
            })
    } else {
        None
    };

    remove_document_from_index(&state, dataset_id, document_id).await?;

    let mut transaction = state
        .pool
        .begin()
        .await
        .map_err(|error| PluginError::internal(format!("开启删除文档事务失败：{error}")))?;

    for sql_statement in [
        "DELETE FROM public.knowledge_keyword_index WHERE document_id = $1 AND dataset_id = $2",
        "DELETE FROM public.knowledge_vector_entry WHERE document_id = $1 AND dataset_id = $2",
        "DELETE FROM public.knowledge_child_chunk WHERE document_id = $1 AND dataset_id = $2",
        "DELETE FROM public.knowledge_segment WHERE document_id = $1 AND dataset_id = $2",
        "DELETE FROM public.knowledge_document WHERE id = $1 AND dataset_id = $2",
    ] {
        let _ = sqlx::query(sql_statement)
            .bind(document_id)
            .bind(dataset_id)
            .execute(&mut *transaction)
            .await
            .map_err(|error| PluginError::internal(format!("删除文档数据失败：{error}")))?;
    }

    transaction
        .commit()
        .await
        .map_err(|error| PluginError::internal(format!("提交删除文档事务失败：{error}")))?;

    if let Some(path) = relative_path
        && let Ok(root) = resolve_uploads_root(state.data_directory.as_deref())
    {
        delete_stored_file(&root, &path);
    }

    Ok(StatusCode::NO_CONTENT)
}

async fn reindex_enabled_document_segments(
    state: &KnowledgePluginState,
    dataset_id: Uuid,
    document_id: Uuid,
) -> Result<(), PluginError> {
    let rows = sqlx::query(
        "SELECT id, keywords
         FROM public.knowledge_segment
         WHERE dataset_id = $1 AND document_id = $2 AND enabled = true
         ORDER BY position ASC",
    )
    .bind(dataset_id)
    .bind(document_id)
    .fetch_all(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询文档启用分段失败：{error}")))?;

    for row in rows {
        let segment_id: Uuid = row
            .try_get("id")
            .map_err(|error| PluginError::internal(error.to_string()))?;
        let keywords: Vec<String> = row
            .try_get::<Value, _>("keywords")
            .ok()
            .and_then(|value| value.as_array().cloned())
            .map(|items| {
                items
                    .into_iter()
                    .filter_map(|item| item.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let explicit = if keywords.is_empty() {
            None
        } else {
            Some(keywords.as_slice())
        };
        index_single_segment(state, dataset_id, document_id, segment_id, explicit).await?;
    }
    Ok(())
}

async fn document_action(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, document_id)): Path<(Uuid, Uuid)>,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;
    let action = payload
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let sync_execute = payload
        .get("sync")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let existing_enabled: Option<bool> = sqlx::query_scalar(
        "SELECT enabled FROM public.knowledge_document WHERE id = $1 AND dataset_id = $2 LIMIT 1",
    )
    .bind(document_id)
    .bind(dataset_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询文档状态失败：{error}")))?;
    let Some(was_enabled) = existing_enabled else {
        return Err(PluginError::not_found("文档不存在。"));
    };

    match action {
        "enable" => {
            let _ = sqlx::query(
                "UPDATE public.knowledge_document SET enabled = true, updated_at = NOW() WHERE id = $1 AND dataset_id = $2",
            )
            .bind(document_id)
            .bind(dataset_id)
            .execute(&state.pool)
            .await
            .map_err(|error| PluginError::internal(format!("启用文档失败：{error}")))?;
            reindex_enabled_document_segments(&state, dataset_id, document_id).await?;
        }
        "disable" => {
            let _ = sqlx::query(
                "UPDATE public.knowledge_document SET enabled = false, updated_at = NOW() WHERE id = $1 AND dataset_id = $2",
            )
            .bind(document_id)
            .bind(dataset_id)
            .execute(&state.pool)
            .await
            .map_err(|error| PluginError::internal(format!("停用文档失败：{error}")))?;
            remove_document_from_index(&state, dataset_id, document_id).await?;
        }
        "archive" => {
            let _ = sqlx::query(
                "UPDATE public.knowledge_document SET archived = true, updated_at = NOW() WHERE id = $1 AND dataset_id = $2",
            )
            .bind(document_id)
            .bind(dataset_id)
            .execute(&state.pool)
            .await
            .map_err(|error| PluginError::internal(format!("归档文档失败：{error}")))?;
            remove_document_from_index(&state, dataset_id, document_id).await?;
        }
        "unarchive" => {
            let _ = sqlx::query(
                "UPDATE public.knowledge_document SET archived = false, updated_at = NOW() WHERE id = $1 AND dataset_id = $2",
            )
            .bind(document_id)
            .bind(dataset_id)
            .execute(&state.pool)
            .await
            .map_err(|error| PluginError::internal(format!("取消归档文档失败：{error}")))?;
            if was_enabled {
                reindex_enabled_document_segments(&state, dataset_id, document_id).await?;
            }
        }
        "pause" => {
            let _ = sqlx::query(
                "UPDATE public.knowledge_document SET is_paused = true, indexing_status = 'paused', updated_at = NOW() WHERE id = $1 AND dataset_id = $2",
            )
            .bind(document_id)
            .bind(dataset_id)
            .execute(&state.pool)
            .await
            .map_err(|error| PluginError::internal(format!("暂停文档索引失败：{error}")))?;
        }
        "resume" | "retry" | "sync" => {
            let _ = sqlx::query(
                "UPDATE public.knowledge_document
                 SET is_paused = false, indexing_status = 'waiting', error = '', updated_at = NOW()
                 WHERE id = $1 AND dataset_id = $2",
            )
            .bind(document_id)
            .bind(dataset_id)
            .execute(&state.pool)
            .await
            .map_err(|error| PluginError::internal(format!("重置文档索引状态失败：{error}")))?;
            let caller_headers = CallerForwardHeaders::from_headers(&headers);
            dispatch_document_indexing(
                Arc::clone(&state),
                document_id,
                caller_headers,
                action == "sync",
                sync_execute,
            )
            .await?;
        }
        other => {
            return Err(PluginError::bad_request(format!(
                "不支持的文档操作：{other}。"
            )));
        }
    }

    let document = serialize_document_by_id(&state.pool, dataset_id, document_id).await?;
    Ok(Json(document))
}

#[derive(Deserialize)]
struct SegmentListQuery {
    keyword: Option<String>,
    enabled: Option<String>,
}

async fn list_segments(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, document_id)): Path<(Uuid, Uuid)>,
    Query(query): Query<SegmentListQuery>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_view(&state.pool, &caller, dataset_id).await?;

    let pattern = query
        .keyword
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| format!("%{value}%"));
    let enabled_filter = match query
        .enabled
        .as_deref()
        .map(str::trim)
        .unwrap_or("")
        .to_lowercase()
        .as_str()
    {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    };

    let segment_rows = sqlx::query(
        "SELECT id, dataset_id, document_id, position, content, answer, word_count, tokens,
                keywords, enabled, status, hit_count, error, created_at, updated_at
         FROM public.knowledge_segment
         WHERE dataset_id = $1 AND document_id = $2
           AND ($3::text IS NULL OR content ILIKE $3 OR answer ILIKE $3)
           AND ($4::bool IS NULL OR enabled = $4)
         ORDER BY position ASC, created_at ASC",
    )
    .bind(dataset_id)
    .bind(document_id)
    .bind(&pattern)
    .bind(enabled_filter)
    .fetch_all(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询分段列表失败：{error}")))?;

    let child_rows = sqlx::query(
        "SELECT id, segment_id, position, content, word_count, chunk_type, created_at, updated_at
         FROM public.knowledge_child_chunk
         WHERE dataset_id = $1 AND document_id = $2
         ORDER BY position ASC, created_at ASC",
    )
    .bind(dataset_id)
    .bind(document_id)
    .fetch_all(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询子分段列表失败：{error}")))?;

    let mut children_by_segment: HashMap<Uuid, Vec<Value>> = HashMap::new();
    for row in &child_rows {
        let segment_id: Uuid = row.try_get("segment_id").unwrap_or_else(|_| Uuid::nil());
        children_by_segment
            .entry(segment_id)
            .or_default()
            .push(serialize_child_chunk_row(row));
    }

    let items: Vec<Value> = segment_rows
        .iter()
        .map(|row| {
            let segment_id: Uuid = row.try_get("id").unwrap_or_else(|_| Uuid::nil());
            let children = children_by_segment.remove(&segment_id).unwrap_or_default();
            serialize_segment_row(row, children)
        })
        .collect();
    Ok(Json(Value::Array(items)))
}

async fn create_segment(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, document_id)): Path<(Uuid, Uuid)>,
    Json(payload): Json<Value>,
) -> Result<(StatusCode, Json<Value>), PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;

    let document_row = sqlx::query(
        "SELECT d.doc_form, pr.mode AS process_rule_mode, pr.rules AS process_rule_rules
         FROM public.knowledge_document d
         LEFT JOIN public.knowledge_process_rule pr ON pr.id = d.process_rule_id
         WHERE d.id = $1 AND d.dataset_id = $2
         LIMIT 1",
    )
    .bind(document_id)
    .bind(dataset_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询所属文档失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("文档不存在。"))?;

    let doc_form: String = document_row
        .try_get("doc_form")
        .unwrap_or_else(|_| "text_model".to_string());
    let process_rule_mode: Option<String> = document_row.try_get("process_rule_mode").ok().flatten();
    let process_rule_rules: Option<Value> =
        document_row.try_get("process_rule_rules").ok().flatten();
    let raw_rule = process_rule_mode.map(|mode| {
        json!({
            "mode": mode,
            "rules": process_rule_rules.unwrap_or_else(|| json!({}))
        })
    });

    let content = payload
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if content.is_empty() {
        return Err(PluginError::bad_request("分段内容不能为空。"));
    }
    let answer = payload
        .get("answer")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let explicit_keywords: Option<Vec<String>> = payload
        .get("keywords")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    item.as_str()
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .map(str::to_string)
                })
                .collect()
        });

    let last_position: Option<i32> = sqlx::query_scalar(
        "SELECT MAX(position) FROM public.knowledge_segment WHERE dataset_id = $1 AND document_id = $2",
    )
    .bind(dataset_id)
    .bind(document_id)
    .fetch_one(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("计算分段位置失败：{error}")))?;
    let position = last_position.unwrap_or(0) + 1;
    let word_count = (content.chars().count() + answer.chars().count()) as i32;
    let tokens = estimate_token_count(&format!("{content}\n{answer}"));
    let segment_id = Uuid::now_v7();
    let index_node_id = Uuid::now_v7().to_string();
    let index_node_hash = compute_text_hash(content);

    let _ = sqlx::query(
        "INSERT INTO public.knowledge_segment
         (id, dataset_id, document_id, position, content, answer, word_count, tokens,
          keywords, index_node_id, index_node_hash, enabled, status, hit_count, error,
          created_by_id, created_at, updated_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, '[]'::jsonb, $9, $10, true, 'indexing', 0, '',
                 $11, NOW(), NOW())",
    )
    .bind(segment_id)
    .bind(dataset_id)
    .bind(document_id)
    .bind(position)
    .bind(content)
    .bind(answer)
    .bind(word_count)
    .bind(tokens)
    .bind(&index_node_id)
    .bind(&index_node_hash)
    .bind(caller.id)
    .execute(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("创建分段失败：{error}")))?;

    if doc_form == "hierarchical_model" {
        let normalized_rule = normalize_process_rule(raw_rule.as_ref(), &doc_form);
        let prepared =
            split_into_prepared_segments(content, &doc_form, &normalized_rule, &[], Some(1));
        if let Some(first) = prepared.first() {
            for child in &first.child_chunks {
                let _ = sqlx::query(
                    "INSERT INTO public.knowledge_child_chunk
                     (id, dataset_id, document_id, segment_id, position, content, word_count,
                      index_node_id, index_node_hash, chunk_type, created_by_id, created_at, updated_at)
                     VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, 'automatic', $10, NOW(), NOW())",
                )
                .bind(Uuid::now_v7())
                .bind(dataset_id)
                .bind(document_id)
                .bind(segment_id)
                .bind(child.position)
                .bind(&child.content)
                .bind(child.word_count)
                .bind(&child.index_node_id)
                .bind(&child.index_node_hash)
                .bind(caller.id)
                .execute(&state.pool)
                .await
                .map_err(|error| PluginError::internal(format!("创建自动子分段失败：{error}")))?;
            }
        }
    }

    index_single_segment(
        &state,
        dataset_id,
        document_id,
        segment_id,
        explicit_keywords.as_deref(),
    )
    .await?;

    let serialized = serialize_segment_by_id(&state.pool, dataset_id, document_id, segment_id).await?;
    Ok((StatusCode::CREATED, Json(serialized)))
}

async fn update_segment(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, document_id, segment_id)): Path<(Uuid, Uuid, Uuid)>,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;

    let existing = sqlx::query(
        "SELECT content, answer, enabled, keywords, index_node_hash
         FROM public.knowledge_segment
         WHERE id = $1 AND dataset_id = $2 AND document_id = $3
         LIMIT 1",
    )
    .bind(segment_id)
    .bind(dataset_id)
    .bind(document_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询分段失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("分段不存在。"))?;

    let mut content: String = existing.try_get("content").unwrap_or_default();
    let mut answer: String = existing.try_get("answer").unwrap_or_default();
    let mut enabled: bool = existing.try_get("enabled").unwrap_or(true);
    let mut index_node_hash: String = existing.try_get("index_node_hash").unwrap_or_default();

    if let Some(raw_content) = payload.get("content").and_then(Value::as_str) {
        let trimmed = raw_content.trim();
        if trimmed.is_empty() {
            return Err(PluginError::bad_request("分段内容不能为空。"));
        }
        content = trimmed.to_string();
        index_node_hash = compute_text_hash(&content);
    }
    if let Some(raw_answer) = payload.get("answer").and_then(Value::as_str) {
        answer = raw_answer.trim().to_string();
    }
    if let Some(flag) = payload.get("enabled").and_then(Value::as_bool) {
        enabled = flag;
    }
    let explicit_keywords: Option<Vec<String>> = payload
        .get("keywords")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    item.as_str()
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .map(str::to_string)
                })
                .collect()
        });

    let word_count = (content.chars().count() + answer.chars().count()) as i32;
    let tokens = estimate_token_count(&format!("{content}\n{answer}"));

    let _ = sqlx::query(
        "UPDATE public.knowledge_segment
         SET content = $4, answer = $5, enabled = $6,
             word_count = $7, tokens = $8, index_node_hash = $9, updated_at = NOW()
         WHERE id = $1 AND dataset_id = $2 AND document_id = $3",
    )
    .bind(segment_id)
    .bind(dataset_id)
    .bind(document_id)
    .bind(&content)
    .bind(&answer)
    .bind(enabled)
    .bind(word_count)
    .bind(tokens)
    .bind(&index_node_hash)
    .execute(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("更新分段失败：{error}")))?;

    index_single_segment(
        &state,
        dataset_id,
        document_id,
        segment_id,
        explicit_keywords.as_deref(),
    )
    .await?;

    let serialized = serialize_segment_by_id(&state.pool, dataset_id, document_id, segment_id).await?;
    Ok(Json(serialized))
}

async fn delete_segment(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, document_id, segment_id)): Path<(Uuid, Uuid, Uuid)>,
) -> Result<StatusCode, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;

    remove_segment_from_index(&state, dataset_id, segment_id).await?;

    let mut transaction = state
        .pool
        .begin()
        .await
        .map_err(|error| PluginError::internal(format!("开启删除分段事务失败：{error}")))?;

    let _ = sqlx::query("DELETE FROM public.knowledge_keyword_index WHERE segment_id = $1")
        .bind(segment_id)
        .execute(&mut *transaction)
        .await
        .map_err(|error| PluginError::internal(format!("删除分段关键词索引失败：{error}")))?;
    let _ = sqlx::query("DELETE FROM public.knowledge_vector_entry WHERE segment_id = $1")
        .bind(segment_id)
        .execute(&mut *transaction)
        .await
        .map_err(|error| PluginError::internal(format!("删除分段向量索引失败：{error}")))?;
    let _ = sqlx::query("DELETE FROM public.knowledge_child_chunk WHERE segment_id = $1")
        .bind(segment_id)
        .execute(&mut *transaction)
        .await
        .map_err(|error| PluginError::internal(format!("删除子分段失败：{error}")))?;
    let _ = sqlx::query(
        "DELETE FROM public.knowledge_segment WHERE id = $1 AND dataset_id = $2 AND document_id = $3",
    )
    .bind(segment_id)
    .bind(dataset_id)
    .bind(document_id)
    .execute(&mut *transaction)
    .await
    .map_err(|error| PluginError::internal(format!("删除分段失败：{error}")))?;

    transaction
        .commit()
        .await
        .map_err(|error| PluginError::internal(format!("提交删除分段事务失败：{error}")))?;

    refresh_document_stats(&state.pool, document_id).await?;
    Ok(StatusCode::NO_CONTENT)
}

async fn list_child_chunks(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, document_id, segment_id)): Path<(Uuid, Uuid, Uuid)>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_view(&state.pool, &caller, dataset_id).await?;
    let rows = sqlx::query(
        "SELECT id, segment_id, position, content, word_count, chunk_type, created_at, updated_at
         FROM public.knowledge_child_chunk
         WHERE dataset_id = $1 AND document_id = $2 AND segment_id = $3
         ORDER BY position ASC, created_at ASC",
    )
    .bind(dataset_id)
    .bind(document_id)
    .bind(segment_id)
    .fetch_all(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询子分段失败：{error}")))?;
    let items: Vec<Value> = rows.iter().map(serialize_child_chunk_row).collect();
    Ok(Json(Value::Array(items)))
}

async fn load_segment_keywords(pool: &PgPool, segment_id: Uuid) -> Option<Vec<String>> {
    let raw: Option<Value> =
        sqlx::query_scalar("SELECT keywords FROM public.knowledge_segment WHERE id = $1 LIMIT 1")
            .bind(segment_id)
            .fetch_optional(pool)
            .await
            .ok()
            .flatten();
    let list: Vec<String> = raw
        .and_then(|value| value.as_array().cloned())
        .map(|items| {
            items
                .into_iter()
                .filter_map(|item| item.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    if list.is_empty() { None } else { Some(list) }
}

async fn create_child_chunk(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, document_id, segment_id)): Path<(Uuid, Uuid, Uuid)>,
    Json(payload): Json<Value>,
) -> Result<(StatusCode, Json<Value>), PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;
    let content = payload
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if content.is_empty() {
        return Err(PluginError::bad_request("子分段内容不能为空。"));
    }
    let last_position: Option<i32> = sqlx::query_scalar(
        "SELECT MAX(position) FROM public.knowledge_child_chunk WHERE segment_id = $1",
    )
    .bind(segment_id)
    .fetch_one(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("计算子分段位置失败：{error}")))?;
    let position = last_position.unwrap_or(0) + 1;
    let child_id = Uuid::now_v7();
    let row = sqlx::query(
        "INSERT INTO public.knowledge_child_chunk
         (id, dataset_id, document_id, segment_id, position, content, word_count,
          index_node_id, index_node_hash, chunk_type, created_by_id, created_at, updated_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, 'customized', $10, NOW(), NOW())
         RETURNING id, segment_id, position, content, word_count, chunk_type, created_at, updated_at",
    )
    .bind(child_id)
    .bind(dataset_id)
    .bind(document_id)
    .bind(segment_id)
    .bind(position)
    .bind(content)
    .bind(content.chars().count() as i32)
    .bind(Uuid::now_v7().to_string())
    .bind(compute_text_hash(content))
    .bind(caller.id)
    .fetch_one(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("创建子分段失败：{error}")))?;

    let existing_keywords = load_segment_keywords(&state.pool, segment_id).await;
    index_single_segment(
        &state,
        dataset_id,
        document_id,
        segment_id,
        existing_keywords.as_deref(),
    )
    .await?;

    Ok((StatusCode::CREATED, Json(serialize_child_chunk_row(&row))))
}

async fn update_child_chunk(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, document_id, segment_id, child_id)): Path<(Uuid, Uuid, Uuid, Uuid)>,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;
    let content = payload
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if content.is_empty() {
        return Err(PluginError::bad_request("子分段内容不能为空。"));
    }
    let row = sqlx::query(
        "UPDATE public.knowledge_child_chunk
         SET content = $5, word_count = $6, index_node_hash = $7, chunk_type = 'customized', updated_at = NOW()
         WHERE id = $1 AND dataset_id = $2 AND document_id = $3 AND segment_id = $4
         RETURNING id, segment_id, position, content, word_count, chunk_type, created_at, updated_at",
    )
    .bind(child_id)
    .bind(dataset_id)
    .bind(document_id)
    .bind(segment_id)
    .bind(content)
    .bind(content.chars().count() as i32)
    .bind(compute_text_hash(content))
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("更新子分段失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("子分段不存在。"))?;

    let existing_keywords = load_segment_keywords(&state.pool, segment_id).await;
    index_single_segment(
        &state,
        dataset_id,
        document_id,
        segment_id,
        existing_keywords.as_deref(),
    )
    .await?;

    Ok(Json(serialize_child_chunk_row(&row)))
}

async fn delete_child_chunk(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, document_id, segment_id, child_id)): Path<(Uuid, Uuid, Uuid, Uuid)>,
) -> Result<StatusCode, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;

    let removed_node_id: Option<String> = sqlx::query_scalar(
        "DELETE FROM public.knowledge_child_chunk
         WHERE id = $1 AND dataset_id = $2 AND document_id = $3 AND segment_id = $4
         RETURNING index_node_id",
    )
    .bind(child_id)
    .bind(dataset_id)
    .bind(document_id)
    .bind(segment_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("删除子分段失败：{error}")))?;

    if let Some(node_id) = removed_node_id
        && !node_id.is_empty()
    {
        let runtime_config = load_runtime_global_config(&state).await?;
        let vector_store = VectorStore::from_config(&runtime_config.vector_store)
            .map_err(PluginError::bad_request)?;
        vector_store
            .delete_by_node_ids(&state.pool, &state.http_client, dataset_id, &[node_id])
            .await
            .map_err(PluginError::bad_gateway)?;
    }

    let existing_keywords = load_segment_keywords(&state.pool, segment_id).await;
    index_single_segment(
        &state,
        dataset_id,
        document_id,
        segment_id,
        existing_keywords.as_deref(),
    )
    .await?;

    Ok(StatusCode::NO_CONTENT)
}

async fn list_metadata(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_view(&state.pool, &caller, dataset_id).await?;
    let built_in_field_enabled: bool = sqlx::query_scalar(
        "SELECT built_in_field_enabled FROM public.knowledge_dataset WHERE id = $1 LIMIT 1",
    )
    .bind(dataset_id)
    .fetch_one(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询知识库元数据开关失败：{error}")))?;

    let rows = sqlx::query(
        "SELECT id, name, field_type
         FROM public.knowledge_metadata_field
         WHERE dataset_id = $1
         ORDER BY created_at ASC",
    )
    .bind(dataset_id)
    .fetch_all(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询元数据字段失败：{error}")))?;

    let custom_fields: Vec<Value> = rows
        .into_iter()
        .map(|row| {
            let id: Uuid = row.try_get("id").unwrap_or_else(|_| Uuid::nil());
            json!({
                "id": id.to_string(),
                "name": row.try_get::<String, _>("name").unwrap_or_default(),
                "field_type": row.try_get::<String, _>("field_type").unwrap_or_else(|_| "string".to_string()),
                "is_built_in": false
            })
        })
        .collect();

    Ok(Json(json!({
        "built_in_field_enabled": built_in_field_enabled,
        "custom_fields": custom_fields,
        "built_in_fields": built_in_metadata_fields()
    })))
}

async fn create_metadata(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
    Json(payload): Json<Value>,
) -> Result<(StatusCode, Json<Value>), PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;
    let name = payload
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let field_type = payload
        .get("field_type")
        .and_then(Value::as_str)
        .unwrap_or("string")
        .trim();
    if name.is_empty() {
        return Err(PluginError::bad_request("元数据字段名称不能为空。"));
    }
    if !matches!(field_type, "string" | "number" | "time") {
        return Err(PluginError::bad_request(
            "元数据字段类型仅支持 string、number 或 time。",
        ));
    }

    let field_id = Uuid::now_v7();
    let truncated_name: String = name.chars().take(255).collect();
    let _ = sqlx::query(
        "INSERT INTO public.knowledge_metadata_field
         (id, dataset_id, name, field_type, created_by_id, created_at, updated_at)
         VALUES ($1, $2, $3, $4, $5, NOW(), NOW())",
    )
    .bind(field_id)
    .bind(dataset_id)
    .bind(&truncated_name)
    .bind(field_type)
    .bind(caller.id)
    .execute(&state.pool)
    .await
    .map_err(|error| {
        if let sqlx::Error::Database(database_error) = &error
            && database_error.code().as_deref() == Some("23505")
        {
            return PluginError::bad_request(format!("元数据字段 '{truncated_name}' 已存在。"));
        }
        PluginError::internal(format!("创建元数据字段失败：{error}"))
    })?;

    Ok((
        StatusCode::CREATED,
        Json(json!({
            "id": field_id.to_string(),
            "name": truncated_name,
            "field_type": field_type,
            "is_built_in": false
        })),
    ))
}

async fn update_metadata(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, field_id)): Path<(Uuid, Uuid)>,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;
    let name = payload
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if name.is_empty() {
        return Err(PluginError::bad_request("元数据字段名称不能为空。"));
    }
    let truncated_name: String = name.chars().take(255).collect();

    let existing = sqlx::query(
        "SELECT name, field_type FROM public.knowledge_metadata_field WHERE id = $1 AND dataset_id = $2 LIMIT 1",
    )
    .bind(field_id)
    .bind(dataset_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询元数据字段失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("元数据字段不存在。"))?;

    let old_name: String = existing.try_get("name").unwrap_or_default();
    let field_type: String = existing.try_get("field_type").unwrap_or_default();

    let _ = sqlx::query(
        "UPDATE public.knowledge_metadata_field SET name = $3, updated_at = NOW() WHERE id = $1 AND dataset_id = $2",
    )
    .bind(field_id)
    .bind(dataset_id)
    .bind(&truncated_name)
    .execute(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("更新元数据字段失败：{error}")))?;

    if old_name != truncated_name {
        let _ = sqlx::query(
            "UPDATE public.knowledge_document
             SET doc_metadata = (doc_metadata - $2) || jsonb_build_object($3, doc_metadata -> $2),
                 updated_at = NOW()
             WHERE dataset_id = $1 AND doc_metadata ? $2",
        )
        .bind(dataset_id)
        .bind(&old_name)
        .bind(&truncated_name)
        .execute(&state.pool)
        .await;
    }

    Ok(Json(json!({
        "id": field_id.to_string(),
        "name": truncated_name,
        "field_type": field_type,
        "is_built_in": false
    })))
}

async fn delete_metadata(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path((dataset_id, field_id)): Path<(Uuid, Uuid)>,
) -> Result<StatusCode, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;
    let field_name: Option<String> = sqlx::query_scalar(
        "DELETE FROM public.knowledge_metadata_field WHERE id = $1 AND dataset_id = $2 RETURNING name",
    )
    .bind(field_id)
    .bind(dataset_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("删除元数据字段失败：{error}")))?;

    if let Some(name) = field_name {
        let _ = sqlx::query(
            "UPDATE public.knowledge_document
             SET doc_metadata = doc_metadata - $2, updated_at = NOW()
             WHERE dataset_id = $1 AND doc_metadata ? $2",
        )
        .bind(dataset_id)
        .bind(&name)
        .execute(&state.pool)
        .await;
    }
    Ok(StatusCode::NO_CONTENT)
}

async fn batch_update_document_metadata(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_manage(&state.pool, &caller, dataset_id).await?;
    let operations = payload
        .get("operation_data")
        .and_then(Value::as_array)
        .ok_or_else(|| PluginError::bad_request("operation_data 必须是数组。"))?;

    let mut updated_count = 0usize;
    for item in operations {
        let Some(raw_document_id) = item.get("document_id").and_then(Value::as_str) else {
            continue;
        };
        let Ok(document_id) = Uuid::parse_str(raw_document_id.trim()) else {
            continue;
        };
        let Some(metadata_map) = item.get("metadata").filter(|value| value.is_object()) else {
            continue;
        };
        let result = sqlx::query(
            "UPDATE public.knowledge_document
             SET doc_metadata = COALESCE(doc_metadata, '{}'::jsonb) || $3::jsonb,
                 updated_at = NOW()
             WHERE id = $1 AND dataset_id = $2",
        )
        .bind(document_id)
        .bind(dataset_id)
        .bind(metadata_map)
        .execute(&state.pool)
        .await
        .map_err(|error| PluginError::internal(format!("批量更新文档元数据失败：{error}")))?;
        if result.rows_affected() > 0 {
            updated_count += 1;
        }
    }
    Ok(Json(json!({ "updated_count": updated_count })))
}

pub async fn load_dataset_retrieval_context(
    pool: &PgPool,
    dataset_id: Uuid,
) -> Result<DatasetRetrievalContext, PluginError> {
    let row = sqlx::query(
        "SELECT id, name, provider, indexing_technique, embedding_provider,
                embedding_model, retrieval_model, built_in_field_enabled
         FROM public.knowledge_dataset
         WHERE id = $1
         LIMIT 1",
    )
    .bind(dataset_id)
    .fetch_optional(pool)
    .await
    .map_err(|error| PluginError::internal(format!("加载知识库检索配置失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("知识库不存在。"))?;

    Ok(DatasetRetrievalContext {
        id: row.try_get("id").unwrap_or(dataset_id),
        name: row.try_get("name").unwrap_or_default(),
        provider: row.try_get("provider").unwrap_or_default(),
        indexing_technique: row.try_get("indexing_technique").unwrap_or_default(),
        embedding_provider: row.try_get("embedding_provider").unwrap_or_default(),
        embedding_model: row.try_get("embedding_model").unwrap_or_default(),
        retrieval_model: row.try_get("retrieval_model").unwrap_or_else(|_| json!({})),
        built_in_field_enabled: row.try_get("built_in_field_enabled").unwrap_or(false),
    })
}

async fn hit_testing(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_view(&state.pool, &caller, dataset_id).await?;
    let query = payload
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if query.is_empty() {
        return Err(PluginError::bad_request("请输入测试查询语句。"));
    }

    let mut retrieval_override = payload
        .get("retrieval_model")
        .filter(|value| value.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}));
    if let Some(top_k) = payload.get("top_k").and_then(Value::as_u64)
        && let Some(object) = retrieval_override.as_object_mut()
    {
        object.insert("top_k".to_string(), json!(top_k));
    }
    let metadata_conditions = payload
        .get("metadata_filtering_conditions")
        .or_else(|| payload.get("metadata_conditions"))
        .filter(|value| value.is_object());

    let context = load_dataset_retrieval_context(&state.pool, dataset_id).await?;
    let runtime_config = load_runtime_global_config(&state).await?;

    let records = retrieve_dataset_from_pg(
        &state.pool,
        &state.http_client,
        &state.host_url,
        &context,
        &runtime_config,
        query,
        Some(&retrieval_override),
        metadata_conditions,
        "hit_testing",
        Some(caller.id),
        true,
        true,
    )
    .await
    .map_err(PluginError::bad_request)?;

    Ok(Json(json!({
        "query": { "content": query },
        "records": records
    })))
}

async fn list_queries(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(dataset_id): Path<Uuid>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let _ = require_dataset_view(&state.pool, &caller, dataset_id).await?;
    let rows = sqlx::query(
        "SELECT q.id, q.content, q.source, q.retrieval_params, q.hit_count, q.latency_ms,
                q.created_at, q.created_by_id::bigint AS created_by_id,
                COALESCE(u.username, '') AS username,
                COALESCE(u.first_name, '') AS first_name,
                COALESCE(u.avatar_file, '') AS avatar_file
         FROM public.knowledge_query_log q
         LEFT JOIN public.users_user u ON u.id = q.created_by_id
         WHERE q.dataset_id = $1
         ORDER BY q.created_at DESC
         LIMIT 50",
    )
    .bind(dataset_id)
    .fetch_all(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询检索日志失败：{error}")))?;

    let items: Vec<Value> = rows
        .into_iter()
        .map(|row| {
            let id: Uuid = row.try_get("id").unwrap_or_else(|_| Uuid::nil());
            let created_by_id: Option<i64> = row.try_get("created_by_id").ok().flatten();
            let username: String = row.try_get("username").unwrap_or_default();
            let first_name: String = row.try_get("first_name").unwrap_or_default();
            let avatar_file: String = row.try_get("avatar_file").unwrap_or_default();
            let created_by = if created_by_id.is_some() {
                format_user_display_name(&first_name, &username)
            } else {
                String::new()
            };
            let avatar_url = created_by_id
                .map(|user_id| format_user_avatar_url(user_id, &avatar_file))
                .unwrap_or_default();
            let created_at: Option<DateTime<Utc>> = row.try_get("created_at").ok();
            json!({
                "id": id.to_string(),
                "content": row.try_get::<String, _>("content").unwrap_or_default(),
                "source": row.try_get::<String, _>("source").unwrap_or_default(),
                "retrieval_params": row.try_get::<Value, _>("retrieval_params").unwrap_or_else(|_| json!({})),
                "hit_count": row.try_get::<i32, _>("hit_count").unwrap_or(0),
                "latency_ms": row.try_get::<i32, _>("latency_ms").unwrap_or(0),
                "created_by": created_by,
                "created_by_avatar_url": avatar_url,
                "created_at": created_at.map(|value| value.to_rfc3339())
            })
        })
        .collect();

    Ok(Json(Value::Array(items)))
}

#[derive(Deserialize)]
struct ExternalApiListQuery {
    project_id: Option<String>,
}

async fn serialize_external_apis(
    pool: &PgPool,
    rows: &[sqlx::postgres::PgRow],
) -> Result<Vec<Value>, PluginError> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let api_ids: Vec<Uuid> = rows
        .iter()
        .map(|row| row.try_get::<Uuid, _>("id").unwrap_or_else(|_| Uuid::nil()))
        .collect();
    let binding_rows = sqlx::query(
        "SELECT b.external_api_id, b.dataset_id, b.external_knowledge_id, COALESCE(d.name, '') AS dataset_name
         FROM public.knowledge_external_binding b
         LEFT JOIN public.knowledge_dataset d ON d.id = b.dataset_id
         WHERE b.external_api_id = ANY($1)",
    )
    .bind(&api_ids)
    .fetch_all(pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询外部知识库绑定关系失败：{error}")))?;

    let mut bindings_by_api: HashMap<Uuid, Vec<Value>> = HashMap::new();
    for row in binding_rows {
        let api_id: Uuid = row
            .try_get("external_api_id")
            .unwrap_or_else(|_| Uuid::nil());
        let dataset_id: Uuid = row.try_get("dataset_id").unwrap_or_else(|_| Uuid::nil());
        bindings_by_api.entry(api_id).or_default().push(json!({
            "dataset_id": dataset_id.to_string(),
            "dataset_name": row.try_get::<String, _>("dataset_name").unwrap_or_default(),
            "external_knowledge_id": row.try_get::<String, _>("external_knowledge_id").unwrap_or_default()
        }));
    }

    let items = rows
        .iter()
        .map(|row| {
            let id: Uuid = row.try_get("id").unwrap_or_else(|_| Uuid::nil());
            let api_key_encrypted: String = row.try_get("api_key_encrypted").unwrap_or_default();
            let created_at: Option<DateTime<Utc>> = row.try_get("created_at").ok();
            let updated_at: Option<DateTime<Utc>> = row.try_get("updated_at").ok();
            json!({
                "id": id.to_string(),
                "project_id": row.try_get::<Option<i32>, _>("project_id").ok().flatten(),
                "name": row.try_get::<String, _>("name").unwrap_or_default(),
                "description": row.try_get::<String, _>("description").unwrap_or_default(),
                "endpoint": row.try_get::<String, _>("endpoint").unwrap_or_default(),
                "has_api_key": !api_key_encrypted.trim().is_empty(),
                "bindings": bindings_by_api.remove(&id).unwrap_or_default(),
                "created_at": created_at.map(|value| value.to_rfc3339()),
                "updated_at": updated_at.map(|value| value.to_rfc3339())
            })
        })
        .collect();
    Ok(items)
}

async fn list_external_apis(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Query(query): Query<ExternalApiListQuery>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let project_id = match query
        .project_id
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        Some(raw) => {
            let parsed = raw
                .parse::<i32>()
                .map_err(|_| PluginError::bad_request("无效的 project_id。"))?;
            require_project_action(&state.pool, &caller, parsed, "knowledge.view").await?;
            Some(parsed)
        }
        None => None,
    };

    let rows = if caller.is_platform_owner() || project_id.is_some() {
        sqlx::query(
            "SELECT id, project_id, name, description, endpoint, api_key_encrypted, created_at, updated_at
             FROM public.knowledge_external_api
             WHERE ($1::int4 IS NULL OR project_id = $1 OR project_id IS NULL)
             ORDER BY updated_at DESC",
        )
        .bind(project_id)
        .fetch_all(&state.pool)
        .await
    } else {
        let viewable: Vec<i32> = list_user_project_ids(&state.pool, &caller, "knowledge.view")
            .await?
            .into_iter()
            .collect();
        sqlx::query(
            "SELECT id, project_id, name, description, endpoint, api_key_encrypted, created_at, updated_at
             FROM public.knowledge_external_api
             WHERE project_id IS NULL OR project_id = ANY($1)
             ORDER BY updated_at DESC",
        )
        .bind(&viewable)
        .fetch_all(&state.pool)
        .await
    }
    .map_err(|error| PluginError::internal(format!("查询外部知识库 API 失败：{error}")))?;

    let items = serialize_external_apis(&state.pool, &rows).await?;
    Ok(Json(Value::Array(items)))
}

async fn create_external_api(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Result<(StatusCode, Json<Value>), PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let project_id = payload
        .get("project_id")
        .and_then(|value| value.as_i64().map(|id| id as i32));
    if let Some(target_project) = project_id {
        require_project_action(&state.pool, &caller, target_project, "knowledge.manage").await?;
    } else {
        require_platform_permission(&state.pool, &caller, "platform.plugin_manage").await?;
    }

    let name = payload
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let endpoint = payload
        .get("endpoint")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .trim_end_matches('/');
    if name.is_empty() {
        return Err(PluginError::bad_request("外部知识库 API 名称不能为空。"));
    }
    let runtime_config = load_runtime_global_config(&state).await?;
    let _ = validate_outbound_url(endpoint, true, &runtime_config.web_crawler.allowed_hosts)
        .await
        .map_err(PluginError::bad_request)?;

    let raw_key = payload
        .get("api_key")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let encrypted_key = if raw_key.is_empty() {
        String::new()
    } else {
        encrypt_secret_text(&state.http_client, &state.host_url, raw_key).await?
    };

    let api_id = Uuid::now_v7();
    let row = sqlx::query(
        "INSERT INTO public.knowledge_external_api
         (id, project_id, name, description, endpoint, api_key_encrypted, created_by_id, created_at, updated_at)
         VALUES ($1, $2, $3, $4, $5, $6, $7, NOW(), NOW())
         RETURNING id, project_id, name, description, endpoint, api_key_encrypted, created_at, updated_at",
    )
    .bind(api_id)
    .bind(project_id)
    .bind(name.chars().take(255).collect::<String>())
    .bind(payload.get("description").and_then(Value::as_str).unwrap_or("").trim())
    .bind(endpoint.chars().take(1024).collect::<String>())
    .bind(&encrypted_key)
    .bind(caller.id)
    .fetch_one(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("创建外部知识库 API 失败：{error}")))?;

    let mut items = serialize_external_apis(&state.pool, &[row]).await?;
    Ok((StatusCode::CREATED, Json(items.remove(0))))
}

async fn update_external_api(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(api_id): Path<Uuid>,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let existing = sqlx::query(
        "SELECT project_id, name, description, endpoint, api_key_encrypted
         FROM public.knowledge_external_api WHERE id = $1 LIMIT 1",
    )
    .bind(api_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询外部知识库 API 失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("外部知识库 API 不存在。"))?;

    let project_id: Option<i32> = existing.try_get("project_id").ok().flatten();
    if let Some(target_project) = project_id {
        require_project_action(&state.pool, &caller, target_project, "knowledge.manage").await?;
    } else {
        require_platform_permission(&state.pool, &caller, "platform.plugin_manage").await?;
    }

    let mut name: String = existing.try_get("name").unwrap_or_default();
    let mut description: String = existing.try_get("description").unwrap_or_default();
    let mut endpoint: String = existing.try_get("endpoint").unwrap_or_default();
    let mut api_key_encrypted: String = existing.try_get("api_key_encrypted").unwrap_or_default();

    if let Some(raw_name) = payload.get("name").and_then(Value::as_str) {
        let trimmed = raw_name.trim();
        if trimmed.is_empty() {
            return Err(PluginError::bad_request("名称不能为空。"));
        }
        name = trimmed.chars().take(255).collect();
    }
    if let Some(raw_description) = payload.get("description").and_then(Value::as_str) {
        description = raw_description.trim().to_string();
    }
    if let Some(raw_endpoint) = payload.get("endpoint").and_then(Value::as_str) {
        let trimmed = raw_endpoint.trim().trim_end_matches('/');
        let runtime_config = load_runtime_global_config(&state).await?;
        let _ = validate_outbound_url(trimmed, true, &runtime_config.web_crawler.allowed_hosts)
            .await
            .map_err(PluginError::bad_request)?;
        endpoint = trimmed.chars().take(1024).collect();
    }
    if let Some(raw_key) = payload.get("api_key").and_then(Value::as_str)
        && raw_key != SECRET_MASK
    {
        let trimmed = raw_key.trim();
        api_key_encrypted = if trimmed.is_empty() {
            String::new()
        } else {
            encrypt_secret_text(&state.http_client, &state.host_url, trimmed).await?
        };
    }

    let updated = sqlx::query(
        "UPDATE public.knowledge_external_api
         SET name = $2, description = $3, endpoint = $4, api_key_encrypted = $5, updated_at = NOW()
         WHERE id = $1
         RETURNING id, project_id, name, description, endpoint, api_key_encrypted, created_at, updated_at",
    )
    .bind(api_id)
    .bind(&name)
    .bind(&description)
    .bind(&endpoint)
    .bind(&api_key_encrypted)
    .fetch_one(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("更新外部知识库 API 失败：{error}")))?;

    let mut items = serialize_external_apis(&state.pool, &[updated]).await?;
    Ok(Json(items.remove(0)))
}

async fn delete_external_api(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Path(api_id): Path<Uuid>,
) -> Result<StatusCode, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let project_id: Option<Option<i32>> = sqlx::query_scalar(
        "SELECT project_id FROM public.knowledge_external_api WHERE id = $1 LIMIT 1",
    )
    .bind(api_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询外部知识库 API 失败：{error}")))?;
    let Some(target_project) = project_id else {
        return Err(PluginError::not_found("外部知识库 API 不存在。"));
    };
    if let Some(target_project_id) = target_project {
        require_project_action(&state.pool, &caller, target_project_id, "knowledge.manage").await?;
    } else {
        require_platform_permission(&state.pool, &caller, "platform.plugin_manage").await?;
    }

    let has_bindings: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT 1 FROM public.knowledge_external_binding WHERE external_api_id = $1)",
    )
    .bind(api_id)
    .fetch_one(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("检查外部知识库绑定关系失败：{error}")))?;
    if has_bindings {
        return Err(PluginError::bad_request(
            "仍有外部知识库绑定此 API，请先删除对应外部知识库。",
        ));
    }

    let _ = sqlx::query("DELETE FROM public.knowledge_external_api WHERE id = $1")
        .bind(api_id)
        .execute(&state.pool)
        .await
        .map_err(|error| PluginError::internal(format!("删除外部知识库 API 失败：{error}")))?;
    Ok(StatusCode::NO_CONTENT)
}

async fn create_external_dataset(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Result<(StatusCode, Json<Value>), PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let project_id = payload
        .get("project_id")
        .and_then(|value| value.as_i64().map(|id| id as i32))
        .ok_or_else(|| PluginError::bad_request("无效的 project_id。"))?;
    require_project_action(&state.pool, &caller, project_id, "knowledge.manage").await?;

    let name = payload
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let api_id_str = payload
        .get("external_knowledge_api_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let external_knowledge_id = payload
        .get("external_knowledge_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if name.is_empty() || api_id_str.is_empty() || external_knowledge_id.is_empty() {
        return Err(PluginError::bad_request(
            "请填写外部知识库名称、外部 API 与 External Knowledge ID。",
        ));
    }
    let external_api_id = Uuid::parse_str(api_id_str)
        .map_err(|_| PluginError::bad_request("无效的 external_knowledge_api_id。"))?;

    let api_row = sqlx::query(
        "SELECT id, project_id FROM public.knowledge_external_api WHERE id = $1 LIMIT 1",
    )
    .bind(external_api_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询外部知识库 API 失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("外部知识库 API 不存在。"))?;
    let api_project_id: Option<i32> = api_row.try_get("project_id").ok().flatten();
    if let Some(bound_project) = api_project_id
        && bound_project != project_id
    {
        return Err(PluginError::forbidden("外部知识库 API 不属于目标项目。"));
    }

    let dataset_id = Uuid::now_v7();
    let retrieval_model = payload
        .get("external_retrieval_model")
        .filter(|value| value.is_object())
        .cloned()
        .unwrap_or_else(|| {
            json!({
                "top_k": 4,
                "score_threshold_enabled": false,
                "score_threshold": 0.5
            })
        });

    let mut transaction = state
        .pool
        .begin()
        .await
        .map_err(|error| PluginError::internal(format!("开启创建外部知识库事务失败：{error}")))?;

    let _ = sqlx::query(
        "INSERT INTO public.knowledge_dataset
         (id, project_id, name, description, provider, permission, is_shared,
          indexing_technique, doc_form, embedding_provider, embedding_model, vector_dimension,
          retrieval_model, built_in_field_enabled, enable_api, created_by_id, updated_by_id,
          created_at, updated_at)
         VALUES ($1, $2, $3, $4, 'external', $5, $6, 'economy', 'text_model', '', '', NULL,
                 $7, false, true, $8, $8, NOW(), NOW())",
    )
    .bind(dataset_id)
    .bind(project_id)
    .bind(name.chars().take(255).collect::<String>())
    .bind(payload.get("description").and_then(Value::as_str).unwrap_or("").trim())
    .bind(payload.get("permission").and_then(Value::as_str).unwrap_or("project_members"))
    .bind(payload.get("is_shared").and_then(Value::as_bool).unwrap_or(false))
    .bind(&retrieval_model)
    .bind(caller.id)
    .execute(&mut *transaction)
    .await
    .map_err(|error| PluginError::internal(format!("创建外部知识库失败：{error}")))?;

    let _ = sqlx::query(
        "INSERT INTO public.knowledge_external_binding
         (id, dataset_id, external_api_id, external_knowledge_id, created_by_id, created_at, updated_at)
         VALUES ($1, $2, $3, $4, $5, NOW(), NOW())",
    )
    .bind(Uuid::now_v7())
    .bind(dataset_id)
    .bind(external_api_id)
    .bind(external_knowledge_id.chars().take(512).collect::<String>())
    .bind(caller.id)
    .execute(&mut *transaction)
    .await
    .map_err(|error| PluginError::internal(format!("绑定外部知识库失败：{error}")))?;

    transaction
        .commit()
        .await
        .map_err(|error| PluginError::internal(format!("提交创建外部知识库事务失败：{error}")))?;

    let serialized = serialize_dataset_by_id(&state.pool, &caller, dataset_id).await?;
    Ok((StatusCode::CREATED, Json(serialized)))
}

async fn list_gitlab_repositories(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let project_id = query
        .get("project_id")
        .and_then(|value| value.trim().parse::<i32>().ok())
        .ok_or_else(|| PluginError::bad_request("无效的 project_id。"))?;
    require_project_action(&state.pool, &caller, project_id, "knowledge.manage").await?;
    let caller_headers = CallerForwardHeaders::from_headers(&headers);
    let raw = call_host_plugin_service(
        &state.http_client,
        &state.host_url,
        &caller_headers,
        "gitlab.repositories",
        "list_repositories",
        json!({
            "project_id": project_id,
            "search": query.get("search").cloned().unwrap_or_default(),
            "page": query.get("page").and_then(|value| value.parse::<i64>().ok()).unwrap_or(1),
            "per_page": query.get("per_page").and_then(|value| value.parse::<i64>().ok()).unwrap_or(50)
        }),
    )
    .await
    .map_err(PluginError::bad_gateway)?;

    let items = raw
        .as_array()
        .or_else(|| raw.get("items").and_then(Value::as_array))
        .or_else(|| raw.get("repositories").and_then(Value::as_array))
        .cloned()
        .unwrap_or_default();
    Ok(Json(json!({ "items": items })))
}

async fn list_gitlab_tree(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let project_id = query
        .get("project_id")
        .and_then(|value| value.trim().parse::<i32>().ok())
        .ok_or_else(|| PluginError::bad_request("无效的 project_id。"))?;
    require_project_action(&state.pool, &caller, project_id, "knowledge.manage").await?;
    let repository_id = query
        .get("repository_id")
        .map(String::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| PluginError::bad_request("缺少 repository_id 参数。"))?;
    let caller_headers = CallerForwardHeaders::from_headers(&headers);

    let branches_raw = call_host_plugin_service(
        &state.http_client,
        &state.host_url,
        &caller_headers,
        "gitlab.repositories",
        "list_branches",
        json!({
            "project_id": project_id,
            "repository_id": repository_id
        }),
    )
    .await
    .map_err(PluginError::bad_gateway)?;

    let tree_raw = call_host_plugin_service(
        &state.http_client,
        &state.host_url,
        &caller_headers,
        "gitlab.repositories",
        "list_tree",
        json!({
            "project_id": project_id,
            "repository_id": repository_id,
            "ref": query.get("ref").cloned().unwrap_or_default(),
            "path": query.get("path").cloned().unwrap_or_default(),
            "recursive": query.get("recursive").map(|value| value != "false").unwrap_or(true)
        }),
    )
    .await
    .map_err(PluginError::bad_gateway)?;

    Ok(Json(normalize_gitlab_tree_response(&branches_raw, &tree_raw)))
}

async fn list_feishu_wiki_children(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    let project_id = query
        .get("project_id")
        .and_then(|value| value.trim().parse::<i32>().ok())
        .ok_or_else(|| PluginError::bad_request("无效的 project_id。"))?;
    require_project_action(&state.pool, &caller, project_id, "knowledge.manage").await?;
    let space_id = query
        .get("space_id")
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| PluginError::bad_request("请提供飞书知识空间 space_id。"))?;
    let caller_headers = CallerForwardHeaders::from_headers(&headers);

    let raw = call_host_plugin_service(
        &state.http_client,
        &state.host_url,
        &caller_headers,
        "feishu.docs",
        "list_wiki_children",
        json!({
            "project_id": project_id,
            "space_id": space_id,
            "parent_node_token": query.get("parent_node_token").cloned().unwrap_or_default()
        }),
    )
    .await
    .map_err(PluginError::bad_gateway)?;

    let nodes = raw
        .as_array()
        .or_else(|| raw.get("nodes").and_then(Value::as_array))
        .or_else(|| raw.get("items").and_then(Value::as_array))
        .cloned()
        .unwrap_or_default();
    Ok(Json(json!({ "nodes": nodes })))
}

async fn admin_test_embedding(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    require_platform_permission(&state.pool, &caller, "platform.plugin_manage").await?;

    let provider_id = payload
        .get("provider_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let mut base_url = payload
        .get("base_url")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let mut api_key = payload
        .get("api_key")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let mut model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let mut dimensions: Option<i32> = payload
        .get("dimensions")
        .and_then(Value::as_i64)
        .map(|value| value as i32);

    if base_url.is_empty() || api_key == SECRET_MASK {
        let runtime_config = load_runtime_global_config(&state).await?;
        let (resolved_provider, resolved_model) = runtime_config
            .resolve_embedding_provider(provider_id, &model)
            .map_err(PluginError::bad_request)?;
        if base_url.is_empty() {
            base_url = resolved_provider.base_url;
        }
        api_key = resolved_provider.api_key;
        if model.is_empty() {
            model = resolved_model;
        }
        if dimensions.is_none() {
            dimensions = resolved_provider.dimensions;
        }
    }
    if model.is_empty() {
        model = "text-embedding-3-small".to_string();
    }

    let vectors = embed_texts_remote(
        &state.http_client,
        &base_url,
        &api_key,
        &model,
        &["TaskNexus 知识库连通性测试".to_string()],
        1,
        15,
        dimensions,
    )
    .await
    .map_err(PluginError::bad_gateway)?;
    let dimension = vectors.first().map(Vec::len).unwrap_or(0);
    Ok(Json(json!({
        "ok": true,
        "dimension": dimension,
        "detail": format!("Embedding 接口连通成功，向量维度：{dimension}。")
    })))
}

async fn admin_test_rerank(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    require_platform_permission(&state.pool, &caller, "platform.plugin_manage").await?;

    let provider_id = payload
        .get("provider_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let mut base_url = payload
        .get("base_url")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .trim_end_matches('/')
        .to_string();
    let mut api_key = payload
        .get("api_key")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let mut model = payload
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();

    if base_url.is_empty() || api_key == SECRET_MASK {
        let runtime_config = load_runtime_global_config(&state).await?;
        let (resolved_provider, resolved_model) = runtime_config
            .resolve_rerank_provider(provider_id, &model)
            .map_err(PluginError::bad_request)?;
        if base_url.is_empty() {
            base_url = resolved_provider.base_url.trim_end_matches('/').to_string();
        }
        api_key = resolved_provider.api_key;
        if model.is_empty() {
            model = resolved_model;
        }
    }

    let endpoint = if base_url.ends_with("/rerank") {
        base_url
    } else {
        format!("{base_url}/rerank")
    };
    let mut request = state
        .http_client
        .post(&endpoint)
        .timeout(Duration::from_secs(15))
        .json(&json!({
            "model": model,
            "query": "TaskNexus 知识库",
            "documents": ["TaskNexus 知识库支持混合检索", "今日天气晴朗"],
            "top_n": 2
        }));
    if !api_key.is_empty() {
        request = request.header("Authorization", format!("Bearer {api_key}"));
    }
    let response = request
        .send()
        .await
        .map_err(|error| PluginError::bad_gateway(format!("连接 Rerank 接口失败：{error}")))?;
    if !response.status().is_success() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        return Err(PluginError::bad_gateway(format!(
            "Rerank 接口返回异常（HTTP {}）：{}",
            status.as_u16(),
            text.chars().take(300).collect::<String>()
        )));
    }
    Ok(Json(json!({ "ok": true, "detail": "Rerank 接口连通成功。" })))
}

async fn admin_test_vector_store(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    payload: Option<Json<Value>>,
) -> Result<Json<Value>, PluginError> {
    let caller = authenticate_http_caller(&state.pool, &headers, &state.internal_token).await?;
    require_platform_permission(&state.pool, &caller, "platform.plugin_manage").await?;

    let runtime_config = load_runtime_global_config(&state).await?;
    let mut target_vector_config = runtime_config.vector_store.clone();
    if let Some(Json(override_value)) = payload
        && let Some(override_object) = override_value.as_object()
        && !override_object.is_empty()
    {
        let backend = override_object
            .get("backend")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .unwrap_or(&target_vector_config.backend)
            .to_string();
        let qdrant_url = override_object
            .get("qdrant_url")
            .and_then(Value::as_str)
            .map(|value| value.trim().trim_end_matches('/').to_string())
            .unwrap_or_else(|| target_vector_config.qdrant_url.clone());
        let qdrant_api_key = match override_object.get("qdrant_api_key").and_then(Value::as_str) {
            Some(raw_key) if raw_key.trim() == SECRET_MASK => {
                target_vector_config.qdrant_api_key.clone()
            }
            Some(raw_key) => raw_key.trim().to_string(),
            None => target_vector_config.qdrant_api_key.clone(),
        };
        let qdrant_collection_prefix = override_object
            .get("qdrant_collection_prefix")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| target_vector_config.qdrant_collection_prefix.clone());
        let pgvector_table = override_object
            .get("pgvector_table")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| target_vector_config.pgvector_table.clone());
        target_vector_config = VectorStoreRuntimeConfig {
            backend,
            qdrant_url,
            qdrant_api_key,
            qdrant_collection_prefix,
            pgvector_table,
        };
    }

    let store = VectorStore::from_config(&target_vector_config).map_err(PluginError::bad_request)?;
    let probe = store
        .health_check(&state.pool, &state.http_client)
        .await
        .map_err(PluginError::bad_gateway)?;
    Ok(Json(probe))
}

async fn public_retrieval(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    let caller = match authenticate_http_caller(&state.pool, &headers, &state.internal_token).await {
        Ok(user) => user,
        Err(error) => return error.into_response(),
    };
    let knowledge_id = payload
        .get("knowledge_id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let query = payload
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if knowledge_id.is_empty() || query.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error_code": 2001, "error_msg": "knowledge_id 与 query 均不能为空。" })),
        )
            .into_response();
    }
    let Ok(dataset_id) = Uuid::parse_str(knowledge_id) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error_code": 2001, "error_msg": "目标知识库不存在。" })),
        )
            .into_response();
    };
    let enable_api: Option<bool> = sqlx::query_scalar(
        "SELECT enable_api FROM public.knowledge_dataset WHERE id = $1 LIMIT 1",
    )
    .bind(dataset_id)
    .fetch_optional(&state.pool)
    .await
    .ok()
    .flatten();
    let Some(api_enabled) = enable_api else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "error_code": 2001, "error_msg": "目标知识库不存在。" })),
        )
            .into_response();
    };
    if !api_enabled {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "error_code": 1002, "error_msg": "该知识库未启用外部检索 API。" })),
        )
            .into_response();
    }
    if let Err(error) = require_dataset_view(&state.pool, &caller, dataset_id).await {
        return error.into_response();
    }

    let mut override_map = Map::new();
    if let Some(setting) = payload.get("retrieval_setting").and_then(Value::as_object) {
        if let Some(top_k) = setting.get("top_k").and_then(Value::as_u64) {
            override_map.insert("top_k".to_string(), json!(top_k));
        }
        if let Some(threshold) = setting.get("score_threshold").and_then(Value::as_f64) {
            override_map.insert("score_threshold_enabled".to_string(), json!(true));
            override_map.insert("score_threshold".to_string(), json!(threshold));
        }
    }
    let metadata_condition = payload
        .get("metadata_condition")
        .filter(|value| value.is_object());

    let context = match load_dataset_retrieval_context(&state.pool, dataset_id).await {
        Ok(loaded) => loaded,
        Err(error) => return error.into_response(),
    };
    let runtime_config = match load_runtime_global_config(&state).await {
        Ok(loaded) => loaded,
        Err(error) => return error.into_response(),
    };
    let hits = match retrieve_dataset_from_pg(
        &state.pool,
        &state.http_client,
        &state.host_url,
        &context,
        &runtime_config,
        query,
        Some(&Value::Object(override_map)),
        metadata_condition,
        "api",
        Some(caller.id),
        true,
        true,
    )
    .await
    {
        Ok(records) => records,
        Err(error) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error_code": 2002, "error_msg": error })),
            )
                .into_response();
        }
    };

    let records: Vec<Value> = hits
        .into_iter()
        .map(|hit| {
            let base_content = hit.get("content").and_then(Value::as_str).unwrap_or("");
            let answer = hit.get("answer").and_then(Value::as_str).unwrap_or("");
            let content = if answer.is_empty() {
                base_content.to_string()
            } else {
                format!("Q: {base_content}\nA: {answer}")
            };
            let mut metadata = hit
                .get("metadata")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            metadata.insert(
                "document_id".to_string(),
                hit.get("document_id").cloned().unwrap_or_else(|| json!("")),
            );
            metadata.insert(
                "segment_id".to_string(),
                hit.get("segment_id").cloned().unwrap_or_else(|| json!("")),
            );
            json!({
                "content": content,
                "score": hit.get("score").cloned().unwrap_or_else(|| json!(0.0)),
                "title": hit.get("document_name").cloned().unwrap_or_else(|| json!("")),
                "metadata": Value::Object(metadata)
            })
        })
        .collect();
    Json(json!({ "records": records })).into_response()
}
