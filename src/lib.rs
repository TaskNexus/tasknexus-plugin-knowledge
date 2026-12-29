use std::path::PathBuf;
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, patch, post},
};
use chrono::{DateTime, Utc};
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tower::Layer;
use tower_http::cors::CorsLayer;
use tower_http::normalize_path::{NormalizePath, NormalizePathLayer};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TextChunk {
    pub index: usize,
    pub content: String,
    pub char_start: usize,
    pub char_end: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeDatasetRecord {
    pub id: Uuid,
    pub project_id: String,
    pub name: String,
    pub description: String,
    pub provider: String,
    pub permission: String,
    pub indexing_technique: String,
    pub doc_form: String,
    pub document_count: usize,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeDocumentRecord {
    pub id: Uuid,
    pub dataset_id: Uuid,
    pub name: String,
    pub data_source_type: String,
    pub indexing_status: String,
    pub word_count: usize,
    pub enabled: bool,
    pub archived: bool,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeSegmentRecord {
    pub id: Uuid,
    pub dataset_id: Uuid,
    pub document_id: Uuid,
    pub position: usize,
    pub content: String,
    pub embedding: Vec<f32>,
    pub enabled: bool,
    pub hit_count: u64,
    pub created_at: DateTime<Utc>,
}

pub struct KnowledgePluginState {
    pub data_dir: Option<PathBuf>,
    pub datasets: DashMap<Uuid, KnowledgeDatasetRecord>,
    pub documents: DashMap<Uuid, KnowledgeDocumentRecord>,
    pub segments: DashMap<Uuid, KnowledgeSegmentRecord>,
    pub metadata_fields: DashMap<Uuid, Value>,
    pub external_apis: DashMap<Uuid, Value>,
    pub query_logs: DashMap<Uuid, Vec<Value>>,
}

impl Default for KnowledgePluginState {
    fn default() -> Self {
        Self::new(None)
    }
}

impl KnowledgePluginState {
    pub fn new(data_dir: Option<PathBuf>) -> Self {
        Self {
            data_dir,
            datasets: DashMap::new(),
            documents: DashMap::new(),
            segments: DashMap::new(),
            metadata_fields: DashMap::new(),
            external_apis: DashMap::new(),
            query_logs: DashMap::new(),
        }
    }
}

pub fn split_text_chunks(
    text: &str,
    chunk_size: usize,
    overlap: usize,
) -> Result<Vec<TextChunk>, String> {
    if chunk_size == 0 {
        return Err("分块长度必须大于零".to_string());
    }
    if overlap >= chunk_size {
        return Err("重叠长度必须小于分块长度".to_string());
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return Ok(Vec::new());
    }
    let step = chunk_size - overlap;
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut index = 0usize;
    while start < chars.len() {
        let end = (start + chunk_size).min(chars.len());
        let content: String = chars[start..end].iter().collect();
        chunks.push(TextChunk {
            index,
            content,
            char_start: start,
            char_end: end,
        });
        if end == chars.len() {
            break;
        }
        start += step;
        index += 1;
    }
    Ok(chunks)
}

pub fn compute_hashed_embedding(text: &str, dimensions: usize) -> Vec<f32> {
    let dim = dimensions.max(16);
    let mut vector = vec![0.0f32; dim];
    let chars: Vec<char> = text.to_lowercase().chars().collect();
    for window_size in [1usize, 2usize] {
        if chars.len() < window_size {
            continue;
        }
        for slice in chars.windows(window_size) {
            let mut hash: u64 = 1469598103934665603;
            for character in slice {
                hash ^= *character as u64;
                hash = hash.wrapping_mul(1099511628211);
            }
            let bucket = (hash as usize) % dim;
            vector[bucket] += 1.0;
        }
    }
    let norm: f32 = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in &mut vector {
            *value /= norm;
        }
    }
    vector
}

pub fn cosine_similarity(vector_a: &[f32], vector_b: &[f32]) -> Result<f32, String> {
    if vector_a.is_empty() || vector_a.len() != vector_b.len() {
        return Err("向量维度不匹配或为空".to_string());
    }
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (value_a, value_b) in vector_a.iter().zip(vector_b.iter()) {
        let left = f64::from(*value_a);
        let right = f64::from(*value_b);
        dot += left * right;
        norm_a += left * left;
        norm_b += right * right;
    }
    let denominator = norm_a.sqrt() * norm_b.sqrt();
    if denominator == 0.0 {
        return Ok(0.0);
    }
    Ok((dot / denominator) as f32)
}

fn search_dataset_segments(
    state: &KnowledgePluginState,
    dataset_filter: Option<Uuid>,
    query: &str,
    top_k: usize,
) -> Vec<Value> {
    let query_vec = compute_hashed_embedding(query, 64);
    let mut scored: Vec<(f32, KnowledgeSegmentRecord)> = state
        .segments
        .iter()
        .filter(|entry| entry.enabled && dataset_filter.is_none_or(|id| entry.dataset_id == id))
        .map(|entry| {
            let score = cosine_similarity(&query_vec, &entry.embedding).unwrap_or(0.0);
            (score, entry.clone())
        })
        .collect();
    scored.sort_by(|left, right| right.0.total_cmp(&left.0));
    scored.truncate(top_k.max(1));
    scored
        .into_iter()
        .map(|(score, seg)| {
            let doc_title = state
                .documents
                .get(&seg.document_id)
                .map(|doc| doc.name.clone())
                .unwrap_or_default();
            json!({
                "segment_id": seg.id,
                "document_id": seg.document_id,
                "dataset_id": seg.dataset_id,
                "title": doc_title,
                "content": seg.content,
                "score": score,
                "metadata": { "position": seg.position }
            })
        })
        .collect()
}

pub fn build_router(state: Arc<KnowledgePluginState>) -> Router {
    Router::new()
        .route("/_internal/health", get(internal_health))
        .route("/_internal/mcp/{tool_name}/call", post(internal_call_mcp))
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
            post(create_document_by_text),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/create-by-feishu",
            post(create_document_by_text),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/create-by-gitlab",
            post(create_document_by_text),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/create-by-web",
            post(create_document_by_text),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/{doc_id}",
            get(get_document)
                .patch(update_document)
                .delete(delete_document),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/{doc_id}/action",
            post(document_action),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/{doc_id}/segments",
            get(list_segments).post(create_segment),
        )
        .route(
            "/api/knowledge/datasets/{dataset_id}/documents/{doc_id}/segments/{segment_id}",
            patch(update_segment).delete(delete_segment),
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
            "/api/knowledge/datasets/{dataset_id}/queries",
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
            get(list_gitlab_repos),
        )
        .route("/api/knowledge/sources/gitlab/tree", get(list_gitlab_tree))
        .route(
            "/api/knowledge/sources/feishu/wiki-children",
            get(list_feishu_wiki),
        )
        .route(
            "/api/knowledge/admin/test-embedding",
            post(test_admin_provider),
        )
        .route("/api/knowledge/admin/test-rerank", post(test_admin_provider))
        .route(
            "/api/knowledge/admin/test-vector-store",
            post(test_admin_provider),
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
    Json(json!({ "ok": true, "plugin_id": "knowledge", "version": "0.4.1" }))
}

async fn get_options() -> Json<Value> {
    Json(json!({
        "vector_stores": ["pg_builtin", "pgvector", "qdrant"],
        "embedding_providers": [],
        "rerank_providers": []
    }))
}

async fn upload_file() -> (StatusCode, Json<Value>) {
    (StatusCode::CREATED, Json(json!({ "file_id": Uuid::now_v7() })))
}

async fn estimate_indexing(Json(payload): Json<Value>) -> Json<Value> {
    let text = payload
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("");
    let chunks = split_text_chunks(text, 500, 50).unwrap_or_default();
    Json(json!({
        "total_segments": chunks.len(),
        "preview": chunks.into_iter().take(5).collect::<Vec<_>>()
    }))
}

async fn list_datasets(State(state): State<Arc<KnowledgePluginState>>) -> Json<Value> {
    let items: Vec<KnowledgeDatasetRecord> =
        state.datasets.iter().map(|entry| entry.clone()).collect();
    Json(json!({ "results": items, "count": items.len() }))
}

#[derive(Deserialize)]
struct CreateDatasetPayload {
    #[serde(default)]
    project_id: String,
    name: String,
    #[serde(default)]
    description: String,
    #[serde(default = "default_provider")]
    provider: String,
    #[serde(default = "default_permission")]
    permission: String,
    #[serde(default = "default_indexing")]
    indexing_technique: String,
    #[serde(default = "default_doc_form")]
    doc_form: String,
}

fn default_provider() -> String {
    "vendor".to_string()
}

fn default_permission() -> String {
    "project_members".to_string()
}

fn default_indexing() -> String {
    "high_quality".to_string()
}

fn default_doc_form() -> String {
    "text_model".to_string()
}

async fn create_dataset(
    State(state): State<Arc<KnowledgePluginState>>,
    Json(payload): Json<CreateDatasetPayload>,
) -> (StatusCode, Json<Value>) {
    let id = Uuid::now_v7();
    let now = Utc::now();
    let record = KnowledgeDatasetRecord {
        id,
        project_id: payload.project_id,
        name: payload.name,
        description: payload.description,
        provider: payload.provider,
        permission: payload.permission,
        indexing_technique: payload.indexing_technique,
        doc_form: payload.doc_form,
        document_count: 0,
        created_at: now,
        updated_at: now,
    };
    state.datasets.insert(id, record.clone());
    (StatusCode::CREATED, Json(serde_json::to_value(record).unwrap()))
}

async fn get_dataset(
    State(state): State<Arc<KnowledgePluginState>>,
    Path(dataset_id): Path<Uuid>,
) -> Response {
    match state.datasets.get(&dataset_id) {
        Some(record) => Json(serde_json::to_value(record.clone()).unwrap()).into_response(),
        None => (StatusCode::NOT_FOUND, Json(json!({ "detail": "知识库不存在" }))).into_response(),
    }
}

async fn update_dataset(
    State(state): State<Arc<KnowledgePluginState>>,
    Path(dataset_id): Path<Uuid>,
    Json(payload): Json<Value>,
) -> Response {
    let Some(mut entry) = state.datasets.get_mut(&dataset_id) else {
        return (StatusCode::NOT_FOUND, Json(json!({ "detail": "知识库不存在" }))).into_response();
    };
    if let Some(name) = payload.get("name").and_then(Value::as_str) {
        entry.name = name.to_string();
    }
    if let Some(description) = payload.get("description").and_then(Value::as_str) {
        entry.description = description.to_string();
    }
    entry.updated_at = Utc::now();
    Json(serde_json::to_value(entry.clone()).unwrap()).into_response()
}

async fn delete_dataset(
    State(state): State<Arc<KnowledgePluginState>>,
    Path(dataset_id): Path<Uuid>,
) -> StatusCode {
    state.datasets.remove(&dataset_id);
    StatusCode::NO_CONTENT
}

async fn get_permissions() -> Json<Value> {
    Json(json!({ "permission": "project_members", "user_ids": [] }))
}

async fn put_permissions(Json(payload): Json<Value>) -> Json<Value> {
    Json(payload)
}

async fn list_documents(
    State(state): State<Arc<KnowledgePluginState>>,
    Path(dataset_id): Path<Uuid>,
) -> Json<Value> {
    let items: Vec<KnowledgeDocumentRecord> = state
        .documents
        .iter()
        .filter(|entry| entry.dataset_id == dataset_id)
        .map(|entry| entry.clone())
        .collect();
    Json(json!({ "results": items, "count": items.len() }))
}

#[derive(Deserialize)]
struct CreateDocTextPayload {
    #[serde(default = "default_doc_name")]
    name: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    content: String,
    #[serde(default = "default_chunk_size")]
    chunk_size: usize,
    #[serde(default = "default_overlap")]
    overlap: usize,
}

fn default_doc_name() -> String {
    "未命名文档".to_string()
}

fn default_chunk_size() -> usize {
    500
}

fn default_overlap() -> usize {
    50
}

async fn create_document_by_text(
    State(state): State<Arc<KnowledgePluginState>>,
    Path(dataset_id): Path<Uuid>,
    Json(payload): Json<CreateDocTextPayload>,
) -> Response {
    if !state.datasets.contains_key(&dataset_id) {
        return (StatusCode::NOT_FOUND, Json(json!({ "detail": "知识库不存在" }))).into_response();
    }
    let body = if !payload.text.is_empty() {
        payload.text
    } else {
        payload.content
    };
    let chunks = match split_text_chunks(&body, payload.chunk_size, payload.overlap) {
        Ok(list) => list,
        Err(error) => return (StatusCode::BAD_REQUEST, Json(json!({ "detail": error }))).into_response(),
    };
    let doc_id = Uuid::now_v7();
    let now = Utc::now();
    let document = KnowledgeDocumentRecord {
        id: doc_id,
        dataset_id,
        name: payload.name,
        data_source_type: "manual_text".to_string(),
        indexing_status: "completed".to_string(),
        word_count: body.chars().count(),
        enabled: true,
        archived: false,
        created_at: now,
    };
    state.documents.insert(doc_id, document.clone());
    for chunk in &chunks {
        let seg_id = Uuid::now_v7();
        state.segments.insert(
            seg_id,
            KnowledgeSegmentRecord {
                id: seg_id,
                dataset_id,
                document_id: doc_id,
                position: chunk.index + 1,
                content: chunk.content.clone(),
                embedding: compute_hashed_embedding(&chunk.content, 64),
                enabled: true,
                hit_count: 0,
                created_at: now,
            },
        );
    }
    if let Some(mut dataset) = state.datasets.get_mut(&dataset_id) {
        dataset.document_count += 1;
        dataset.updated_at = Utc::now();
    }
    (
        StatusCode::CREATED,
        Json(json!({
            "document": document,
            "batch": Uuid::now_v7().simple().to_string(),
            "segment_count": chunks.len()
        })),
    )
        .into_response()
}

async fn get_document(
    State(state): State<Arc<KnowledgePluginState>>,
    Path((_dataset_id, doc_id)): Path<(Uuid, Uuid)>,
) -> Response {
    match state.documents.get(&doc_id) {
        Some(doc) => Json(serde_json::to_value(doc.clone()).unwrap()).into_response(),
        None => (StatusCode::NOT_FOUND, Json(json!({ "detail": "文档不存在" }))).into_response(),
    }
}

async fn update_document(
    State(state): State<Arc<KnowledgePluginState>>,
    Path((_dataset_id, doc_id)): Path<(Uuid, Uuid)>,
    Json(payload): Json<Value>,
) -> Response {
    let Some(mut doc) = state.documents.get_mut(&doc_id) else {
        return (StatusCode::NOT_FOUND, Json(json!({ "detail": "文档不存在" }))).into_response();
    };
    if let Some(name) = payload.get("name").and_then(Value::as_str) {
        doc.name = name.to_string();
    }
    Json(serde_json::to_value(doc.clone()).unwrap()).into_response()
}

async fn delete_document(
    State(state): State<Arc<KnowledgePluginState>>,
    Path((_dataset_id, doc_id)): Path<(Uuid, Uuid)>,
) -> StatusCode {
    state.documents.remove(&doc_id);
    state.segments.retain(|_, seg| seg.document_id != doc_id);
    StatusCode::NO_CONTENT
}

async fn document_action(
    State(state): State<Arc<KnowledgePluginState>>,
    Path((_dataset_id, doc_id)): Path<(Uuid, Uuid)>,
    Json(payload): Json<Value>,
) -> Response {
    let Some(mut doc) = state.documents.get_mut(&doc_id) else {
        return (StatusCode::NOT_FOUND, Json(json!({ "detail": "文档不存在" }))).into_response();
    };
    match payload.get("action").and_then(Value::as_str).unwrap_or("") {
        "disable" => doc.enabled = false,
        "enable" => doc.enabled = true,
        "archive" => doc.archived = true,
        _ => {}
    }
    Json(serde_json::to_value(doc.clone()).unwrap()).into_response()
}

async fn list_segments(
    State(state): State<Arc<KnowledgePluginState>>,
    Path((_dataset_id, doc_id)): Path<(Uuid, Uuid)>,
) -> Json<Value> {
    let mut items: Vec<KnowledgeSegmentRecord> = state
        .segments
        .iter()
        .filter(|entry| entry.document_id == doc_id)
        .map(|entry| entry.clone())
        .collect();
    items.sort_by_key(|item| item.position);
    Json(json!({ "results": items, "count": items.len() }))
}

async fn create_segment(
    State(state): State<Arc<KnowledgePluginState>>,
    Path((dataset_id, doc_id)): Path<(Uuid, Uuid)>,
    Json(payload): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let content = payload
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let seg_id = Uuid::now_v7();
    let record = KnowledgeSegmentRecord {
        id: seg_id,
        dataset_id,
        document_id: doc_id,
        position: 1,
        embedding: compute_hashed_embedding(&content, 64),
        content,
        enabled: true,
        hit_count: 0,
        created_at: Utc::now(),
    };
    state.segments.insert(seg_id, record.clone());
    (StatusCode::CREATED, Json(serde_json::to_value(record).unwrap()))
}

async fn update_segment(
    State(state): State<Arc<KnowledgePluginState>>,
    Path((_dataset_id, _doc_id, segment_id)): Path<(Uuid, Uuid, Uuid)>,
    Json(payload): Json<Value>,
) -> Response {
    let Some(mut entry) = state.segments.get_mut(&segment_id) else {
        return (StatusCode::NOT_FOUND, Json(json!({ "detail": "分段不存在" }))).into_response();
    };
    if let Some(content) = payload.get("content").and_then(Value::as_str) {
        entry.content = content.to_string();
        entry.embedding = compute_hashed_embedding(content, 64);
    }
    Json(serde_json::to_value(entry.clone()).unwrap()).into_response()
}

async fn delete_segment(
    State(state): State<Arc<KnowledgePluginState>>,
    Path((_dataset_id, _doc_id, segment_id)): Path<(Uuid, Uuid, Uuid)>,
) -> StatusCode {
    state.segments.remove(&segment_id);
    StatusCode::NO_CONTENT
}

async fn list_metadata(State(state): State<Arc<KnowledgePluginState>>) -> Json<Value> {
    let items: Vec<Value> = state
        .metadata_fields
        .iter()
        .map(|entry| entry.clone())
        .collect();
    Json(Value::Array(items))
}

async fn create_metadata(
    State(state): State<Arc<KnowledgePluginState>>,
    Json(mut payload): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let id = Uuid::now_v7();
    payload["id"] = json!(id);
    state.metadata_fields.insert(id, payload.clone());
    (StatusCode::CREATED, Json(payload))
}

async fn update_metadata(
    State(state): State<Arc<KnowledgePluginState>>,
    Path((_dataset_id, field_id)): Path<(Uuid, Uuid)>,
    Json(mut payload): Json<Value>,
) -> Json<Value> {
    payload["id"] = json!(field_id);
    state.metadata_fields.insert(field_id, payload.clone());
    Json(payload)
}

async fn delete_metadata(
    State(state): State<Arc<KnowledgePluginState>>,
    Path((_dataset_id, field_id)): Path<(Uuid, Uuid)>,
) -> StatusCode {
    state.metadata_fields.remove(&field_id);
    StatusCode::NO_CONTENT
}

#[derive(Deserialize)]
struct HitTestingPayload {
    query: String,
    #[serde(default = "default_top_k")]
    top_k: usize,
}

fn default_top_k() -> usize {
    5
}

async fn hit_testing(
    State(state): State<Arc<KnowledgePluginState>>,
    Path(dataset_id): Path<Uuid>,
    Json(payload): Json<HitTestingPayload>,
) -> Json<Value> {
    let records = search_dataset_segments(&state, Some(dataset_id), &payload.query, payload.top_k);
    state
        .query_logs
        .entry(dataset_id)
        .or_default()
        .push(json!({
            "query": payload.query,
            "hit_count": records.len(),
            "created_at": Utc::now()
        }));
    Json(json!({ "query": payload.query, "records": records }))
}

async fn list_queries(
    State(state): State<Arc<KnowledgePluginState>>,
    Path(dataset_id): Path<Uuid>,
) -> Json<Value> {
    let items = state
        .query_logs
        .get(&dataset_id)
        .map(|entry| entry.clone())
        .unwrap_or_default();
    Json(json!({ "results": items }))
}

async fn list_external_apis(State(state): State<Arc<KnowledgePluginState>>) -> Json<Value> {
    let items: Vec<Value> = state
        .external_apis
        .iter()
        .map(|entry| entry.clone())
        .collect();
    Json(Value::Array(items))
}

async fn create_external_api(
    State(state): State<Arc<KnowledgePluginState>>,
    Json(mut payload): Json<Value>,
) -> (StatusCode, Json<Value>) {
    let id = Uuid::now_v7();
    payload["id"] = json!(id);
    state.external_apis.insert(id, payload.clone());
    (StatusCode::CREATED, Json(payload))
}

async fn update_external_api(
    State(state): State<Arc<KnowledgePluginState>>,
    Path(api_id): Path<Uuid>,
    Json(mut payload): Json<Value>,
) -> Json<Value> {
    payload["id"] = json!(api_id);
    state.external_apis.insert(api_id, payload.clone());
    Json(payload)
}

async fn delete_external_api(
    State(state): State<Arc<KnowledgePluginState>>,
    Path(api_id): Path<Uuid>,
) -> StatusCode {
    state.external_apis.remove(&api_id);
    StatusCode::NO_CONTENT
}

async fn create_external_dataset(Json(payload): Json<Value>) -> (StatusCode, Json<Value>) {
    (StatusCode::CREATED, Json(payload))
}

async fn list_gitlab_repos() -> Json<Value> {
    Json(json!({ "repositories": [] }))
}

async fn list_gitlab_tree() -> Json<Value> {
    Json(json!({ "items": [] }))
}

async fn list_feishu_wiki() -> Json<Value> {
    Json(json!({ "items": [] }))
}

async fn test_admin_provider() -> Json<Value> {
    Json(json!({ "ok": true }))
}

#[derive(Deserialize)]
struct PublicRetrievalPayload {
    knowledge_id: Option<Uuid>,
    query: String,
    #[serde(default)]
    retrieval_setting: Option<Value>,
}

async fn public_retrieval(
    State(state): State<Arc<KnowledgePluginState>>,
    Json(payload): Json<PublicRetrievalPayload>,
) -> Json<Value> {
    let top_k = payload
        .retrieval_setting
        .as_ref()
        .and_then(|s| s.get("top_k"))
        .and_then(Value::as_u64)
        .unwrap_or(5) as usize;
    let records = search_dataset_segments(&state, payload.knowledge_id, &payload.query, top_k);
    Json(json!({ "records": records }))
}

async fn stream_scoped_mcp(
    State(state): State<Arc<KnowledgePluginState>>,
    Path(_lease_id): Path<String>,
    Json(request): Json<Value>,
) -> Json<Value> {
    let id = request.get("id").cloned().unwrap_or(Value::Null);
    let method = request
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or_default();
    match method {
        "tools/list" => Json(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": {
                "tools": [
                    { "name": "knowledge_list_bound", "description": "列出当前会话绑定的知识库" },
                    { "name": "knowledge_search", "description": "检索知识库相关片段" },
                    { "name": "knowledge_read_document", "description": "读取知识库文档全文" }
                ]
            }
        })),
        "tools/call" => {
            let query = request
                .pointer("/params/arguments/query")
                .and_then(Value::as_str)
                .unwrap_or("");
            let records = search_dataset_segments(&state, None, query, 5);
            Json(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "content": [{ "type": "text", "text": serde_json::to_string(&records).unwrap_or_default() }],
                    "structuredContent": { "records": records }
                }
            }))
        }
        _ => Json(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": { "ok": true }
        })),
    }
}

async fn internal_call_mcp(
    State(state): State<Arc<KnowledgePluginState>>,
    Path(tool_name): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    let arguments = body.get("arguments").cloned().unwrap_or_else(|| json!({}));
    match tool_name.as_str() {
        "knowledge_list" => list_datasets(State(state)).await.into_response(),
        "knowledge_retrieve" => {
            let query = arguments
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("");
            let top_k = arguments
                .get("top_k")
                .and_then(Value::as_u64)
                .unwrap_or(5) as usize;
            let records = search_dataset_segments(&state, None, query, top_k);
            Json(json!({ "records": records })).into_response()
        }
        "knowledge_get_document" => {
            let doc_id = arguments
                .get("document_id")
                .and_then(Value::as_str)
                .and_then(|s| Uuid::parse_str(s).ok());
            match doc_id.and_then(|id| state.documents.get(&id).map(|entry| entry.clone())) {
                Some(doc) => {
                    let segments: Vec<String> = state
                        .segments
                        .iter()
                        .filter(|seg| seg.document_id == doc.id)
                        .map(|seg| seg.content.clone())
                        .collect();
                    Json(json!({ "document": doc, "content": segments.join("\n") })).into_response()
                }
                None => (StatusCode::NOT_FOUND, Json(json!({ "error": "文档不存在" }))).into_response(),
            }
        }
        other => (
            StatusCode::NOT_FOUND,
            Json(json!({ "error": format!("未知知识库 MCP 工具：{other}") })),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use tower::ServiceExt;

    #[tokio::test]
    async fn ingests_chunks_and_retrieves_relevant_segments() {
        let state = Arc::new(KnowledgePluginState::new(None));
        let service = build_service(state);

        let ds_res = service
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/knowledge/datasets/")
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "name": "运维手册" }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ds_res.status(), StatusCode::CREATED);
        let ds: Value = serde_json::from_slice(
            &axum::body::to_bytes(ds_res.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        let ds_id = ds["id"].as_str().unwrap();

        let doc_res = service
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/knowledge/datasets/{ds_id}/documents/create-by-text/"))
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "name": "K8s 排障",
                            "text": "当 Pod 出现 CrashLoopBackOff 时请检查容器日志与内存上限配置。"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(doc_res.status(), StatusCode::CREATED);

        let hit_res = service
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/knowledge/datasets/{ds_id}/hit-testing/"))
                    .header("content-type", "application/json")
                    .body(Body::from(json!({ "query": "Pod CrashLoopBackOff 日志" }).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(hit_res.status(), StatusCode::OK);
        let hits: Value = serde_json::from_slice(
            &axum::body::to_bytes(hit_res.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(hits["records"].as_array().unwrap().len(), 1);
        assert!(hits["records"][0]["score"].as_f64().unwrap() > 0.3);
    }
}
