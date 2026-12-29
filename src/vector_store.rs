use std::collections::{HashMap, HashSet};
use std::time::Duration;

use regex::Regex;
use serde_json::{Value, json};
use sqlx::{PgPool, Row};
use uuid::Uuid;

use crate::config::{
    EmbeddingProviderRuntimeConfig, VectorStoreRuntimeConfig, decrypt_secret_text,
};
use crate::rag::{bytes_to_vector, compute_text_hash, normalize_vector, vector_to_bytes};
use crate::security::post_json_with_ssrf_guard;

#[derive(Debug, Clone)]
pub struct VectorRecord {
    pub index_node_id: String,
    pub document_id: Uuid,
    pub segment_id: Uuid,
    pub content: String,
    pub vector: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct VectorSearchHit {
    pub index_node_id: String,
    pub document_id: Uuid,
    pub segment_id: Uuid,
    pub content: String,
    pub score: f64,
}

#[derive(Debug, Clone)]
pub enum VectorStore {
    PgBuiltin,
    PgVector {
        table_name: String,
    },
    Qdrant {
        base_url: String,
        api_key: String,
        collection_prefix: String,
        timeout_seconds: u64,
    },
}

pub fn validate_pgvector_table_name(table_name: &str) -> Result<String, String> {
    let trimmed = table_name.trim();
    let table_regex = Regex::new(r"^[a-z_][a-z0-9_]{0,62}$").unwrap();
    if !table_regex.is_match(trimmed) {
        return Err("pgvector 表名仅允许小写字母、数字和下划线。".to_string());
    }
    Ok(trimmed.to_string())
}

pub fn format_pgvector_literal(vector: &[f32]) -> String {
    let parts: Vec<String> = vector.iter().map(|value| format!("{value:.7}")).collect();
    format!("[{}]", parts.join(","))
}

pub fn build_pgvector_search_sql(
    table_name: &str,
    has_document_filter: bool,
) -> Result<String, String> {
    let safe_table = validate_pgvector_table_name(table_name)?;
    if has_document_filter {
        Ok(format!(
            "SELECT index_node_id, document_id, segment_id, content, \
                    1 - (embedding <=> $1::vector) AS similarity \
             FROM {safe_table} \
             WHERE dataset_id = $2 AND dimension = $3 AND document_id = ANY($4::uuid[]) \
             ORDER BY embedding <=> $1::vector ASC \
             LIMIT $5"
        ))
    } else {
        Ok(format!(
            "SELECT index_node_id, document_id, segment_id, content, \
                    1 - (embedding <=> $1::vector) AS similarity \
             FROM {safe_table} \
             WHERE dataset_id = $2 AND dimension = $3 \
             ORDER BY embedding <=> $1::vector ASC \
             LIMIT $4"
        ))
    }
}

pub fn qdrant_collection_name(collection_prefix: &str, dataset_id: Uuid) -> String {
    let normalized_id = dataset_id.to_string().replace('-', "_");
    format!("{collection_prefix}_{normalized_id}")
}

pub fn build_qdrant_upsert_payload(dataset_id: Uuid, records: &[VectorRecord]) -> Value {
    let points: Vec<Value> = records
        .iter()
        .map(|record| {
            let normalized = normalize_vector(&record.vector);
            json!({
                "id": record.index_node_id,
                "vector": normalized,
                "payload": {
                    "dataset_id": dataset_id.to_string(),
                    "document_id": record.document_id.to_string(),
                    "segment_id": record.segment_id.to_string(),
                    "index_node_id": record.index_node_id,
                    "content": record.content
                }
            })
        })
        .collect();
    json!({ "points": points })
}

pub fn build_qdrant_search_payload(
    query_vector: &[f32],
    top_k: usize,
    score_threshold: Option<f64>,
    document_ids_filter: Option<&[Uuid]>,
) -> Value {
    let normalized = normalize_vector(query_vector);
    let mut body = json!({
        "vector": normalized,
        "limit": top_k.max(1),
        "with_payload": true
    });
    if let Some(object) = body.as_object_mut() {
        if let Some(threshold) = score_threshold {
            object.insert("score_threshold".to_string(), json!(threshold));
        }
        if let Some(document_ids) = document_ids_filter {
            let id_strings: Vec<String> = document_ids.iter().map(Uuid::to_string).collect();
            object.insert(
                "filter".to_string(),
                json!({
                    "must": [
                        {
                            "key": "document_id",
                            "match": { "any": id_strings }
                        }
                    ]
                }),
            );
        }
    }
    body
}

pub fn build_qdrant_delete_nodes_payload(node_ids: &[String]) -> Value {
    json!({ "points": node_ids })
}

pub fn build_qdrant_delete_document_payload(document_id: Uuid) -> Value {
    json!({
        "filter": {
            "must": [
                {
                    "key": "document_id",
                    "match": { "value": document_id.to_string() }
                }
            ]
        }
    })
}

pub fn build_external_kb_retrieval_request(
    endpoint: &str,
    external_knowledge_id: &str,
    query: &str,
    top_k: usize,
    score_threshold: Option<f64>,
    metadata_conditions: Option<&Value>,
) -> (String, Value) {
    let trimmed = endpoint.trim().trim_end_matches('/');
    let retrieval_url = if trimmed.ends_with("/retrieval") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/retrieval")
    };
    let mut payload = json!({
        "knowledge_id": external_knowledge_id,
        "query": query,
        "retrieval_setting": {
            "top_k": top_k.max(1),
            "score_threshold": score_threshold.unwrap_or(0.0)
        }
    });
    if let Some(conditions) = metadata_conditions.filter(|value| value.is_object())
        && let Some(object) = payload.as_object_mut()
    {
        object.insert("metadata_condition".to_string(), conditions.clone());
    }
    (retrieval_url, payload)
}

impl VectorStore {
    pub fn from_config(config: &VectorStoreRuntimeConfig) -> Result<Self, String> {
        let backend = config.backend.trim();
        match backend {
            "pg_builtin" | "" => Ok(Self::PgBuiltin),
            "pgvector" => {
                let table_name = validate_pgvector_table_name(&config.pgvector_table)?;
                Ok(Self::PgVector { table_name })
            }
            "qdrant" => {
                let base_url = config.qdrant_url.trim().trim_end_matches('/').to_string();
                if base_url.is_empty() {
                    return Err("已选择 Qdrant 向量存储后端，但未配置 Qdrant 服务地址。".to_string());
                }
                Ok(Self::Qdrant {
                    base_url,
                    api_key: config.qdrant_api_key.trim().to_string(),
                    collection_prefix: if config.qdrant_collection_prefix.trim().is_empty() {
                        "tasknexus_kb".to_string()
                    } else {
                        config.qdrant_collection_prefix.trim().to_string()
                    },
                    timeout_seconds: 20,
                })
            }
            other => Err(format!("不支持的向量存储后端：{other}。")),
        }
    }

    async fn ensure_pgvector_table(pool: &PgPool, table_name: &str) -> Result<String, String> {
        let safe_table = validate_pgvector_table_name(table_name)?;
        let available: Option<i32> = sqlx::query_scalar(
            "SELECT 1 FROM pg_available_extensions WHERE name = 'vector' LIMIT 1",
        )
        .fetch_optional(pool)
        .await
        .map_err(|error| format!("检查 pgvector 扩展失败：{error}"))?;
        if available.is_none() {
            return Err(
                "当前 PostgreSQL 实例未安装 pgvector 扩展，请切换为 pg_builtin 或安装 pgvector。"
                    .to_string(),
            );
        }
        let _ = sqlx::query("CREATE EXTENSION IF NOT EXISTS vector")
            .execute(pool)
            .await
            .map_err(|error| format!("启用 pgvector 扩展失败：{error}"))?;
        let create_table_sql = format!(
            "CREATE TABLE IF NOT EXISTS {safe_table} ( \
                dataset_id UUID NOT NULL, \
                document_id UUID NOT NULL, \
                segment_id UUID NOT NULL, \
                index_node_id VARCHAR(64) NOT NULL, \
                dimension INTEGER NOT NULL, \
                content TEXT NOT NULL, \
                embedding vector NOT NULL, \
                PRIMARY KEY (dataset_id, index_node_id) \
            )"
        );
        let _ = sqlx::query(&create_table_sql)
            .execute(pool)
            .await
            .map_err(|error| format!("创建 pgvector 向量表失败：{error}"))?;
        let create_index_sql = format!(
            "CREATE INDEX IF NOT EXISTS {safe_table}_doc_idx ON {safe_table} (dataset_id, document_id)"
        );
        let _ = sqlx::query(&create_index_sql)
            .execute(pool)
            .await
            .map_err(|error| format!("创建 pgvector 文档索引失败：{error}"))?;
        Ok(safe_table)
    }

    fn apply_qdrant_headers(
        request: reqwest::RequestBuilder,
        api_key: &str,
    ) -> reqwest::RequestBuilder {
        let mut builder = request.header("Content-Type", "application/json");
        if !api_key.trim().is_empty() {
            builder = builder.header("api-key", api_key.trim());
        }
        builder
    }

    async fn ensure_qdrant_collection(
        http_client: &reqwest::Client,
        base_url: &str,
        api_key: &str,
        collection: &str,
        dimension: usize,
        timeout_seconds: u64,
    ) -> Result<(), String> {
        let collection_url = format!("{base_url}/collections/{collection}");
        let check = Self::apply_qdrant_headers(
            http_client
                .get(&collection_url)
                .timeout(Duration::from_secs(timeout_seconds)),
            api_key,
        )
        .send()
        .await
        .map_err(|error| format!("连接 Qdrant 检查集合失败：{error}"))?;
        if check.status().is_success() {
            return Ok(());
        }
        let create = Self::apply_qdrant_headers(
            http_client
                .put(&collection_url)
                .timeout(Duration::from_secs(timeout_seconds))
                .json(&json!({
                    "vectors": {
                        "size": dimension,
                        "distance": "Cosine"
                    }
                })),
            api_key,
        )
        .send()
        .await
        .map_err(|error| format!("创建 Qdrant 集合失败：{error}"))?;
        if !create.status().is_success() {
            let status = create.status();
            let text = create.text().await.unwrap_or_default();
            return Err(format!(
                "创建 Qdrant 集合失败（HTTP {}）：{}",
                status.as_u16(),
                text.chars().take(200).collect::<String>()
            ));
        }
        Ok(())
    }

    pub async fn upsert_vectors(
        &self,
        pool: &PgPool,
        http_client: &reqwest::Client,
        dataset_id: Uuid,
        records: &[VectorRecord],
    ) -> Result<(), String> {
        if records.is_empty() {
            return Ok(());
        }
        match self {
            Self::PgBuiltin => {
                for record in records {
                    let normalized = normalize_vector(&record.vector);
                    let _ = sqlx::query(
                        "INSERT INTO public.knowledge_vector_entry
                         (id, dataset_id, document_id, segment_id, index_node_id,
                          dimension, vector_bytes, content, created_at)
                         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, NOW())
                         ON CONFLICT (dataset_id, index_node_id) DO UPDATE
                         SET document_id = EXCLUDED.document_id,
                             segment_id = EXCLUDED.segment_id,
                             dimension = EXCLUDED.dimension,
                             vector_bytes = EXCLUDED.vector_bytes,
                             content = EXCLUDED.content",
                    )
                    .bind(Uuid::now_v7())
                    .bind(dataset_id)
                    .bind(record.document_id)
                    .bind(record.segment_id)
                    .bind(&record.index_node_id)
                    .bind(normalized.len() as i32)
                    .bind(vector_to_bytes(&normalized))
                    .bind(&record.content)
                    .execute(pool)
                    .await
                    .map_err(|error| format!("写入 PostgreSQL 内置向量记录失败：{error}"))?;
                }
                Ok(())
            }
            Self::PgVector { table_name } => {
                let safe_table = Self::ensure_pgvector_table(pool, table_name).await?;
                let upsert_sql = format!(
                    "INSERT INTO {safe_table} \
                        (dataset_id, document_id, segment_id, index_node_id, dimension, content, embedding) \
                     VALUES ($1, $2, $3, $4, $5, $6, $7::vector) \
                     ON CONFLICT (dataset_id, index_node_id) DO UPDATE SET \
                        document_id = EXCLUDED.document_id, \
                        segment_id = EXCLUDED.segment_id, \
                        dimension = EXCLUDED.dimension, \
                        content = EXCLUDED.content, \
                        embedding = EXCLUDED.embedding"
                );
                for record in records {
                    let normalized = normalize_vector(&record.vector);
                    let literal = format_pgvector_literal(&normalized);
                    let _ = sqlx::query(&upsert_sql)
                        .bind(dataset_id)
                        .bind(record.document_id)
                        .bind(record.segment_id)
                        .bind(&record.index_node_id)
                        .bind(normalized.len() as i32)
                        .bind(&record.content)
                        .bind(&literal)
                        .execute(pool)
                        .await
                        .map_err(|error| format!("写入 pgvector 向量记录失败：{error}"))?;
                }
                Ok(())
            }
            Self::Qdrant {
                base_url,
                api_key,
                collection_prefix,
                timeout_seconds,
            } => {
                let dimension = records[0].vector.len();
                let collection = qdrant_collection_name(collection_prefix, dataset_id);
                Self::ensure_qdrant_collection(
                    http_client,
                    base_url,
                    api_key,
                    &collection,
                    dimension,
                    *timeout_seconds,
                )
                .await?;
                let payload = build_qdrant_upsert_payload(dataset_id, records);
                let response = Self::apply_qdrant_headers(
                    http_client
                        .put(format!("{base_url}/collections/{collection}/points?wait=true"))
                        .timeout(Duration::from_secs(*timeout_seconds))
                        .json(&payload),
                    api_key,
                )
                .send()
                .await
                .map_err(|error| format!("写入 Qdrant 向量失败：{error}"))?;
                if !response.status().is_success() {
                    let status = response.status();
                    let text = response.text().await.unwrap_or_default();
                    return Err(format!(
                        "写入 Qdrant 向量失败（HTTP {}）：{}",
                        status.as_u16(),
                        text.chars().take(200).collect::<String>()
                    ));
                }
                Ok(())
            }
        }
    }

    pub async fn delete_by_node_ids(
        &self,
        pool: &PgPool,
        http_client: &reqwest::Client,
        dataset_id: Uuid,
        node_ids: &[String],
    ) -> Result<(), String> {
        if node_ids.is_empty() {
            return Ok(());
        }
        match self {
            Self::PgBuiltin => {
                let _ = sqlx::query(
                    "DELETE FROM public.knowledge_vector_entry WHERE dataset_id = $1 AND index_node_id = ANY($2)",
                )
                .bind(dataset_id)
                .bind(node_ids)
                .execute(pool)
                .await
                .map_err(|error| format!("删除 PostgreSQL 向量节点失败：{error}"))?;
                Ok(())
            }
            Self::PgVector { table_name } => {
                let safe_table = Self::ensure_pgvector_table(pool, table_name).await?;
                let delete_sql = format!(
                    "DELETE FROM {safe_table} WHERE dataset_id = $1 AND index_node_id = ANY($2)"
                );
                let _ = sqlx::query(&delete_sql)
                    .bind(dataset_id)
                    .bind(node_ids)
                    .execute(pool)
                    .await
                    .map_err(|error| format!("删除 pgvector 向量节点失败：{error}"))?;
                Ok(())
            }
            Self::Qdrant {
                base_url,
                api_key,
                collection_prefix,
                timeout_seconds,
            } => {
                let collection = qdrant_collection_name(collection_prefix, dataset_id);
                let response = Self::apply_qdrant_headers(
                    http_client
                        .post(format!(
                            "{base_url}/collections/{collection}/points/delete?wait=true"
                        ))
                        .timeout(Duration::from_secs(*timeout_seconds))
                        .json(&build_qdrant_delete_nodes_payload(node_ids)),
                    api_key,
                )
                .send()
                .await
                .map_err(|error| format!("删除 Qdrant 向量节点失败：{error}"))?;
                if !response.status().is_success() && response.status() != reqwest::StatusCode::NOT_FOUND
                {
                    let status = response.status();
                    let text = response.text().await.unwrap_or_default();
                    return Err(format!(
                        "删除 Qdrant 向量节点失败（HTTP {}）：{}",
                        status.as_u16(),
                        text.chars().take(200).collect::<String>()
                    ));
                }
                Ok(())
            }
        }
    }

    pub async fn delete_by_document_id(
        &self,
        pool: &PgPool,
        http_client: &reqwest::Client,
        dataset_id: Uuid,
        document_id: Uuid,
    ) -> Result<(), String> {
        match self {
            Self::PgBuiltin => {
                let _ = sqlx::query(
                    "DELETE FROM public.knowledge_vector_entry WHERE dataset_id = $1 AND document_id = $2",
                )
                .bind(dataset_id)
                .bind(document_id)
                .execute(pool)
                .await
                .map_err(|error| format!("按文档删除 PostgreSQL 向量失败：{error}"))?;
                Ok(())
            }
            Self::PgVector { table_name } => {
                let safe_table = Self::ensure_pgvector_table(pool, table_name).await?;
                let delete_sql = format!(
                    "DELETE FROM {safe_table} WHERE dataset_id = $1 AND document_id = $2"
                );
                let _ = sqlx::query(&delete_sql)
                    .bind(dataset_id)
                    .bind(document_id)
                    .execute(pool)
                    .await
                    .map_err(|error| format!("按文档删除 pgvector 向量失败：{error}"))?;
                Ok(())
            }
            Self::Qdrant {
                base_url,
                api_key,
                collection_prefix,
                timeout_seconds,
            } => {
                let collection = qdrant_collection_name(collection_prefix, dataset_id);
                let response = Self::apply_qdrant_headers(
                    http_client
                        .post(format!(
                            "{base_url}/collections/{collection}/points/delete?wait=true"
                        ))
                        .timeout(Duration::from_secs(*timeout_seconds))
                        .json(&build_qdrant_delete_document_payload(document_id)),
                    api_key,
                )
                .send()
                .await
                .map_err(|error| format!("按文档删除 Qdrant 向量失败：{error}"))?;
                if !response.status().is_success() && response.status() != reqwest::StatusCode::NOT_FOUND
                {
                    let status = response.status();
                    let text = response.text().await.unwrap_or_default();
                    return Err(format!(
                        "按文档删除 Qdrant 向量失败（HTTP {}）：{}",
                        status.as_u16(),
                        text.chars().take(200).collect::<String>()
                    ));
                }
                Ok(())
            }
        }
    }

    pub async fn delete_dataset(
        &self,
        pool: &PgPool,
        http_client: &reqwest::Client,
        dataset_id: Uuid,
    ) -> Result<(), String> {
        match self {
            Self::PgBuiltin => {
                let _ = sqlx::query(
                    "DELETE FROM public.knowledge_vector_entry WHERE dataset_id = $1",
                )
                .bind(dataset_id)
                .execute(pool)
                .await
                .map_err(|error| format!("删除知识库 PostgreSQL 向量失败：{error}"))?;
                Ok(())
            }
            Self::PgVector { table_name } => {
                let safe_table = Self::ensure_pgvector_table(pool, table_name).await?;
                let delete_sql = format!("DELETE FROM {safe_table} WHERE dataset_id = $1");
                let _ = sqlx::query(&delete_sql)
                    .bind(dataset_id)
                    .execute(pool)
                    .await
                    .map_err(|error| format!("删除知识库 pgvector 向量失败：{error}"))?;
                Ok(())
            }
            Self::Qdrant {
                base_url,
                api_key,
                collection_prefix,
                timeout_seconds,
            } => {
                let collection = qdrant_collection_name(collection_prefix, dataset_id);
                let response = Self::apply_qdrant_headers(
                    http_client
                        .delete(format!("{base_url}/collections/{collection}"))
                        .timeout(Duration::from_secs(*timeout_seconds)),
                    api_key,
                )
                .send()
                .await
                .map_err(|error| format!("删除 Qdrant 集合失败：{error}"))?;
                if !response.status().is_success() && response.status() != reqwest::StatusCode::NOT_FOUND
                {
                    let status = response.status();
                    let text = response.text().await.unwrap_or_default();
                    return Err(format!(
                        "删除 Qdrant 集合失败（HTTP {}）：{}",
                        status.as_u16(),
                        text.chars().take(200).collect::<String>()
                    ));
                }
                Ok(())
            }
        }
    }

    pub async fn search_by_vector(
        &self,
        pool: &PgPool,
        http_client: &reqwest::Client,
        dataset_id: Uuid,
        query_vector: &[f32],
        top_k: usize,
        score_threshold: Option<f64>,
        document_ids_filter: Option<&[Uuid]>,
    ) -> Result<Vec<VectorSearchHit>, String> {
        let normalized_query = normalize_vector(query_vector);
        if normalized_query.is_empty() || document_ids_filter.is_some_and(|ids| ids.is_empty()) {
            return Ok(Vec::new());
        }
        match self {
            Self::PgBuiltin => {
                let dimension = normalized_query.len() as i32;
                let rows = sqlx::query(
                    "SELECT v.index_node_id, v.document_id, v.segment_id, v.content, v.vector_bytes
                     FROM public.knowledge_vector_entry v
                     JOIN public.knowledge_document d ON d.id = v.document_id
                     WHERE v.dataset_id = $1 AND v.dimension = $2
                       AND d.enabled = true AND d.archived = false
                       AND ($3::uuid[] IS NULL OR v.document_id = ANY($3))",
                )
                .bind(dataset_id)
                .bind(dimension)
                .bind(document_ids_filter)
                .fetch_all(pool)
                .await
                .map_err(|error| format!("查询知识库向量记录失败：{error}"))?;

                let mut scored: Vec<(f64, VectorSearchHit)> = Vec::new();
                for row in rows {
                    let bytes: Vec<u8> = row.try_get("vector_bytes").unwrap_or_default();
                    let candidate_vector = bytes_to_vector(&bytes);
                    if candidate_vector.len() != normalized_query.len() {
                        continue;
                    }
                    let dot: f64 = candidate_vector
                        .iter()
                        .zip(normalized_query.iter())
                        .map(|(left, right)| f64::from(*left) * f64::from(*right))
                        .sum();
                    let score = dot.clamp(0.0, 1.0);
                    if score_threshold.is_some_and(|threshold| score < threshold) {
                        continue;
                    }
                    let rounded = (score * 1_000_000.0).round() / 1_000_000.0;
                    scored.push((
                        rounded,
                        VectorSearchHit {
                            index_node_id: row.try_get("index_node_id").unwrap_or_default(),
                            document_id: row
                                .try_get("document_id")
                                .map_err(|error| error.to_string())?,
                            segment_id: row
                                .try_get("segment_id")
                                .map_err(|error| error.to_string())?,
                            content: row.try_get("content").unwrap_or_default(),
                            score: rounded,
                        },
                    ));
                }
                scored.sort_by(|left, right| right.0.total_cmp(&left.0));
                Ok(scored
                    .into_iter()
                    .take(top_k.max(1))
                    .map(|(_, hit)| hit)
                    .collect())
            }
            Self::PgVector { table_name } => {
                let safe_table = Self::ensure_pgvector_table(pool, table_name).await?;
                let literal = format_pgvector_literal(&normalized_query);
                let dimension = normalized_query.len() as i32;
                let sql = build_pgvector_search_sql(&safe_table, document_ids_filter.is_some())?;
                let rows = if let Some(document_ids) = document_ids_filter {
                    sqlx::query(&sql)
                        .bind(&literal)
                        .bind(dataset_id)
                        .bind(dimension)
                        .bind(document_ids)
                        .bind(top_k.max(1) as i64)
                        .fetch_all(pool)
                        .await
                } else {
                    sqlx::query(&sql)
                        .bind(&literal)
                        .bind(dataset_id)
                        .bind(dimension)
                        .bind(top_k.max(1) as i64)
                        .fetch_all(pool)
                        .await
                }
                .map_err(|error| format!("pgvector 向量检索失败：{error}"))?;

                let mut hits = Vec::new();
                for row in rows {
                    let similarity: f64 = row.try_get("similarity").unwrap_or(0.0);
                    let score = similarity.clamp(0.0, 1.0);
                    if score_threshold.is_some_and(|threshold| score < threshold) {
                        continue;
                    }
                    let rounded = (score * 1_000_000.0).round() / 1_000_000.0;
                    hits.push(VectorSearchHit {
                        index_node_id: row.try_get("index_node_id").unwrap_or_default(),
                        document_id: row
                            .try_get("document_id")
                            .map_err(|error| error.to_string())?,
                        segment_id: row
                            .try_get("segment_id")
                            .map_err(|error| error.to_string())?,
                        content: row.try_get("content").unwrap_or_default(),
                        score: rounded,
                    });
                }
                Ok(hits)
            }
            Self::Qdrant {
                base_url,
                api_key,
                collection_prefix,
                timeout_seconds,
            } => {
                let collection = qdrant_collection_name(collection_prefix, dataset_id);
                let payload = build_qdrant_search_payload(
                    &normalized_query,
                    top_k,
                    score_threshold,
                    document_ids_filter,
                );
                let response = Self::apply_qdrant_headers(
                    http_client
                        .post(format!("{base_url}/collections/{collection}/points/search"))
                        .timeout(Duration::from_secs(*timeout_seconds))
                        .json(&payload),
                    api_key,
                )
                .send()
                .await
                .map_err(|error| format!("Qdrant 向量检索失败：{error}"))?;
                if response.status() == reqwest::StatusCode::NOT_FOUND {
                    return Ok(Vec::new());
                }
                if !response.status().is_success() {
                    let status = response.status();
                    let text = response.text().await.unwrap_or_default();
                    return Err(format!(
                        "Qdrant 向量检索失败（HTTP {}）：{}",
                        status.as_u16(),
                        text.chars().take(200).collect::<String>()
                    ));
                }
                let body: Value = response
                    .json()
                    .await
                    .map_err(|error| format!("解析 Qdrant 检索响应失败：{error}"))?;
                let mut hits = Vec::new();
                for item in body
                    .get("result")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let meta = item.get("payload").and_then(Value::as_object);
                    let index_node_id = meta
                        .and_then(|object| object.get("index_node_id"))
                        .and_then(Value::as_str)
                        .or_else(|| item.get("id").and_then(Value::as_str))
                        .unwrap_or("")
                        .to_string();
                    let Some(document_id) = meta
                        .and_then(|object| object.get("document_id"))
                        .and_then(Value::as_str)
                        .and_then(|text| Uuid::parse_str(text).ok())
                    else {
                        continue;
                    };
                    let Some(segment_id) = meta
                        .and_then(|object| object.get("segment_id"))
                        .and_then(Value::as_str)
                        .and_then(|text| Uuid::parse_str(text).ok())
                    else {
                        continue;
                    };
                    let score = item
                        .get("score")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0)
                        .clamp(0.0, 1.0);
                    if score_threshold.is_some_and(|threshold| score < threshold) {
                        continue;
                    }
                    hits.push(VectorSearchHit {
                        index_node_id,
                        document_id,
                        segment_id,
                        content: meta
                            .and_then(|object| object.get("content"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string(),
                        score: (score * 1_000_000.0).round() / 1_000_000.0,
                    });
                }
                Ok(hits)
            }
        }
    }

    pub async fn health_check(
        &self,
        pool: &PgPool,
        http_client: &reqwest::Client,
    ) -> Result<Value, String> {
        match self {
            Self::PgBuiltin => {
                let count: i64 =
                    sqlx::query_scalar("SELECT COUNT(*)::bigint FROM public.knowledge_vector_entry")
                        .fetch_one(pool)
                        .await
                        .map_err(|error| format!("检查 PostgreSQL 内置向量表失败：{error}"))?;
                Ok(json!({
                    "ok": true,
                    "backend": "pg_builtin",
                    "detail": format!("PostgreSQL 内置向量存储就绪，当前已索引 {count} 条向量记录。")
                }))
            }
            Self::PgVector { table_name } => {
                let safe_table = Self::ensure_pgvector_table(pool, table_name).await?;
                Ok(json!({
                    "ok": true,
                    "backend": "pgvector",
                    "detail": format!("pgvector 扩展可用，向量表 {safe_table} 已就绪。")
                }))
            }
            Self::Qdrant {
                base_url,
                api_key,
                timeout_seconds,
                ..
            } => {
                let response = Self::apply_qdrant_headers(
                    http_client
                        .get(format!("{base_url}/collections"))
                        .timeout(Duration::from_secs(*timeout_seconds)),
                    api_key,
                )
                .send()
                .await
                .map_err(|error| format!("连接 Qdrant 失败：{error}"))?;
                if !response.status().is_success() {
                    let status = response.status();
                    let text = response.text().await.unwrap_or_default();
                    return Err(format!(
                        "连接 Qdrant 失败（HTTP {}）：{}",
                        status.as_u16(),
                        text.chars().take(200).collect::<String>()
                    ));
                }
                let data: Value = response
                    .json()
                    .await
                    .map_err(|error| format!("解析 Qdrant 集合列表失败：{error}"))?;
                let count = data
                    .pointer("/result/collections")
                    .and_then(Value::as_array)
                    .map(Vec::len)
                    .unwrap_or(0);
                Ok(json!({
                    "ok": true,
                    "backend": "qdrant",
                    "detail": format!("Qdrant 连接正常，当前共有 {count} 个集合。")
                }))
            }
        }
    }
}

pub async fn embed_texts_remote(
    http_client: &reqwest::Client,
    base_url: &str,
    api_key: &str,
    model: &str,
    inputs: &[String],
    batch_size: usize,
    timeout_seconds: u64,
    dimensions: Option<i32>,
) -> Result<Vec<Vec<f32>>, String> {
    if inputs.is_empty() {
        return Ok(Vec::new());
    }
    let trimmed_base = base_url.trim().trim_end_matches('/');
    let endpoint = if trimmed_base.ends_with("/embeddings") {
        trimmed_base.to_string()
    } else {
        format!("{trimmed_base}/embeddings")
    };
    let step = batch_size.max(1);
    let mut vectors = Vec::with_capacity(inputs.len());

    for chunk in inputs.chunks(step) {
        let mut body_payload = json!({
            "model": model,
            "input": chunk
        });
        if let Some(target_dimensions) = dimensions
            && target_dimensions > 0
            && let Some(object) = body_payload.as_object_mut()
        {
            object.insert("dimensions".to_string(), json!(target_dimensions));
        }
        let mut request = http_client
            .post(&endpoint)
            .timeout(Duration::from_secs(timeout_seconds.max(5)))
            .json(&body_payload);
        if !api_key.trim().is_empty() {
            request = request.header("Authorization", format!("Bearer {}", api_key.trim()));
        }
        let response = request
            .send()
            .await
            .map_err(|error| format!("请求 Embedding 接口失败：{error}"))?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            return Err(format!(
                "Embedding 接口返回异常（HTTP {}）：{}",
                status.as_u16(),
                text.chars().take(300).collect::<String>()
            ));
        }
        let parsed: Value = response
            .json()
            .await
            .map_err(|error| format!("解析 Embedding 响应失败：{error}"))?;
        let mut data_items = parsed
            .get("data")
            .and_then(Value::as_array)
            .cloned()
            .ok_or_else(|| "Embedding 接口返回格式异常，缺少 data 数组。".to_string())?;
        if data_items.len() != chunk.len() {
            return Err("Embedding 接口返回格式异常，向量数量与请求不一致。".to_string());
        }
        data_items.sort_by_key(|item| item.get("index").and_then(Value::as_u64).unwrap_or(0));
        for item in data_items {
            let raw_embedding = item
                .get("embedding")
                .and_then(Value::as_array)
                .filter(|values| !values.is_empty())
                .ok_or_else(|| "Embedding 接口返回空向量。".to_string())?;
            let embedding: Vec<f32> = raw_embedding
                .iter()
                .map(|number| number.as_f64().unwrap_or(0.0) as f32)
                .collect();
            vectors.push(normalize_vector(&embedding));
        }
    }

    Ok(vectors)
}

pub async fn embed_texts_with_cache(
    pool: &PgPool,
    http_client: &reqwest::Client,
    provider: &EmbeddingProviderRuntimeConfig,
    model_name: &str,
    texts: &[String],
) -> Result<Vec<Vec<f32>>, String> {
    if texts.is_empty() {
        return Ok(Vec::new());
    }
    let hashes: Vec<String> = texts.iter().map(|text| compute_text_hash(text)).collect();
    let unique_hashes: Vec<String> = {
        let mut seen = HashSet::new();
        let mut ordered = Vec::new();
        for hash in &hashes {
            if seen.insert(hash.clone()) {
                ordered.push(hash.clone());
            }
        }
        ordered
    };

    let cached_rows = sqlx::query(
        "SELECT content_hash, vector_bytes
         FROM public.knowledge_embedding_cache
         WHERE provider = $1 AND model_name = $2 AND content_hash = ANY($3)",
    )
    .bind(&provider.id)
    .bind(model_name)
    .bind(&unique_hashes)
    .fetch_all(pool)
    .await
    .map_err(|error| format!("查询向量缓存失败：{error}"))?;

    let mut cached_map: HashMap<String, Vec<f32>> = HashMap::new();
    for row in cached_rows {
        let content_hash: String = row.try_get("content_hash").unwrap_or_default();
        let bytes: Vec<u8> = row.try_get("vector_bytes").unwrap_or_default();
        let vector = bytes_to_vector(&bytes);
        if !vector.is_empty() {
            cached_map.insert(content_hash, vector);
        }
    }

    let mut missing_hashes = Vec::new();
    let mut missing_texts = Vec::new();
    let mut seen_missing = HashSet::new();
    for (text, content_hash) in texts.iter().zip(hashes.iter()) {
        if !cached_map.contains_key(content_hash) && seen_missing.insert(content_hash.clone()) {
            missing_hashes.push(content_hash.clone());
            missing_texts.push(text.clone());
        }
    }

    if !missing_texts.is_empty() {
        let computed = embed_texts_remote(
            http_client,
            &provider.base_url,
            &provider.api_key,
            model_name,
            &missing_texts,
            provider.batch_size,
            provider.timeout_seconds,
            provider.dimensions,
        )
        .await?;
        for (content_hash, vector) in missing_hashes.into_iter().zip(computed.into_iter()) {
            let encoded = vector_to_bytes(&vector);
            let dimension = vector.len() as i32;
            let _ = sqlx::query(
                "INSERT INTO public.knowledge_embedding_cache
                 (id, provider, model_name, content_hash, dimension, vector_bytes, created_at)
                 VALUES ($1, $2, $3, $4, $5, $6, NOW())
                 ON CONFLICT (provider, model_name, content_hash) DO NOTHING",
            )
            .bind(Uuid::now_v7())
            .bind(&provider.id)
            .bind(model_name)
            .bind(&content_hash)
            .bind(dimension)
            .bind(&encoded)
            .execute(pool)
            .await
            .map_err(|error| format!("写入向量缓存失败：{error}"))?;
            cached_map.insert(content_hash, vector);
        }
    }

    let mut output = Vec::with_capacity(texts.len());
    for content_hash in &hashes {
        let vector = cached_map
            .get(content_hash)
            .cloned()
            .ok_or_else(|| "向量缓存计算结果缺失。".to_string())?;
        output.push(vector);
    }
    Ok(output)
}

pub async fn retrieve_external_dataset(
    pool: &PgPool,
    http_client: &reqwest::Client,
    host_url: &str,
    dataset_id: Uuid,
    dataset_name: &str,
    query: &str,
    top_k: usize,
    score_threshold: Option<f64>,
    metadata_conditions: Option<&Value>,
    allowed_hosts: &[String],
) -> Result<Vec<Value>, String> {
    let row = sqlx::query(
        "SELECT eb.external_knowledge_id, ea.endpoint, ea.api_key_encrypted
         FROM public.knowledge_external_binding eb
         JOIN public.knowledge_external_api ea ON ea.id = eb.external_api_id
         WHERE eb.dataset_id = $1
         LIMIT 1",
    )
    .bind(dataset_id)
    .fetch_optional(pool)
    .await
    .map_err(|error| format!("查询外部知识库绑定关系失败：{error}"))?
    .ok_or_else(|| "外部知识库尚未绑定外部 API 配置。".to_string())?;

    let external_knowledge_id: String = row.try_get("external_knowledge_id").unwrap_or_default();
    let endpoint: String = row.try_get("endpoint").unwrap_or_default();
    let api_key_encrypted: String = row.try_get("api_key_encrypted").unwrap_or_default();

    let (retrieval_url, payload) = build_external_kb_retrieval_request(
        &endpoint,
        &external_knowledge_id,
        query,
        top_k,
        score_threshold,
        metadata_conditions,
    );

    let mut headers = vec![("Content-Type".to_string(), "application/json".to_string())];
    if !api_key_encrypted.trim().is_empty() {
        let decrypted_key = decrypt_secret_text(http_client, host_url, &api_key_encrypted)
            .await
            .map_err(|error| error.message)?;
        if !decrypted_key.trim().is_empty() {
            headers.push((
                "Authorization".to_string(),
                format!("Bearer {}", decrypted_key.trim()),
            ));
        }
    }

    let (status, body_text) =
        post_json_with_ssrf_guard(&retrieval_url, &headers, &payload, true, allowed_hosts, 20)
            .await?;
    if !status.is_success() {
        return Err(format!(
            "外部知识库返回异常（HTTP {}）：{}",
            status.as_u16(),
            body_text.chars().take(300).collect::<String>()
        ));
    }
    let body: Value = serde_json::from_str(&body_text)
        .map_err(|error| format!("解析外部知识库检索响应失败：{error}"))?;
    let records = body
        .get("records")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut results = Vec::new();
    for (index, record) in records.into_iter().enumerate() {
        let score = record.get("score").and_then(Value::as_f64).unwrap_or(0.0);
        if score_threshold.is_some_and(|threshold| score < threshold) {
            continue;
        }
        let rounded_score = (score * 1_000_000.0).round() / 1_000_000.0;
        let title = record
            .get("title")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("外部文档 #{}", index + 1));
        results.push(json!({
            "dataset_id": dataset_id.to_string(),
            "dataset_name": dataset_name,
            "document_id": "",
            "document_name": title,
            "segment_id": "",
            "position": (index + 1) as i32,
            "content": record.get("content").and_then(Value::as_str).unwrap_or(""),
            "answer": "",
            "score": rounded_score,
            "keywords": [],
            "child_chunks": [],
            "metadata": record.get("metadata").filter(|value| value.is_object()).cloned().unwrap_or_else(|| json!({}))
        }));
        if results.len() >= top_k.max(1) {
            break;
        }
    }
    Ok(results)
}
