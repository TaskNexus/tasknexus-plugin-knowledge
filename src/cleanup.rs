use std::sync::Arc;

use axum::{
    Json,
    extract::State,
    http::HeaderMap,
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};
use sqlx::PgPool;
use uuid::Uuid;

use crate::KnowledgePluginState;
use crate::auth::{PLUGIN_ID, PluginError, verify_internal_token};

pub const QUERY_LOGS_PROVIDER_KEY: &str = "query_logs";
pub const EXPIRED_MCP_LEASES_PROVIDER_KEY: &str = "expired_mcp_leases";
pub const DEFAULT_BATCH_SIZE: usize = 200;
pub const DEFAULT_MAX_ITEMS: i64 = 5000;

const FK_POLICY_SQL: &str = r#"
DO $$
DECLARE
    fk_record RECORD;
    nullable_col RECORD;
BEGIN
    FOR nullable_col IN
        SELECT cls.relname AS table_name
        FROM pg_attribute a
        JOIN pg_class cls ON cls.oid = a.attrelid
        JOIN pg_namespace ns ON ns.oid = cls.relnamespace
        WHERE ns.nspname = 'public'
          AND a.attname = 'created_by_id'
          AND a.attnotnull
          AND NOT a.attisdropped
          AND cls.relname IN (
              'knowledge_dataset',
              'knowledge_process_rule',
              'knowledge_document',
              'knowledge_segment',
              'knowledge_child_chunk',
              'knowledge_metadata_field',
              'knowledge_external_api',
              'knowledge_external_binding'
          )
    LOOP
        EXECUTE format(
            'ALTER TABLE public.%I ALTER COLUMN created_by_id DROP NOT NULL',
            nullable_col.table_name
        );
    END LOOP;

    FOR fk_record IN
        SELECT
            ns.nspname AS schema_name,
            cls.relname AS table_name,
            c.conname AS constraint_name,
            att.attname AS column_name,
            ref_cls.relname AS referenced_table_name,
            ref_att.attname AS referenced_column_name,
            c.condeferrable,
            c.condeferred
        FROM pg_constraint c
        JOIN pg_class cls ON cls.oid = c.conrelid
        JOIN pg_namespace ns ON ns.oid = cls.relnamespace
        JOIN pg_class ref_cls ON ref_cls.oid = c.confrelid
        JOIN pg_namespace ref_ns ON ref_ns.oid = ref_cls.relnamespace
        JOIN pg_attribute att ON att.attrelid = c.conrelid AND att.attnum = c.conkey[1]
        JOIN pg_attribute ref_att ON ref_att.attrelid = c.confrelid AND ref_att.attnum = c.confkey[1]
        WHERE c.contype = 'f'
          AND ns.nspname = 'public'
          AND ref_ns.nspname = 'public'
          AND c.confdeltype <> 'c'
          AND array_length(c.conkey, 1) = 1
          AND array_length(c.confkey, 1) = 1
          AND (cls.relname, att.attname, ref_cls.relname) IN (
              ('knowledge_dataset_permission', 'dataset_id', 'knowledge_dataset'),
              ('knowledge_dataset_permission', 'user_id', 'users_user'),
              ('knowledge_process_rule', 'dataset_id', 'knowledge_dataset'),
              ('knowledge_document', 'dataset_id', 'knowledge_dataset'),
              ('knowledge_segment', 'dataset_id', 'knowledge_dataset'),
              ('knowledge_segment', 'document_id', 'knowledge_document'),
              ('knowledge_child_chunk', 'dataset_id', 'knowledge_dataset'),
              ('knowledge_child_chunk', 'document_id', 'knowledge_document'),
              ('knowledge_child_chunk', 'segment_id', 'knowledge_segment'),
              ('knowledge_vector_entry', 'dataset_id', 'knowledge_dataset'),
              ('knowledge_vector_entry', 'document_id', 'knowledge_document'),
              ('knowledge_keyword_index', 'dataset_id', 'knowledge_dataset'),
              ('knowledge_keyword_index', 'document_id', 'knowledge_document'),
              ('knowledge_keyword_index', 'segment_id', 'knowledge_segment'),
              ('knowledge_metadata_field', 'dataset_id', 'knowledge_dataset'),
              ('knowledge_query_log', 'dataset_id', 'knowledge_dataset'),
              ('knowledge_external_binding', 'dataset_id', 'knowledge_dataset'),
              ('knowledge_external_binding', 'external_api_id', 'knowledge_external_api'),
              ('knowledge_mcp_lease', 'user_id', 'users_user')
          )
    LOOP
        EXECUTE format(
            'ALTER TABLE %I.%I DROP CONSTRAINT %I, ADD CONSTRAINT %I FOREIGN KEY (%I) REFERENCES public.%I(%I) ON DELETE CASCADE%s',
            fk_record.schema_name,
            fk_record.table_name,
            fk_record.constraint_name,
            fk_record.constraint_name,
            fk_record.column_name,
            fk_record.referenced_table_name,
            fk_record.referenced_column_name,
            CASE
                WHEN fk_record.condeferrable AND fk_record.condeferred THEN ' DEFERRABLE INITIALLY DEFERRED'
                WHEN fk_record.condeferrable THEN ' DEFERRABLE INITIALLY IMMEDIATE'
                ELSE ''
            END
        );
    END LOOP;

    FOR fk_record IN
        SELECT
            ns.nspname AS schema_name,
            cls.relname AS table_name,
            c.conname AS constraint_name,
            att.attname AS column_name,
            ref_cls.relname AS referenced_table_name,
            ref_att.attname AS referenced_column_name,
            c.condeferrable,
            c.condeferred
        FROM pg_constraint c
        JOIN pg_class cls ON cls.oid = c.conrelid
        JOIN pg_namespace ns ON ns.oid = cls.relnamespace
        JOIN pg_class ref_cls ON ref_cls.oid = c.confrelid
        JOIN pg_namespace ref_ns ON ref_ns.oid = ref_cls.relnamespace
        JOIN pg_attribute att ON att.attrelid = c.conrelid AND att.attnum = c.conkey[1]
        JOIN pg_attribute ref_att ON ref_att.attrelid = c.confrelid AND ref_att.attnum = c.confkey[1]
        WHERE c.contype = 'f'
          AND ns.nspname = 'public'
          AND ref_ns.nspname = 'public'
          AND c.confdeltype = 'a'
          AND array_length(c.conkey, 1) = 1
          AND array_length(c.confkey, 1) = 1
          AND NOT att.attnotnull
          AND cls.relname LIKE 'knowledge_%'
    LOOP
        EXECUTE format(
            'ALTER TABLE %I.%I DROP CONSTRAINT %I, ADD CONSTRAINT %I FOREIGN KEY (%I) REFERENCES public.%I(%I) ON DELETE SET NULL%s',
            fk_record.schema_name,
            fk_record.table_name,
            fk_record.constraint_name,
            fk_record.constraint_name,
            fk_record.column_name,
            fk_record.referenced_table_name,
            fk_record.referenced_column_name,
            CASE
                WHEN fk_record.condeferrable AND fk_record.condeferred THEN ' DEFERRABLE INITIALLY DEFERRED'
                WHEN fk_record.condeferrable THEN ' DEFERRABLE INITIALLY IMMEDIATE'
                ELSE ''
            END
        );
    END LOOP;
END $$;
"#;

pub async fn ensure_fk_on_delete_policies(pool: &PgPool) -> Result<(), sqlx::Error> {
    sqlx::raw_sql(FK_POLICY_SQL).execute(pool).await?;
    Ok(())
}

pub fn cleanup_provider_descriptors() -> Value {
    json!([
        {
            "key": QUERY_LOGS_PROVIDER_KEY,
            "name_zh": "知识库检索与召回日志",
            "name_en": "Knowledge Retrieval Query Logs",
            "description_zh": "清理超过保留天数的召回测试、AI 对话与 MCP 检索日志记录。",
            "description_en": "Delete historical hit-testing, AI chat, and MCP retrieval query logs past retention.",
            "default_enabled": true,
            "default_retention_days": 90,
            "min_retention_days": 7,
            "max_retention_days": 3650,
            "supports_keep_min": false,
            "default_keep_min": 0,
            "min_keep_min": 0,
            "max_keep_min": 10000,
            "keep_min_label_zh": "",
            "keep_min_label_en": "",
            "guard_note_zh": "仅清理历史查询日志，不影响知识库文档、分段与向量索引。",
            "guard_note_en": "Only deletes historical query logs; documents, segments, and vectors remain untouched."
        },
        {
            "key": EXPIRED_MCP_LEASES_PROVIDER_KEY,
            "name_zh": "过期知识库 MCP 临时租约",
            "name_en": "Expired Knowledge MCP Leases",
            "description_zh": "清理已过期或已吊销且超过宽限天数的知识库 MCP 临时访问令牌记录。",
            "description_en": "Delete expired or revoked temporary Knowledge MCP lease records past grace period.",
            "default_enabled": true,
            "default_retention_days": 7,
            "min_retention_days": 1,
            "max_retention_days": 365,
            "supports_keep_min": false,
            "default_keep_min": 0,
            "min_keep_min": 0,
            "max_keep_min": 10000,
            "keep_min_label_zh": "",
            "keep_min_label_en": "",
            "guard_note_zh": "仍在有效期内的未吊销租约绝不会被清理。",
            "guard_note_en": "Active unexpired MCP leases are never deleted."
        }
    ])
}

pub fn resolve_cleanup_provider_key(payload: &Value) -> Result<&'static str, PluginError> {
    let selected = payload
        .get("provider_key")
        .or_else(|| payload.get("provider"))
        .or_else(|| payload.get("key"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(QUERY_LOGS_PROVIDER_KEY);
    match selected {
        QUERY_LOGS_PROVIDER_KEY => Ok(QUERY_LOGS_PROVIDER_KEY),
        EXPIRED_MCP_LEASES_PROVIDER_KEY => Ok(EXPIRED_MCP_LEASES_PROVIDER_KEY),
        other => Err(PluginError::not_found(format!(
            "未知的知识库数据清理提供器：{other}"
        ))),
    }
}

fn provider_retention_bounds(provider_key: &str) -> (i64, i64, i64) {
    match provider_key {
        EXPIRED_MCP_LEASES_PROVIDER_KEY => (7, 1, 365),
        _ => (90, 7, 3650),
    }
}

fn extract_retention_days(payload: &Value, provider_key: &str) -> i64 {
    let (default_days, minimum_days, maximum_days) = provider_retention_bounds(provider_key);
    payload
        .get("retention_days")
        .and_then(Value::as_i64)
        .or_else(|| {
            payload
                .get("rules")
                .and_then(|rules| rules.get(provider_key))
                .and_then(|entry| entry.get("retention_days"))
                .and_then(Value::as_i64)
        })
        .unwrap_or(default_days)
        .clamp(minimum_days, maximum_days)
}

fn is_provider_enabled(payload: &Value, provider_key: &str) -> bool {
    payload
        .get("rules")
        .and_then(|rules| rules.get(provider_key))
        .and_then(|entry| entry.get("enabled"))
        .and_then(Value::as_bool)
        .unwrap_or(true)
}

async fn select_query_log_candidates(
    pool: &PgPool,
    retention_days: i64,
    max_items: i64,
) -> Result<Vec<Uuid>, PluginError> {
    sqlx::query_scalar(
        "SELECT id
         FROM public.knowledge_query_log
         WHERE created_at < NOW() - make_interval(days => $1)
         ORDER BY created_at ASC, id ASC
         LIMIT $2",
    )
    .bind(retention_days as i32)
    .bind(max_items.clamp(1, 100_000))
    .fetch_all(pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询待清理检索日志失败：{error}")))
}

async fn select_expired_lease_candidates(
    pool: &PgPool,
    retention_days: i64,
    max_items: i64,
) -> Result<Vec<Uuid>, PluginError> {
    sqlx::query_scalar(
        "SELECT id
         FROM public.knowledge_mcp_lease
         WHERE expires_at < NOW() - make_interval(days => $1)
            OR (revoked = true AND created_at < NOW() - make_interval(days => $1))
         ORDER BY created_at ASC, id ASC
         LIMIT $2",
    )
    .bind(retention_days as i32)
    .bind(max_items.clamp(1, 100_000))
    .fetch_all(pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询待清理过期租约失败：{error}")))
}

pub async fn internal_cleanup_providers(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
) -> Response {
    if let Err(error) = verify_internal_token(&headers, &state.internal_token) {
        return error.into_response();
    }
    Json(json!({
        "plugin_id": PLUGIN_ID,
        "providers": cleanup_provider_descriptors()
    }))
    .into_response()
}

pub async fn internal_cleanup_preview(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(error) = verify_internal_token(&headers, &state.internal_token) {
        return error.into_response();
    }
    let provider_key = match resolve_cleanup_provider_key(&payload) {
        Ok(key) => key,
        Err(error) => return error.into_response(),
    };
    let retention_days = extract_retention_days(&payload, provider_key);
    let max_items = payload
        .get("max_items")
        .and_then(Value::as_i64)
        .unwrap_or(DEFAULT_MAX_ITEMS)
        .clamp(1, 100_000);

    if !is_provider_enabled(&payload, provider_key) {
        return Json(json!({
            "plugin_id": PLUGIN_ID,
            "provider_key": provider_key,
            "deleted_count": 0,
            "estimated_count": 0,
            "freed_bytes": 0,
            "skipped_count": 0,
            "detail": {
                "enabled": false,
                "retention_days": retention_days,
                "max_items": max_items
            }
        }))
        .into_response();
    }

    let candidates = match provider_key {
        EXPIRED_MCP_LEASES_PROVIDER_KEY => {
            select_expired_lease_candidates(&state.pool, retention_days, max_items).await
        }
        _ => select_query_log_candidates(&state.pool, retention_days, max_items).await,
    };
    match candidates {
        Ok(ids) => Json(json!({
            "plugin_id": PLUGIN_ID,
            "provider_key": provider_key,
            "deleted_count": ids.len(),
            "estimated_count": ids.len(),
            "freed_bytes": 0,
            "skipped_count": 0,
            "detail": {
                "retention_days": retention_days,
                "max_items": max_items
            }
        }))
        .into_response(),
        Err(error) => error.into_response(),
    }
}

pub async fn internal_cleanup_run(
    State(state): State<Arc<KnowledgePluginState>>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> Response {
    if let Err(error) = verify_internal_token(&headers, &state.internal_token) {
        return error.into_response();
    }
    let provider_key = match resolve_cleanup_provider_key(&payload) {
        Ok(key) => key,
        Err(error) => return error.into_response(),
    };
    let retention_days = extract_retention_days(&payload, provider_key);
    let batch_size = payload
        .get("batch_size")
        .and_then(Value::as_i64)
        .unwrap_or(DEFAULT_BATCH_SIZE as i64)
        .clamp(1, 5000) as usize;
    let max_items = payload
        .get("max_items")
        .and_then(Value::as_i64)
        .unwrap_or(DEFAULT_MAX_ITEMS)
        .clamp(1, 100_000);

    if !is_provider_enabled(&payload, provider_key) {
        return Json(json!({
            "plugin_id": PLUGIN_ID,
            "provider_key": provider_key,
            "status": "SUCCEEDED",
            "deleted_count": 0,
            "freed_bytes": 0,
            "skipped_count": 0,
            "detail": {
                "enabled": false,
                "retention_days": retention_days,
                "batch_size": batch_size,
                "max_items": max_items
            }
        }))
        .into_response();
    }

    let candidates = match provider_key {
        EXPIRED_MCP_LEASES_PROVIDER_KEY => {
            select_expired_lease_candidates(&state.pool, retention_days, max_items).await
        }
        _ => select_query_log_candidates(&state.pool, retention_days, max_items).await,
    };
    let candidate_ids = match candidates {
        Ok(ids) => ids,
        Err(error) => return error.into_response(),
    };

    let delete_sql = match provider_key {
        EXPIRED_MCP_LEASES_PROVIDER_KEY => {
            "DELETE FROM public.knowledge_mcp_lease WHERE id = ANY($1)"
        }
        _ => "DELETE FROM public.knowledge_query_log WHERE id = ANY($1)",
    };

    let mut deleted_count = 0usize;
    for chunk in candidate_ids.chunks(batch_size) {
        let mut transaction = match state.pool.begin().await {
            Ok(active_transaction) => active_transaction,
            Err(error) => {
                return PluginError::internal(format!("开启数据清理事务失败：{error}"))
                    .into_response();
            }
        };
        let execution = match sqlx::query(delete_sql)
            .bind(chunk)
            .execute(&mut *transaction)
            .await
        {
            Ok(done) => done,
            Err(error) => {
                return PluginError::internal(format!("批量清理历史数据失败：{error}"))
                    .into_response();
            }
        };
        if let Err(error) = transaction.commit().await {
            return PluginError::internal(format!("提交数据清理事务失败：{error}"))
                .into_response();
        }
        deleted_count += execution.rows_affected() as usize;
    }

    Json(json!({
        "plugin_id": PLUGIN_ID,
        "provider_key": provider_key,
        "status": "SUCCEEDED",
        "deleted_count": deleted_count,
        "freed_bytes": 0,
        "skipped_count": 0,
        "detail": {
            "retention_days": retention_days,
            "batch_size": batch_size,
            "max_items": max_items
        }
    }))
    .into_response()
}
