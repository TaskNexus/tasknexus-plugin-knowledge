use std::sync::Arc;

use serde_json::Value;
use sqlx::Row;
use tracing::error;
use uuid::Uuid;

use crate::KnowledgePluginState;
use crate::auth::PluginError;
use crate::config::load_runtime_global_config;
use crate::indexing::index_single_segment;
use crate::vector_store::VectorStore;

pub async fn remove_segment_from_index(
    state: &KnowledgePluginState,
    dataset_id: Uuid,
    segment_id: Uuid,
) -> Result<(), PluginError> {
    let segment_node_id: Option<String> = sqlx::query_scalar(
        "SELECT index_node_id FROM public.knowledge_segment WHERE id = $1 AND dataset_id = $2 LIMIT 1",
    )
    .bind(segment_id)
    .bind(dataset_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询分段节点失败：{error}")))?;

    let child_node_ids: Vec<String> = sqlx::query_scalar(
        "SELECT index_node_id FROM public.knowledge_child_chunk WHERE segment_id = $1",
    )
    .bind(segment_id)
    .fetch_all(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询子分段节点失败：{error}")))?;

    let mut node_ids = Vec::new();
    if let Some(node_id) = segment_node_id
        && !node_id.is_empty()
    {
        node_ids.push(node_id);
    }
    for node_id in child_node_ids {
        if !node_id.is_empty() {
            node_ids.push(node_id);
        }
    }

    if !node_ids.is_empty() {
        let runtime_config = load_runtime_global_config(state).await?;
        let vector_store = VectorStore::from_config(&runtime_config.vector_store)
            .map_err(PluginError::bad_request)?;
        vector_store
            .delete_by_node_ids(&state.pool, &state.http_client, dataset_id, &node_ids)
            .await
            .map_err(PluginError::bad_gateway)?;
    }

    let _ = sqlx::query("DELETE FROM public.knowledge_keyword_index WHERE segment_id = $1")
        .bind(segment_id)
        .execute(&state.pool)
        .await
        .map_err(|error| PluginError::internal(format!("清理分段关键词索引失败：{error}")))?;
    Ok(())
}

pub async fn remove_document_from_index(
    state: &KnowledgePluginState,
    dataset_id: Uuid,
    document_id: Uuid,
) -> Result<(), PluginError> {
    let runtime_config = load_runtime_global_config(state).await?;
    let vector_store =
        VectorStore::from_config(&runtime_config.vector_store).map_err(PluginError::bad_request)?;
    vector_store
        .delete_by_document_id(&state.pool, &state.http_client, dataset_id, document_id)
        .await
        .map_err(PluginError::bad_gateway)?;
    let _ = sqlx::query(
        "DELETE FROM public.knowledge_keyword_index WHERE dataset_id = $1 AND document_id = $2",
    )
    .bind(dataset_id)
    .bind(document_id)
    .execute(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("删除文档关键词索引失败：{error}")))?;
    Ok(())
}

pub async fn remove_dataset_from_index(
    state: &KnowledgePluginState,
    dataset_id: Uuid,
) -> Result<(), PluginError> {
    let runtime_config = load_runtime_global_config(state).await?;
    let vector_store =
        VectorStore::from_config(&runtime_config.vector_store).map_err(PluginError::bad_request)?;
    vector_store
        .delete_dataset(&state.pool, &state.http_client, dataset_id)
        .await
        .map_err(PluginError::bad_gateway)?;
    Ok(())
}

pub async fn reindex_dataset(
    state: Arc<KnowledgePluginState>,
    dataset_id: Uuid,
) -> Result<usize, String> {
    let runtime_config = load_runtime_global_config(&state)
        .await
        .map_err(|error| error.message)?;
    let vector_store = VectorStore::from_config(&runtime_config.vector_store)?;
    vector_store
        .delete_dataset(&state.pool, &state.http_client, dataset_id)
        .await?;

    let document_ids: Vec<Uuid> = sqlx::query_scalar(
        "SELECT id FROM public.knowledge_document
         WHERE dataset_id = $1 AND enabled = true AND archived = false AND indexing_status = 'completed'
         ORDER BY position ASC",
    )
    .bind(dataset_id)
    .fetch_all(&state.pool)
    .await
    .map_err(|error| format!("查询待重建索引文档失败：{error}"))?;

    let mut reindexed_count = 0usize;
    for document_id in document_ids {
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
        .map_err(|error| format!("查询待重建索引分段失败：{error}"))?;
        for row in rows {
            let segment_id: Uuid = row.try_get("id").map_err(|error| error.to_string())?;
            let stored_keywords: Vec<String> = row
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
            let explicit = if stored_keywords.is_empty() {
                None
            } else {
                Some(stored_keywords.as_slice())
            };
            index_single_segment(&state, dataset_id, document_id, segment_id, explicit)
                .await
                .map_err(|error| error.message)?;
        }
        reindexed_count += 1;
    }
    Ok(reindexed_count)
}

pub fn spawn_reindex_dataset(state: Arc<KnowledgePluginState>, dataset_id: Uuid) {
    tokio::spawn(async move {
        if let Err(error_message) = reindex_dataset(state, dataset_id).await {
            error!("后台重建知识库 {dataset_id} 索引失败：{error_message}");
        }
    });
}
