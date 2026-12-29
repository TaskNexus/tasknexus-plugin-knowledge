use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use axum::http::HeaderMap;
use serde_json::{Value, json};
use sqlx::{PgPool, Row};
use tracing::error;
use uuid::Uuid;

use crate::KnowledgePluginState;
use crate::auth::PluginError;
use crate::config::load_runtime_global_config;
use crate::extractors::{
    ExtractedContent, clean_text, extract_from_feishu, extract_from_file, extract_from_gitlab,
    extract_from_web_url,
};
use crate::rag::{
    compute_text_hash, extract_keywords, normalize_process_rule,
    split_texts_into_prepared_segments, tokenize_text,
};
use crate::security::{resolve_stored_file, resolve_uploads_root};
use crate::vector_store::{VectorRecord, VectorStore, embed_texts_with_cache};

#[derive(Debug, Clone, Default)]
pub struct CallerForwardHeaders {
    pub user_id: Option<String>,
    pub username: Option<String>,
    pub role: Option<String>,
}

impl CallerForwardHeaders {
    pub fn from_headers(headers: &HeaderMap) -> Self {
        let extract = |header_name: &str| {
            headers
                .get(header_name)
                .and_then(|value| value.to_str().ok())
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_string)
        };
        Self {
            user_id: extract("x-tasknexus-user-id"),
            username: extract("x-tasknexus-username"),
            role: extract("x-tasknexus-role"),
        }
    }
}

pub async fn index_segment_keywords_in_transaction(
    transaction: &mut sqlx::Transaction<'_, sqlx::Postgres>,
    dataset_id: Uuid,
    document_id: Uuid,
    segment_id: Uuid,
    content: &str,
    answer: &str,
    explicit_keywords: Option<&[String]>,
) -> Result<Vec<String>, PluginError> {
    let _ = sqlx::query("DELETE FROM public.knowledge_keyword_index WHERE segment_id = $1")
        .bind(segment_id)
        .execute(&mut **transaction)
        .await
        .map_err(|error| PluginError::internal(format!("清理旧关键词索引失败：{error}")))?;

    let combined = format!("{content}\n{answer}");
    let mut frequencies: HashMap<String, i32> = HashMap::new();
    for token in tokenize_text(&combined) {
        *frequencies.entry(token).or_insert(0) += 1;
    }

    let chosen_keywords: Vec<String> = match explicit_keywords {
        Some(list) => list
            .iter()
            .map(|item| {
                item.trim()
                    .to_lowercase()
                    .chars()
                    .take(128)
                    .collect::<String>()
            })
            .filter(|item| !item.is_empty())
            .collect(),
        None => extract_keywords(&combined, 12),
    };
    for keyword in &chosen_keywords {
        let entry = frequencies.entry(keyword.clone()).or_insert(0);
        if *entry < 2 {
            *entry = 2;
        }
    }

    let mut ranked: Vec<(String, i32)> = frequencies.into_iter().collect();
    ranked.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    ranked.truncate(80);

    for (keyword, term_frequency) in ranked {
        let _ = sqlx::query(
            "INSERT INTO public.knowledge_keyword_index
             (dataset_id, document_id, segment_id, keyword, term_frequency)
             VALUES ($1, $2, $3, $4, $5)",
        )
        .bind(dataset_id)
        .bind(document_id)
        .bind(segment_id)
        .bind(&keyword)
        .bind(term_frequency)
        .execute(&mut **transaction)
        .await
        .map_err(|error| PluginError::internal(format!("写入关键词索引失败：{error}")))?;
    }
    Ok(chosen_keywords)
}

async fn check_document_paused(pool: &PgPool, document_id: Uuid) -> Result<bool, String> {
    let is_paused: Option<bool> = sqlx::query_scalar(
        "SELECT is_paused FROM public.knowledge_document WHERE id = $1 LIMIT 1",
    )
    .bind(document_id)
    .fetch_optional(pool)
    .await
    .map_err(|error| format!("检查文档暂停状态失败：{error}"))?;
    if is_paused == Some(true) {
        let _ = sqlx::query(
            "UPDATE public.knowledge_document SET indexing_status = 'paused', updated_at = NOW() WHERE id = $1",
        )
        .bind(document_id)
        .execute(pool)
        .await;
        return Ok(true);
    }
    Ok(false)
}

async fn mark_document_error(pool: &PgPool, document_id: Uuid, message: &str) {
    let truncated_document_error: String = message.chars().take(2000).collect();
    let truncated_segment_error: String = message.chars().take(1000).collect();
    let _ = sqlx::query(
        "UPDATE public.knowledge_document
         SET indexing_status = 'error', error = $2, updated_at = NOW()
         WHERE id = $1",
    )
    .bind(document_id)
    .bind(&truncated_document_error)
    .execute(pool)
    .await;
    let _ = sqlx::query(
        "UPDATE public.knowledge_segment
         SET status = 'error', error = $2, updated_at = NOW()
         WHERE document_id = $1 AND status = 'indexing'",
    )
    .bind(document_id)
    .bind(&truncated_segment_error)
    .execute(pool)
    .await;
}

async fn extract_document_raw(
    state: &KnowledgePluginState,
    project_id: i32,
    doc_form: &str,
    data_source_type: &str,
    data_source_info: &Value,
    caller_headers: &CallerForwardHeaders,
) -> Result<(ExtractedContent, Value), String> {
    let mut updated_info = data_source_info.as_object().cloned().unwrap_or_default();

    let extracted = match data_source_type {
        "upload_file" => {
            let relative_path = data_source_info
                .get("relative_path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let root = resolve_uploads_root(state.data_directory.as_deref())?;
            let resolved_path = resolve_stored_file(&root, relative_path)?;
            extract_from_file(&resolved_path, doc_form)?
        }
        "manual_text" => {
            let raw_text = data_source_info
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("");
            let qa_pairs: Vec<(String, String)> = data_source_info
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
            let texts = if raw_text.trim().is_empty() {
                Vec::new()
            } else {
                vec![raw_text.to_string()]
            };
            ExtractedContent {
                title: None,
                texts,
                qa_pairs,
                source_meta: json!({}),
            }
        }
        "feishu_doc" => {
            let url_or_token = data_source_info
                .get("url_or_token")
                .or_else(|| data_source_info.get("url"))
                .and_then(Value::as_str)
                .unwrap_or("");
            extract_from_feishu(
                &state.http_client,
                &state.host_url,
                caller_headers,
                project_id,
                url_or_token,
            )
            .await?
        }
        "gitlab_repo" => {
            let repository_id = data_source_info
                .get("repository_id")
                .cloned()
                .unwrap_or(Value::Null);
            let file_path = data_source_info
                .get("file_path")
                .and_then(Value::as_str)
                .unwrap_or("");
            let reference_name = data_source_info
                .get("ref")
                .and_then(Value::as_str)
                .unwrap_or("");
            extract_from_gitlab(
                &state.http_client,
                &state.host_url,
                caller_headers,
                project_id,
                &repository_id,
                file_path,
                reference_name,
            )
            .await?
        }
        "web_crawl" => {
            let target_url = data_source_info
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or("");
            let runtime_config = load_runtime_global_config(state)
                .await
                .map_err(|error| error.message)?;
            extract_from_web_url(target_url, &runtime_config.web_crawler).await?
        }
        other => return Err(format!("不支持的数据源类型：{other}。")),
    };

    if let Some(meta_object) = extracted.source_meta.as_object() {
        for (key, value) in meta_object {
            updated_info.insert(key.clone(), value.clone());
        }
    }
    Ok((extracted, Value::Object(updated_info)))
}

pub async fn index_document(
    state: Arc<KnowledgePluginState>,
    document_id: Uuid,
    caller_headers: CallerForwardHeaders,
    skip_if_unchanged: bool,
) -> Result<(), String> {
    let started = Instant::now();
    let row = sqlx::query(
        "SELECT d.id, d.dataset_id, d.name, d.data_source_type, d.data_source_info,
                d.doc_form, d.indexing_status, d.is_paused, d.content_hash,
                d.created_by_id::bigint AS created_by_id,
                ds.project_id, ds.indexing_technique, ds.embedding_provider,
                ds.embedding_model, ds.vector_dimension,
                pr.mode AS process_rule_mode, pr.rules AS process_rule_rules
         FROM public.knowledge_document d
         JOIN public.knowledge_dataset ds ON ds.id = d.dataset_id
         LEFT JOIN public.knowledge_process_rule pr ON pr.id = d.process_rule_id
         WHERE d.id = $1
         LIMIT 1",
    )
    .bind(document_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| format!("查询待索引文档失败：{error}"))?
    .ok_or_else(|| "文档不存在。".to_string())?;

    let is_paused: bool = row.try_get("is_paused").unwrap_or(false);
    if is_paused {
        let _ = sqlx::query(
            "UPDATE public.knowledge_document SET indexing_status = 'paused', updated_at = NOW() WHERE id = $1",
        )
        .bind(document_id)
        .execute(&state.pool)
        .await;
        return Ok(());
    }

    let dataset_id: Uuid = row.try_get("dataset_id").map_err(|error| error.to_string())?;
    let project_id: i32 = row.try_get("project_id").unwrap_or_default();
    let data_source_type: String = row.try_get("data_source_type").unwrap_or_default();
    let data_source_info: Value = row
        .try_get("data_source_info")
        .unwrap_or_else(|_| json!({}));
    let doc_form: String = row
        .try_get("doc_form")
        .unwrap_or_else(|_| "text_model".to_string());
    let previous_status: String = row.try_get("indexing_status").unwrap_or_default();
    let previous_hash: String = row.try_get("content_hash").unwrap_or_default();
    let created_by_id: i64 = row.try_get("created_by_id").unwrap_or_default();
    let indexing_technique: String = row
        .try_get("indexing_technique")
        .unwrap_or_else(|_| "economy".to_string());
    let embedding_provider: String = row.try_get("embedding_provider").unwrap_or_default();
    let embedding_model: String = row.try_get("embedding_model").unwrap_or_default();
    let existing_dimension: Option<i32> = row.try_get("vector_dimension").ok().flatten();
    let process_rule_mode: Option<String> = row.try_get("process_rule_mode").ok().flatten();
    let process_rule_rules: Option<Value> = row.try_get("process_rule_rules").ok().flatten();

    let raw_rule = process_rule_mode.map(|mode| {
        json!({
            "mode": mode,
            "rules": process_rule_rules.unwrap_or_else(|| json!({}))
        })
    });

    let effective_headers = if caller_headers.user_id.is_some() {
        caller_headers
    } else {
        CallerForwardHeaders {
            user_id: Some(created_by_id.to_string()),
            username: None,
            role: None,
        }
    };

    let execution: Result<(), String> = async {
        let _ = sqlx::query(
            "UPDATE public.knowledge_document
             SET indexing_status = 'parsing', processing_started_at = NOW(), error = '', updated_at = NOW()
             WHERE id = $1",
        )
        .bind(document_id)
        .execute(&state.pool)
        .await
        .map_err(|error| format!("更新文档解析状态失败：{error}"))?;

        let (extracted, updated_source_info) = extract_document_raw(
            &state,
            project_id,
            &doc_form,
            &data_source_type,
            &data_source_info,
            &effective_headers,
        )
        .await?;

        let mut joined_raw = extracted.texts.join("\n");
        for (question, answer) in &extracted.qa_pairs {
            joined_raw.push_str(question);
            joined_raw.push('\n');
            joined_raw.push_str(answer);
            joined_raw.push('\n');
        }
        let new_hash = compute_text_hash(&joined_raw);
        if skip_if_unchanged
            && !previous_hash.is_empty()
            && previous_hash == new_hash
            && previous_status != "error"
        {
            let _ = sqlx::query(
                "UPDATE public.knowledge_document
                 SET indexing_status = 'completed', last_synced_at = NOW(),
                     data_source_info = $2, updated_at = NOW()
                 WHERE id = $1",
            )
            .bind(document_id)
            .bind(&updated_source_info)
            .execute(&state.pool)
            .await
            .map_err(|error| format!("更新文档同步时间失败：{error}"))?;
            return Ok(());
        }

        if let Some(ref resolved_title) = extracted.title
            && matches!(data_source_type.as_str(), "feishu_doc" | "web_crawl")
        {
            let _ = sqlx::query(
                "UPDATE public.knowledge_document
                 SET name = $2, parsing_completed_at = NOW(), data_source_info = $3,
                     content_hash = $4, indexing_status = 'cleaning', updated_at = NOW()
                 WHERE id = $1",
            )
            .bind(document_id)
            .bind(resolved_title)
            .bind(&updated_source_info)
            .bind(&new_hash)
            .execute(&state.pool)
            .await
            .map_err(|error| format!("更新文档解析完成状态失败：{error}"))?;
        } else {
            let _ = sqlx::query(
                "UPDATE public.knowledge_document
                 SET parsing_completed_at = NOW(), data_source_info = $2,
                     content_hash = $3, indexing_status = 'cleaning', updated_at = NOW()
                 WHERE id = $1",
            )
            .bind(document_id)
            .bind(&updated_source_info)
            .bind(&new_hash)
            .execute(&state.pool)
            .await
            .map_err(|error| format!("更新文档解析完成状态失败：{error}"))?;
        }

        if check_document_paused(&state.pool, document_id).await? {
            return Ok(());
        }

        let normalized_rule = normalize_process_rule(raw_rule.as_ref(), &doc_form);
        let cleaned_texts: Vec<String> = extracted
            .texts
            .iter()
            .filter(|text| !text.trim().is_empty())
            .map(|text| clean_text(text, Some(&normalized_rule)))
            .filter(|text| !text.trim().is_empty())
            .collect();
        let cleaned_qa: Vec<(String, String)> = extracted
            .qa_pairs
            .iter()
            .map(|(question, answer)| {
                (
                    clean_text(question, Some(&normalized_rule)),
                    clean_text(answer, Some(&normalized_rule)),
                )
            })
            .filter(|(question, _)| !question.trim().is_empty())
            .collect();

        let _ = sqlx::query(
            "UPDATE public.knowledge_document
             SET cleaning_completed_at = NOW(), indexing_status = 'splitting', updated_at = NOW()
             WHERE id = $1",
        )
        .bind(document_id)
        .execute(&state.pool)
        .await
        .map_err(|error| format!("更新文档清洗完成状态失败：{error}"))?;

        if check_document_paused(&state.pool, document_id).await? {
            return Ok(());
        }

        let prepared_segments = split_texts_into_prepared_segments(
            &cleaned_texts,
            &doc_form,
            &normalized_rule,
            &cleaned_qa,
            None,
        );
        if prepared_segments.is_empty() {
            return Err("文档切分结果为空，请检查文件内容或分段配置。".to_string());
        }

        let runtime_config = load_runtime_global_config(&state)
            .await
            .map_err(|error| error.message)?;
        let vector_store = VectorStore::from_config(&runtime_config.vector_store)?;
        vector_store
            .delete_by_document_id(&state.pool, &state.http_client, dataset_id, document_id)
            .await?;

        let mut transaction = state
            .pool
            .begin()
            .await
            .map_err(|error| format!("开启分段写入事务失败：{error}"))?;
        let _ = sqlx::query(
            "DELETE FROM public.knowledge_keyword_index WHERE dataset_id = $1 AND document_id = $2",
        )
        .bind(dataset_id)
        .bind(document_id)
        .execute(&mut *transaction)
        .await
        .map_err(|error| format!("清理文档关键词索引失败：{error}"))?;
        let _ = sqlx::query("DELETE FROM public.knowledge_child_chunk WHERE document_id = $1")
            .bind(document_id)
            .execute(&mut *transaction)
            .await
            .map_err(|error| format!("清理文档旧子分段失败：{error}"))?;
        let _ = sqlx::query("DELETE FROM public.knowledge_segment WHERE document_id = $1")
            .bind(document_id)
            .execute(&mut *transaction)
            .await
            .map_err(|error| format!("清理文档旧分段失败：{error}"))?;

        let mut created_segment_ids = Vec::new();
        let mut vector_targets: Vec<(Uuid, String, String)> = Vec::new();
        let mut total_words = 0i32;
        let mut total_tokens = 0i32;

        for segment in &prepared_segments {
            let segment_id = Uuid::now_v7();
            total_words += segment.word_count;
            total_tokens += segment.tokens;
            let keywords =
                extract_keywords(&format!("{}\n{}", segment.content, segment.answer), 12);
            let keywords_json = serde_json::to_value(&keywords).unwrap_or_else(|_| json!([]));

            let _ = sqlx::query(
                "INSERT INTO public.knowledge_segment
                 (id, dataset_id, document_id, position, content, answer, word_count, tokens,
                  keywords, index_node_id, index_node_hash, enabled, status, hit_count, error,
                  created_by_id, created_at, updated_at)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, true, 'indexing', 0, '',
                         $12, NOW(), NOW())",
            )
            .bind(segment_id)
            .bind(dataset_id)
            .bind(document_id)
            .bind(segment.position)
            .bind(&segment.content)
            .bind(&segment.answer)
            .bind(segment.word_count)
            .bind(segment.tokens)
            .bind(&keywords_json)
            .bind(&segment.index_node_id)
            .bind(&segment.index_node_hash)
            .bind(created_by_id)
            .execute(&mut *transaction)
            .await
            .map_err(|error| format!("写入分段记录失败：{error}"))?;

            let _ = index_segment_keywords_in_transaction(
                &mut transaction,
                dataset_id,
                document_id,
                segment_id,
                &segment.content,
                &segment.answer,
                Some(&keywords),
            )
            .await
            .map_err(|error| error.message)?;

            created_segment_ids.push(segment_id);
            if doc_form == "hierarchical_model" && !segment.child_chunks.is_empty() {
                for child in &segment.child_chunks {
                    let child_id = Uuid::now_v7();
                    let _ = sqlx::query(
                        "INSERT INTO public.knowledge_child_chunk
                         (id, dataset_id, document_id, segment_id, position, content, word_count,
                          index_node_id, index_node_hash, chunk_type, created_by_id, created_at, updated_at)
                         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, 'automatic', $10, NOW(), NOW())",
                    )
                    .bind(child_id)
                    .bind(dataset_id)
                    .bind(document_id)
                    .bind(segment_id)
                    .bind(child.position)
                    .bind(&child.content)
                    .bind(child.word_count)
                    .bind(&child.index_node_id)
                    .bind(&child.index_node_hash)
                    .bind(created_by_id)
                    .execute(&mut *transaction)
                    .await
                    .map_err(|error| format!("写入子分段记录失败：{error}"))?;
                    vector_targets.push((
                        segment_id,
                        child.index_node_id.clone(),
                        child.content.clone(),
                    ));
                }
            } else {
                vector_targets.push((
                    segment_id,
                    segment.index_node_id.clone(),
                    segment.content.clone(),
                ));
            }
        }

        transaction
            .commit()
            .await
            .map_err(|error| format!("提交分段写入事务失败：{error}"))?;

        let _ = sqlx::query(
            "UPDATE public.knowledge_document
             SET splitting_completed_at = NOW(), indexing_status = 'indexing', updated_at = NOW()
             WHERE id = $1",
        )
        .bind(document_id)
        .execute(&state.pool)
        .await
        .map_err(|error| format!("更新文档分段完成状态失败：{error}"))?;

        if check_document_paused(&state.pool, document_id).await? {
            return Ok(());
        }

        if indexing_technique == "high_quality" && !vector_targets.is_empty() {
            let (provider_config, chosen_model) = runtime_config
                .resolve_embedding_provider(&embedding_provider, &embedding_model)?;
            let texts_to_embed: Vec<String> = vector_targets
                .iter()
                .map(|(_, _, content)| content.clone())
                .collect();
            let vectors = embed_texts_with_cache(
                &state.pool,
                &state.http_client,
                &provider_config,
                &chosen_model,
                &texts_to_embed,
            )
            .await?;
            let vector_records: Vec<VectorRecord> = vector_targets
                .into_iter()
                .zip(vectors.into_iter())
                .map(|((segment_id, index_node_id, content), vector)| VectorRecord {
                    index_node_id,
                    document_id,
                    segment_id,
                    content,
                    vector,
                })
                .collect();
            if let Some(first_record) = vector_records.first() {
                let dimension = first_record.vector.len() as i32;
                if existing_dimension != Some(dimension) {
                    let _ = sqlx::query(
                        "UPDATE public.knowledge_dataset SET vector_dimension = $2, updated_at = NOW() WHERE id = $1",
                    )
                    .bind(dataset_id)
                    .bind(dimension)
                    .execute(&state.pool)
                    .await;
                }
            }
            vector_store
                .upsert_vectors(&state.pool, &state.http_client, dataset_id, &vector_records)
                .await?;
        }

        let _ = sqlx::query(
            "UPDATE public.knowledge_segment
             SET status = 'completed', error = '', updated_at = NOW()
             WHERE id = ANY($1)",
        )
        .bind(&created_segment_ids)
        .execute(&state.pool)
        .await
        .map_err(|error| format!("更新分段完成状态失败：{error}"))?;

        let latency = (started.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
        let _ = sqlx::query(
            "UPDATE public.knowledge_document
             SET word_count = $2, tokens = $3, indexing_latency = $4,
                 indexing_status = 'completed', completed_at = NOW(), last_synced_at = NOW(),
                 error = '', updated_at = NOW()
             WHERE id = $1",
        )
        .bind(document_id)
        .bind(total_words)
        .bind(total_tokens)
        .bind(latency)
        .execute(&state.pool)
        .await
        .map_err(|error| format!("更新文档索引完成状态失败：{error}"))?;

        let _ = sqlx::query("UPDATE public.knowledge_dataset SET updated_at = NOW() WHERE id = $1")
            .bind(dataset_id)
            .execute(&state.pool)
            .await;

        Ok(())
    }
    .await;

    if let Err(error_message) = &execution {
        mark_document_error(&state.pool, document_id, error_message).await;
    }
    execution
}

pub fn spawn_index_document(
    state: Arc<KnowledgePluginState>,
    document_id: Uuid,
    caller_headers: CallerForwardHeaders,
    skip_if_unchanged: bool,
) {
    tokio::spawn(async move {
        if let Err(error_message) =
            index_document(state, document_id, caller_headers, skip_if_unchanged).await
        {
            error!("后台索引文档 {document_id} 失败：{error_message}");
        }
    });
}

pub async fn refresh_document_stats(pool: &PgPool, document_id: Uuid) -> Result<(), PluginError> {
    let row = sqlx::query(
        "SELECT COALESCE(SUM(word_count), 0)::int4 AS total_words,
                COALESCE(SUM(tokens), 0)::int4 AS total_tokens
         FROM public.knowledge_segment
         WHERE document_id = $1",
    )
    .bind(document_id)
    .fetch_one(pool)
    .await
    .map_err(|error| PluginError::internal(format!("统计文档字数失败：{error}")))?;
    let total_words: i32 = row.try_get("total_words").unwrap_or(0);
    let total_tokens: i32 = row.try_get("total_tokens").unwrap_or(0);
    let _ = sqlx::query(
        "UPDATE public.knowledge_document SET word_count = $2, tokens = $3, updated_at = NOW() WHERE id = $1",
    )
    .bind(document_id)
    .bind(total_words)
    .bind(total_tokens)
    .execute(pool)
    .await
    .map_err(|error| PluginError::internal(format!("更新文档统计信息失败：{error}")))?;
    Ok(())
}

pub async fn index_single_segment(
    state: &KnowledgePluginState,
    dataset_id: Uuid,
    document_id: Uuid,
    segment_id: Uuid,
    explicit_keywords: Option<&[String]>,
) -> Result<(), PluginError> {
    let row = sqlx::query(
        "SELECT s.content, s.answer, s.enabled AS segment_enabled, s.index_node_id,
                d.enabled AS document_enabled, d.archived AS document_archived, d.doc_form,
                ds.indexing_technique, ds.embedding_provider, ds.embedding_model, ds.vector_dimension
         FROM public.knowledge_segment s
         JOIN public.knowledge_document d ON d.id = s.document_id
         JOIN public.knowledge_dataset ds ON ds.id = s.dataset_id
         WHERE s.id = $1 AND s.dataset_id = $2 AND s.document_id = $3
         LIMIT 1",
    )
    .bind(segment_id)
    .bind(dataset_id)
    .bind(document_id)
    .fetch_optional(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询待索引分段失败：{error}")))?
    .ok_or_else(|| PluginError::not_found("分段不存在。"))?;

    let content: String = row.try_get("content").unwrap_or_default();
    let answer: String = row.try_get("answer").unwrap_or_default();
    let segment_enabled: bool = row.try_get("segment_enabled").unwrap_or(true);
    let segment_node_id: String = row.try_get("index_node_id").unwrap_or_default();
    let document_enabled: bool = row.try_get("document_enabled").unwrap_or(true);
    let document_archived: bool = row.try_get("document_archived").unwrap_or(false);
    let doc_form: String = row.try_get("doc_form").unwrap_or_default();
    let indexing_technique: String = row.try_get("indexing_technique").unwrap_or_default();
    let embedding_provider: String = row.try_get("embedding_provider").unwrap_or_default();
    let embedding_model: String = row.try_get("embedding_model").unwrap_or_default();
    let existing_dimension: Option<i32> = row.try_get("vector_dimension").ok().flatten();

    let child_rows = sqlx::query(
        "SELECT index_node_id, content
         FROM public.knowledge_child_chunk
         WHERE segment_id = $1
         ORDER BY position ASC, created_at ASC",
    )
    .bind(segment_id)
    .fetch_all(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("查询子分段列表失败：{error}")))?;

    let mut stale_node_ids = Vec::new();
    if !segment_node_id.is_empty() {
        stale_node_ids.push(segment_node_id.clone());
    }
    let mut children: Vec<(String, String)> = Vec::new();
    for child_row in child_rows {
        let node_id: String = child_row.try_get("index_node_id").unwrap_or_default();
        let child_content: String = child_row.try_get("content").unwrap_or_default();
        if !node_id.is_empty() {
            stale_node_ids.push(node_id.clone());
            children.push((node_id, child_content));
        }
    }

    let runtime_config = load_runtime_global_config(state).await?;
    let vector_store =
        VectorStore::from_config(&runtime_config.vector_store).map_err(PluginError::bad_request)?;
    vector_store
        .delete_by_node_ids(&state.pool, &state.http_client, dataset_id, &stale_node_ids)
        .await
        .map_err(PluginError::bad_gateway)?;

    if !segment_enabled || !document_enabled || document_archived {
        let _ = sqlx::query("DELETE FROM public.knowledge_keyword_index WHERE segment_id = $1")
            .bind(segment_id)
            .execute(&state.pool)
            .await
            .map_err(|error| PluginError::internal(format!("删除分段关键词索引失败：{error}")))?;
        return Ok(());
    }

    let mut transaction = state
        .pool
        .begin()
        .await
        .map_err(|error| PluginError::internal(format!("开启分段索引事务失败：{error}")))?;
    let keywords = index_segment_keywords_in_transaction(
        &mut transaction,
        dataset_id,
        document_id,
        segment_id,
        &content,
        &answer,
        explicit_keywords,
    )
    .await?;
    let _ = sqlx::query(
        "UPDATE public.knowledge_segment
         SET keywords = $2, updated_at = NOW()
         WHERE id = $1",
    )
    .bind(segment_id)
    .bind(serde_json::to_value(&keywords).unwrap_or_else(|_| json!([])))
    .execute(&mut *transaction)
    .await
    .map_err(|error| PluginError::internal(format!("更新分段关键词失败：{error}")))?;
    transaction
        .commit()
        .await
        .map_err(|error| PluginError::internal(format!("提交分段关键词事务失败：{error}")))?;

    if indexing_technique == "high_quality" {
        let (provider_config, chosen_model) = runtime_config
            .resolve_embedding_provider(&embedding_provider, &embedding_model)
            .map_err(PluginError::bad_request)?;
        let targets: Vec<(String, String)> =
            if doc_form == "hierarchical_model" && !children.is_empty() {
                children
            } else {
                vec![(segment_node_id, content)]
            };
        let texts: Vec<String> = targets.iter().map(|(_, text)| text.clone()).collect();
        let vectors = embed_texts_with_cache(
            &state.pool,
            &state.http_client,
            &provider_config,
            &chosen_model,
            &texts,
        )
        .await
        .map_err(PluginError::bad_gateway)?;
        let records: Vec<VectorRecord> = targets
            .into_iter()
            .zip(vectors.into_iter())
            .map(|((index_node_id, text), vector)| VectorRecord {
                index_node_id,
                document_id,
                segment_id,
                content: text,
                vector,
            })
            .collect();
        if let Some(first_record) = records.first() {
            let dimension = first_record.vector.len() as i32;
            if existing_dimension != Some(dimension) {
                let _ = sqlx::query(
                    "UPDATE public.knowledge_dataset SET vector_dimension = $2, updated_at = NOW() WHERE id = $1",
                )
                .bind(dataset_id)
                .bind(dimension)
                .execute(&state.pool)
                .await;
            }
        }
        vector_store
            .upsert_vectors(&state.pool, &state.http_client, dataset_id, &records)
            .await
            .map_err(PluginError::bad_gateway)?;
    }

    let _ = sqlx::query(
        "UPDATE public.knowledge_segment
         SET status = 'completed', error = '', updated_at = NOW()
         WHERE id = $1",
    )
    .bind(segment_id)
    .execute(&state.pool)
    .await
    .map_err(|error| PluginError::internal(format!("更新分段状态失败：{error}")))?;
    refresh_document_stats(&state.pool, document_id).await?;
    Ok(())
}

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

pub async fn reindex_dataset(state: Arc<KnowledgePluginState>, dataset_id: Uuid) -> Result<usize, String> {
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
