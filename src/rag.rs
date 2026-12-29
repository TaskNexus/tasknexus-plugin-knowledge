use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use sqlx::{PgPool, Row};
use uuid::Uuid;

use crate::config::RuntimeGlobalConfig;
use crate::vector_store::{VectorStore, embed_texts_with_cache, retrieve_external_dataset};

const DEFAULT_SEPARATORS: &[&str] = &["\n\n", "\n", "。", ". ", " ", ""];

const STOPWORDS: &[&str] = &[
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个", "上", "也",
    "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好", "自己", "这", "那",
    "为", "之", "与", "及", "或", "等", "中", "对", "将", "把", "被", "从", "而", "但", "并",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "not", "but", "you", "your", "can", "will", "into", "about", "what", "how", "when", "where",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TextChunk {
    pub index: usize,
    pub content: String,
    pub char_start: usize,
    pub char_end: usize,
}

#[derive(Debug, Clone)]
pub struct PreparedChildChunk {
    pub position: i32,
    pub content: String,
    pub word_count: i32,
    pub index_node_id: String,
    pub index_node_hash: String,
}

#[derive(Debug, Clone)]
pub struct PreparedSegment {
    pub position: i32,
    pub content: String,
    pub answer: String,
    pub word_count: i32,
    pub tokens: i32,
    pub index_node_id: String,
    pub index_node_hash: String,
    pub child_chunks: Vec<PreparedChildChunk>,
}

pub fn built_in_metadata_fields() -> Vec<Value> {
    vec![
        json!({ "id": "built-in", "name": "document_name", "field_type": "string", "is_built_in": true }),
        json!({ "id": "built-in", "name": "uploader", "field_type": "string", "is_built_in": true }),
        json!({ "id": "built-in", "name": "upload_date", "field_type": "time", "is_built_in": true }),
        json!({ "id": "built-in", "name": "last_update_date", "field_type": "time", "is_built_in": true }),
        json!({ "id": "built-in", "name": "source", "field_type": "string", "is_built_in": true }),
    ]
}

pub fn compute_text_hash(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    hex::encode(hasher.finalize())
}

pub fn estimate_token_count(text: &str) -> i32 {
    if text.is_empty() {
        return 0;
    }
    let mut cjk_count = 0usize;
    let mut total_count = 0usize;
    for character in text.chars() {
        total_count += 1;
        if ('\u{4e00}'..='\u{9fff}').contains(&character) {
            cjk_count += 1;
        }
    }
    let other_count = total_count.saturating_sub(cjk_count);
    let estimate = cjk_count + other_count.div_ceil(4);
    estimate.max(1) as i32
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
    let characters: Vec<char> = text.chars().collect();
    if characters.is_empty() {
        return Ok(Vec::new());
    }
    let step = chunk_size - overlap;
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut index = 0usize;
    while start < characters.len() {
        let end = (start + chunk_size).min(characters.len());
        let content: String = characters[start..end].iter().collect();
        chunks.push(TextChunk {
            index,
            content,
            char_start: start,
            char_end: end,
        });
        if end == characters.len() {
            break;
        }
        start += step;
        index += 1;
    }
    Ok(chunks)
}

pub fn decode_separator(raw_separator: &str) -> String {
    raw_separator
        .replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\t", "\t")
}

pub fn normalize_process_rule(raw_rule: Option<&Value>, doc_form: &str) -> Value {
    let default_mode = if doc_form == "hierarchical_model" {
        "hierarchical"
    } else {
        "automatic"
    };
    let mode = raw_rule
        .and_then(|rule| rule.get("mode"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| matches!(*value, "automatic" | "custom" | "hierarchical"))
        .unwrap_or(default_mode);

    let rules_object = raw_rule
        .and_then(|rule| rule.get("rules"))
        .and_then(Value::as_object);
    let pre_processing_rules = rules_object
        .and_then(|object| object.get("pre_processing_rules"))
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let id = item.get("id")?.as_str()?.trim();
                    if id.is_empty() {
                        return None;
                    }
                    let enabled = item.get("enabled").and_then(Value::as_bool).unwrap_or(false);
                    Some(json!({ "id": id, "enabled": enabled }))
                })
                .collect::<Vec<Value>>()
        })
        .unwrap_or_else(|| {
            vec![
                json!({ "id": "remove_extra_spaces", "enabled": true }),
                json!({ "id": "remove_urls_emails", "enabled": false }),
            ]
        });

    let segmentation = rules_object
        .and_then(|object| object.get("segmentation"))
        .and_then(Value::as_object);
    let max_tokens = segmentation
        .and_then(|object| object.get("max_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(500)
        .clamp(50, 8000);
    let chunk_overlap = segmentation
        .and_then(|object| object.get("chunk_overlap"))
        .and_then(Value::as_i64)
        .unwrap_or(50)
        .clamp(0, max_tokens - 1);
    let separator = segmentation
        .and_then(|object| object.get("separator"))
        .and_then(Value::as_str)
        .unwrap_or("\n\n");

    let parent_mode = rules_object
        .and_then(|object| object.get("parent_mode"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| matches!(*value, "paragraph" | "full_doc"))
        .unwrap_or("paragraph");

    let subchunk = rules_object
        .and_then(|object| object.get("subchunk_segmentation"))
        .and_then(Value::as_object);
    let sub_max_tokens = subchunk
        .and_then(|object| object.get("max_tokens"))
        .and_then(Value::as_i64)
        .unwrap_or(200)
        .clamp(50, 4000);
    let sub_overlap = subchunk
        .and_then(|object| object.get("chunk_overlap"))
        .and_then(Value::as_i64)
        .unwrap_or(20)
        .clamp(0, sub_max_tokens - 1);
    let sub_separator = subchunk
        .and_then(|object| object.get("separator"))
        .and_then(Value::as_str)
        .unwrap_or("\n");

    json!({
        "mode": mode,
        "rules": {
            "pre_processing_rules": pre_processing_rules,
            "segmentation": {
                "separator": separator,
                "max_tokens": max_tokens,
                "chunk_overlap": chunk_overlap
            },
            "parent_mode": parent_mode,
            "subchunk_segmentation": {
                "separator": sub_separator,
                "max_tokens": sub_max_tokens,
                "chunk_overlap": sub_overlap
            }
        }
    })
}

pub struct FixedRecursiveTextSplitter {
    fixed_separator: String,
    chunk_size: usize,
    chunk_overlap: usize,
    separators: Vec<String>,
}

impl FixedRecursiveTextSplitter {
    pub fn new(fixed_separator: &str, chunk_size: usize, chunk_overlap: usize) -> Self {
        let clamped_size = chunk_size.max(50);
        let clamped_overlap = chunk_overlap.min(clamped_size - 1);
        Self {
            fixed_separator: decode_separator(fixed_separator),
            chunk_size: clamped_size,
            chunk_overlap: clamped_overlap,
            separators: DEFAULT_SEPARATORS
                .iter()
                .map(|separator| (*separator).to_string())
                .collect(),
        }
    }

    pub fn split_text(&self, text: &str) -> Vec<String> {
        if text.trim().is_empty() {
            return Vec::new();
        }
        let initial_parts: Vec<&str> = if self.fixed_separator.is_empty() {
            vec![text]
        } else {
            text.split(&self.fixed_separator).collect()
        };

        let mut final_chunks = Vec::new();
        let mut pending_parts: Vec<String> = Vec::new();
        let mut pending_length = 0usize;
        let joiner = self.fixed_separator.as_str();
        let joiner_length = joiner.chars().count();

        for part in initial_parts {
            let stripped = part.trim();
            if stripped.is_empty() {
                continue;
            }
            let part_length = stripped.chars().count();
            if part_length > self.chunk_size {
                if !pending_parts.is_empty() {
                    final_chunks.extend(self.merge_splits(&pending_parts, joiner));
                    pending_parts.clear();
                    pending_length = 0;
                }
                final_chunks.extend(self.recursive_split(stripped, &self.separators));
            } else {
                if !pending_parts.is_empty()
                    && pending_length + part_length + joiner_length > self.chunk_size
                {
                    final_chunks.extend(self.merge_splits(&pending_parts, joiner));
                    pending_parts.clear();
                    pending_length = 0;
                }
                pending_parts.push(stripped.to_string());
                pending_length += part_length + joiner_length;
            }
        }
        if !pending_parts.is_empty() {
            final_chunks.extend(self.merge_splits(&pending_parts, joiner));
        }

        let mut cleaned_chunks = Vec::new();
        for chunk in final_chunks {
            let mut normalized = chunk.trim();
            if let Some(rest) = normalized.strip_prefix('.') {
                normalized = rest.trim();
            } else if let Some(rest) = normalized.strip_prefix('。') {
                normalized = rest.trim();
            }
            if !normalized.is_empty() {
                cleaned_chunks.push(normalized.to_string());
            }
        }
        cleaned_chunks
    }

    fn recursive_split(&self, text: &str, separators: &[String]) -> Vec<String> {
        if text.chars().count() <= self.chunk_size {
            return if text.trim().is_empty() {
                Vec::new()
            } else {
                vec![text.to_string()]
            };
        }

        let mut chosen_separator = String::new();
        let mut remaining_separators: &[String] = &[];
        for (index, candidate) in separators.iter().enumerate() {
            if candidate.is_empty() {
                chosen_separator.clear();
                remaining_separators = &[];
                break;
            }
            if text.contains(candidate.as_str()) {
                chosen_separator = candidate.clone();
                remaining_separators = &separators[index + 1..];
                break;
            }
        }

        if chosen_separator.is_empty() {
            return self.split_by_characters(text);
        }

        let raw_parts: Vec<String> = if chosen_separator == " " {
            let spaces = Regex::new(r" +").unwrap();
            spaces.split(text).map(str::to_string).collect()
        } else {
            text.split(chosen_separator.as_str())
                .map(str::to_string)
                .collect()
        };
        let parts: Vec<String> = raw_parts
            .into_iter()
            .filter(|part| !part.trim().is_empty())
            .collect();

        let mut good_splits = Vec::new();
        let mut results = Vec::new();
        for part in parts {
            if part.chars().count() <= self.chunk_size {
                good_splits.push(part);
            } else {
                if !good_splits.is_empty() {
                    results.extend(self.merge_splits(&good_splits, &chosen_separator));
                    good_splits.clear();
                }
                if !remaining_separators.is_empty() {
                    results.extend(self.recursive_split(&part, remaining_separators));
                } else {
                    results.extend(self.split_by_characters(&part));
                }
            }
        }
        if !good_splits.is_empty() {
            results.extend(self.merge_splits(&good_splits, &chosen_separator));
        }
        results
    }

    fn merge_splits(&self, splits: &[String], separator: &str) -> Vec<String> {
        let mut chunks = Vec::new();
        let mut current: Vec<String> = Vec::new();
        let mut current_length = 0usize;
        let separator_length = separator.chars().count();

        for item in splits {
            let item_length = item.chars().count();
            let added_length = item_length + if current.is_empty() { 0 } else { separator_length };
            if !current.is_empty() && current_length + added_length > self.chunk_size {
                let joined = current.join(separator).trim().to_string();
                if !joined.is_empty() {
                    chunks.push(joined);
                }
                while !current.is_empty()
                    && (current_length > self.chunk_overlap
                        || (current_length + item_length + separator_length > self.chunk_size
                            && current_length > 0))
                {
                    let removed = current.remove(0);
                    let removed_length = removed.chars().count()
                        + if current.is_empty() {
                            0
                        } else {
                            separator_length
                        };
                    current_length = current_length.saturating_sub(removed_length);
                }
            }
            let prefix_length = if current.is_empty() {
                0
            } else {
                separator_length
            };
            current.push(item.clone());
            current_length += item_length + prefix_length;
        }

        if !current.is_empty() {
            let joined = current.join(separator).trim().to_string();
            if !joined.is_empty() {
                chunks.push(joined);
            }
        }
        chunks
    }

    fn split_by_characters(&self, text: &str) -> Vec<String> {
        let characters: Vec<char> = text.chars().collect();
        let step = (self.chunk_size.saturating_sub(self.chunk_overlap)).max(1);
        let mut chunks = Vec::new();
        let mut start = 0usize;
        while start < characters.len() {
            let end = (start + self.chunk_size).min(characters.len());
            let piece: String = characters[start..end].iter().collect();
            let trimmed = piece.trim();
            if !trimmed.is_empty() {
                chunks.push(trimmed.to_string());
            }
            if end >= characters.len() {
                break;
            }
            start += step;
        }
        chunks
    }
}

pub fn split_texts_into_prepared_segments(
    extracted_texts: &[String],
    doc_form: &str,
    process_rule: &Value,
    qa_pairs: &[(String, String)],
    preview_limit: Option<usize>,
) -> Vec<PreparedSegment> {
    let rules = process_rule.get("rules").unwrap_or(process_rule);
    let segmentation = rules.get("segmentation");
    let separator = segmentation
        .and_then(|item| item.get("separator"))
        .and_then(Value::as_str)
        .unwrap_or("\n\n");
    let max_tokens = segmentation
        .and_then(|item| item.get("max_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(500) as usize;
    let overlap = segmentation
        .and_then(|item| item.get("chunk_overlap"))
        .and_then(Value::as_u64)
        .unwrap_or(50) as usize;

    let mut results = Vec::new();
    if doc_form == "qa_model" {
        let pairs: Vec<(String, String)> = if !qa_pairs.is_empty() {
            qa_pairs.to_vec()
        } else {
            parse_qa_pairs(&extracted_texts.join("\n\n"))
        };
        for (index, (question, answer)) in pairs.into_iter().enumerate() {
            let clean_question = question.trim().to_string();
            let clean_answer = answer.trim().to_string();
            if clean_question.is_empty() {
                continue;
            }
            let combined = format!("{clean_question}\n{clean_answer}");
            results.push(PreparedSegment {
                position: (index + 1) as i32,
                word_count: (clean_question.chars().count() + clean_answer.chars().count()) as i32,
                tokens: estimate_token_count(&combined),
                index_node_id: Uuid::now_v7().to_string(),
                index_node_hash: compute_text_hash(&clean_question),
                content: clean_question,
                answer: clean_answer,
                child_chunks: Vec::new(),
            });
            if preview_limit.is_some_and(|limit| results.len() >= limit) {
                break;
            }
        }
        return results;
    }

    if doc_form == "hierarchical_model" {
        let parent_mode = rules
            .get("parent_mode")
            .and_then(Value::as_str)
            .unwrap_or("paragraph");
        let sub_config = rules.get("subchunk_segmentation");
        let sub_separator = sub_config
            .and_then(|item| item.get("separator"))
            .and_then(Value::as_str)
            .unwrap_or("\n");
        let sub_max_tokens = sub_config
            .and_then(|item| item.get("max_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(200) as usize;
        let sub_overlap = sub_config
            .and_then(|item| item.get("chunk_overlap"))
            .and_then(Value::as_u64)
            .unwrap_or(20) as usize;

        let child_splitter =
            FixedRecursiveTextSplitter::new(sub_separator, sub_max_tokens, sub_overlap);

        let parent_texts: Vec<String> = if parent_mode == "full_doc" {
            let joined = extracted_texts
                .iter()
                .map(|part| part.trim())
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join("\n\n");
            if joined.is_empty() {
                Vec::new()
            } else {
                vec![joined]
            }
        } else {
            let parent_splitter = FixedRecursiveTextSplitter::new(separator, max_tokens, overlap);
            let mut collected = Vec::new();
            for block in extracted_texts {
                collected.extend(parent_splitter.split_text(block));
            }
            collected
        };

        for (index, parent_content) in parent_texts.into_iter().enumerate() {
            let trimmed_parent = parent_content.trim().to_string();
            if trimmed_parent.is_empty() {
                continue;
            }
            let mut raw_children = child_splitter.split_text(&trimmed_parent);
            if raw_children.is_empty() {
                raw_children.push(trimmed_parent.clone());
            }
            let child_chunks: Vec<PreparedChildChunk> = raw_children
                .into_iter()
                .enumerate()
                .map(|(child_index, child_text)| PreparedChildChunk {
                    position: (child_index + 1) as i32,
                    word_count: child_text.chars().count() as i32,
                    index_node_id: Uuid::now_v7().to_string(),
                    index_node_hash: compute_text_hash(&child_text),
                    content: child_text,
                })
                .collect();
            results.push(PreparedSegment {
                position: (index + 1) as i32,
                word_count: trimmed_parent.chars().count() as i32,
                tokens: estimate_token_count(&trimmed_parent),
                index_node_id: Uuid::now_v7().to_string(),
                index_node_hash: compute_text_hash(&trimmed_parent),
                content: trimmed_parent,
                answer: String::new(),
                child_chunks,
            });
            if preview_limit.is_some_and(|limit| results.len() >= limit) {
                break;
            }
        }
        return results;
    }

    let splitter = FixedRecursiveTextSplitter::new(separator, max_tokens, overlap);
    let mut position = 0i32;
    for block in extracted_texts {
        for chunk_content in splitter.split_text(block) {
            position += 1;
            results.push(PreparedSegment {
                position,
                word_count: chunk_content.chars().count() as i32,
                tokens: estimate_token_count(&chunk_content),
                index_node_id: Uuid::now_v7().to_string(),
                index_node_hash: compute_text_hash(&chunk_content),
                content: chunk_content,
                answer: String::new(),
                child_chunks: Vec::new(),
            });
            if preview_limit.is_some_and(|limit| results.len() >= limit) {
                return results;
            }
        }
    }
    results
}

pub fn split_into_prepared_segments(
    raw_text: &str,
    doc_form: &str,
    process_rule: &Value,
    qa_pairs: &[(String, String)],
    preview_limit: Option<usize>,
) -> Vec<PreparedSegment> {
    let blocks = if raw_text.trim().is_empty() {
        Vec::new()
    } else {
        vec![raw_text.to_string()]
    };
    split_texts_into_prepared_segments(&blocks, doc_form, process_rule, qa_pairs, preview_limit)
}

fn parse_qa_pairs(text: &str) -> Vec<(String, String)> {
    let block_splitter = Regex::new(r"\n{2,}").unwrap();
    let mut pairs = Vec::new();
    for block in block_splitter.split(text.trim()) {
        let lines: Vec<&str> = block
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        let first = lines[0];
        let question = strip_qa_prefix(
            first,
            &["Q:", "Q：", "问:", "问：", "Question:", "Question："],
        );
        let answer_lines: Vec<String> = lines[1..]
            .iter()
            .map(|line| {
                strip_qa_prefix(line, &["A:", "A：", "答:", "答：", "Answer:", "Answer："])
            })
            .collect();
        pairs.push((question, answer_lines.join("\n")));
    }
    pairs
}

fn strip_qa_prefix(line: &str, prefixes: &[&str]) -> String {
    let lower = line.to_lowercase();
    for prefix in prefixes {
        if lower.starts_with(&prefix.to_lowercase()) {
            return line[prefix.len()..].trim().to_string();
        }
    }
    line.to_string()
}

pub fn tokenize_text(text: &str) -> Vec<String> {
    let stopwords: HashSet<&str> = STOPWORDS.iter().copied().collect();
    let mut tokens = Vec::new();
    let mut ascii_buffer = String::new();
    let mut cjk_buffer: Vec<char> = Vec::new();

    let flush_ascii = |buffer: &mut String, output: &mut Vec<String>| {
        if buffer.is_empty() {
            return;
        }
        let normalized = buffer.to_lowercase();
        buffer.clear();
        if normalized.len() > 1 && !stopwords.contains(normalized.as_str()) {
            output.push(normalized.chars().take(128).collect());
        }
    };

    let flush_cjk = |buffer: &mut Vec<char>, output: &mut Vec<String>| {
        if buffer.is_empty() {
            return;
        }
        let full: String = buffer.iter().collect();
        if !stopwords.contains(full.as_str()) {
            output.push(full.chars().take(128).collect());
        }
        if buffer.len() >= 2 {
            for window in buffer.windows(2) {
                let bigram: String = window.iter().collect();
                if !stopwords.contains(bigram.as_str()) {
                    output.push(bigram);
                }
            }
        }
        if buffer.len() >= 3 {
            for window in buffer.windows(3) {
                let trigram: String = window.iter().collect();
                if !stopwords.contains(trigram.as_str()) {
                    output.push(trigram);
                }
            }
        }
        buffer.clear();
    };

    for character in text.chars() {
        if character.is_ascii_alphanumeric() || character == '_' || character == '-' {
            flush_cjk(&mut cjk_buffer, &mut tokens);
            ascii_buffer.push(character);
        } else if ('\u{4e00}'..='\u{9fff}').contains(&character) {
            flush_ascii(&mut ascii_buffer, &mut tokens);
            cjk_buffer.push(character);
        } else {
            flush_ascii(&mut ascii_buffer, &mut tokens);
            flush_cjk(&mut cjk_buffer, &mut tokens);
        }
    }
    flush_ascii(&mut ascii_buffer, &mut tokens);
    flush_cjk(&mut cjk_buffer, &mut tokens);
    tokens
}

pub fn extract_keywords(text: &str, max_keywords: usize) -> Vec<String> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for token in tokenize_text(text) {
        *counts.entry(token).or_insert(0) += 1;
    }
    let mut ranked: Vec<(String, usize)> = counts.into_iter().collect();
    ranked.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    ranked
        .into_iter()
        .take(max_keywords)
        .map(|(word, _)| word)
        .collect()
}

pub fn compute_hashed_embedding(text: &str, dimensions: usize) -> Vec<f32> {
    let dimension = dimensions.max(16);
    let mut vector = vec![0.0f32; dimension];
    let characters: Vec<char> = text.to_lowercase().chars().collect();
    for window_size in [1usize, 2usize] {
        if characters.len() < window_size {
            continue;
        }
        for slice in characters.windows(window_size) {
            let mut hash: u64 = 1469598103934665603;
            for character in slice {
                hash ^= *character as u64;
                hash = hash.wrapping_mul(1099511628211);
            }
            let bucket = (hash as usize) % dimension;
            vector[bucket] += 1.0;
        }
    }
    normalize_vector(&vector)
}

pub fn normalize_vector(vector: &[f32]) -> Vec<f32> {
    let norm: f64 = vector
        .iter()
        .map(|value| {
            let number = f64::from(*value);
            number * number
        })
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 {
        return vector.to_vec();
    }
    vector
        .iter()
        .map(|value| (f64::from(*value) / norm) as f32)
        .collect()
}

pub fn vector_to_bytes(vector: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vector.len() * 4);
    for value in vector {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

pub fn bytes_to_vector(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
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

pub fn normalized_retrieval_model(indexing_technique: &str, stored: &Value) -> Value {
    let default_method = if indexing_technique == "high_quality" {
        "hybrid_search"
    } else {
        "keyword_search"
    };
    let mut merged = Map::new();
    merged.insert("search_method".to_string(), json!(default_method));
    merged.insert("reranking_enable".to_string(), json!(false));
    merged.insert("reranking_mode".to_string(), json!("weighted_score"));
    merged.insert(
        "reranking_model".to_string(),
        json!({
            "reranking_provider_name": "",
            "reranking_model_name": ""
        }),
    );
    merged.insert(
        "weights".to_string(),
        json!({
            "vector_weight": 0.7,
            "keyword_weight": 0.3
        }),
    );
    merged.insert("top_k".to_string(), json!(4));
    merged.insert("score_threshold_enabled".to_string(), json!(false));
    merged.insert("score_threshold".to_string(), json!(0.5));

    if let Some(object) = stored.as_object() {
        for (key, value) in object {
            merged.insert(key.clone(), value.clone());
        }
    }
    if merged
        .get("search_method")
        .and_then(Value::as_str)
        .is_none_or(|value| value.trim().is_empty())
    {
        merged.insert("search_method".to_string(), json!(default_method));
    }
    if !merged
        .get("reranking_model")
        .is_some_and(Value::is_object)
    {
        merged.insert(
            "reranking_model".to_string(),
            json!({
                "reranking_provider_name": "",
                "reranking_model_name": ""
            }),
        );
    }
    if !merged.get("weights").is_some_and(Value::is_object) {
        merged.insert(
            "weights".to_string(),
            json!({
                "vector_weight": 0.7,
                "keyword_weight": 0.3
            }),
        );
    }
    Value::Object(merged)
}

fn value_to_f64(value: Option<&Value>) -> Option<f64> {
    let item = value?;
    if let Some(number) = item.as_f64() {
        return Some(number);
    }
    let text = item.as_str()?.trim();
    if text.is_empty() {
        return None;
    }
    if let Ok(parsed) = text.parse::<f64>() {
        return Some(parsed);
    }
    DateTime::parse_from_rfc3339(text)
        .ok()
        .map(|date_time| date_time.timestamp() as f64)
}

pub fn evaluate_metadata_condition(
    actual: Option<&Value>,
    operator: &str,
    expected: Option<&Value>,
) -> bool {
    let is_empty = match actual {
        None | Some(Value::Null) => true,
        Some(Value::String(text)) => text.is_empty(),
        Some(Value::Array(items)) => items.is_empty(),
        _ => false,
    };
    if operator == "empty" {
        return is_empty;
    }
    if operator == "not empty" {
        return !is_empty;
    }
    if matches!(
        operator,
        "=" | "≠" | ">" | "<" | "≥" | "≤" | "before" | "after"
    ) {
        let Some(left) = value_to_f64(actual) else {
            return false;
        };
        let Some(right) = value_to_f64(expected) else {
            return false;
        };
        return match operator {
            "=" => (left - right).abs() < f64::EPSILON,
            "≠" => (left - right).abs() >= f64::EPSILON,
            ">" | "after" => left > right,
            "<" | "before" => left < right,
            "≥" => left >= right,
            "≤" => left <= right,
            _ => false,
        };
    }

    let actual_text = match actual {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
    };
    let expected_text = match expected {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => other.to_string(),
    };

    match operator {
        "is" => actual_text == expected_text,
        "is not" => actual_text != expected_text,
        "contains" => {
            if let Some(Value::Array(items)) = actual {
                items
                    .iter()
                    .any(|item| item.as_str().unwrap_or("") == expected_text)
            } else {
                actual_text.contains(&expected_text)
            }
        }
        "not contains" => {
            if let Some(Value::Array(items)) = actual {
                !items
                    .iter()
                    .any(|item| item.as_str().unwrap_or("") == expected_text)
            } else {
                !actual_text.contains(&expected_text)
            }
        }
        "start with" => actual_text.starts_with(&expected_text),
        "end with" => actual_text.ends_with(&expected_text),
        "in" => {
            if let Some(Value::Array(items)) = expected {
                items
                    .iter()
                    .any(|item| item.as_str().unwrap_or("") == actual_text)
            } else {
                actual_text == expected_text
            }
        }
        "not in" => {
            if let Some(Value::Array(items)) = expected {
                !items
                    .iter()
                    .any(|item| item.as_str().unwrap_or("") == actual_text)
            } else {
                actual_text != expected_text
            }
        }
        _ => false,
    }
}

#[derive(Debug, Clone)]
pub struct RawHit {
    pub index_node_id: String,
    pub segment_id: Uuid,
    pub content: String,
    pub score: f64,
}

async fn filter_document_ids_by_metadata(
    pool: &PgPool,
    dataset_id: Uuid,
    built_in_enabled: bool,
    metadata_conditions: Option<&Value>,
) -> Result<Option<Vec<Uuid>>, String> {
    let Some(conditions_object) = metadata_conditions.and_then(Value::as_object) else {
        return Ok(None);
    };
    let Some(conditions) = conditions_object.get("conditions").and_then(Value::as_array) else {
        return Ok(None);
    };
    if conditions.is_empty() {
        return Ok(None);
    }
    let logical_operator = conditions_object
        .get("logical_operator")
        .and_then(Value::as_str)
        .unwrap_or("and")
        .to_lowercase();

    let rows = sqlx::query(
        "SELECT d.id, d.name, d.data_source_type, d.doc_metadata, d.created_at, d.updated_at,
                COALESCE(u.username, '') AS uploader
         FROM public.knowledge_document d
         LEFT JOIN public.users_user u ON u.id = d.created_by_id
         WHERE d.dataset_id = $1 AND d.enabled = true AND d.archived = false
           AND d.indexing_status = 'completed'",
    )
    .bind(dataset_id)
    .fetch_all(pool)
    .await
    .map_err(|error| format!("按元数据筛选文档失败：{error}"))?;

    let mut matched = Vec::new();
    for row in rows {
        let document_id: Uuid = row.try_get("id").map_err(|error| error.to_string())?;
        let mut metadata = row
            .try_get::<Value, _>("doc_metadata")
            .ok()
            .and_then(|value| value.as_object().cloned())
            .unwrap_or_default();
        if built_in_enabled {
            let name: String = row.try_get("name").unwrap_or_default();
            let uploader: String = row.try_get("uploader").unwrap_or_default();
            let source: String = row.try_get("data_source_type").unwrap_or_default();
            let created_at: Option<DateTime<Utc>> = row.try_get("created_at").ok();
            let updated_at: Option<DateTime<Utc>> = row.try_get("updated_at").ok();
            metadata
                .entry("document_name".to_string())
                .or_insert_with(|| json!(name));
            metadata
                .entry("uploader".to_string())
                .or_insert_with(|| json!(uploader));
            metadata
                .entry("upload_date".to_string())
                .or_insert_with(|| {
                    json!(
                        created_at
                            .map(|date_time| date_time.timestamp() as f64)
                            .unwrap_or(0.0)
                    )
                });
            metadata
                .entry("last_update_date".to_string())
                .or_insert_with(|| {
                    json!(
                        updated_at
                            .map(|date_time| date_time.timestamp() as f64)
                            .unwrap_or(0.0)
                    )
                });
            metadata
                .entry("source".to_string())
                .or_insert_with(|| json!(source));
        }

        let mut outcomes = Vec::new();
        for condition in conditions {
            let Some(name) = condition.get("name").and_then(Value::as_str) else {
                continue;
            };
            if name.is_empty() {
                continue;
            }
            let operator = condition
                .get("comparison_operator")
                .and_then(Value::as_str)
                .unwrap_or("is");
            let expected = condition.get("value");
            outcomes.push(evaluate_metadata_condition(
                metadata.get(name),
                operator,
                expected,
            ));
        }
        let passed = if outcomes.is_empty() {
            true
        } else if logical_operator == "or" {
            outcomes.iter().any(|value| *value)
        } else {
            outcomes.iter().all(|value| *value)
        };
        if passed {
            matched.push(document_id);
        }
    }
    Ok(Some(matched))
}

async fn search_by_bm25_pg(
    pool: &PgPool,
    dataset_id: Uuid,
    query: &str,
    top_k: usize,
    score_threshold: Option<f64>,
    document_ids_filter: Option<&[Uuid]>,
) -> Result<Vec<RawHit>, String> {
    let mut query_terms = Vec::new();
    let mut seen_terms = HashSet::new();
    for term in tokenize_text(query) {
        if seen_terms.insert(term.clone()) {
            query_terms.push(term);
        }
    }
    if query_terms.is_empty() {
        let trimmed = query.trim().to_lowercase();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        query_terms.push(trimmed);
    }
    if document_ids_filter.is_some_and(|ids| ids.is_empty()) {
        return Ok(Vec::new());
    }

    let total_segments: i64 = sqlx::query_scalar(
        "SELECT COUNT(*)::bigint
         FROM public.knowledge_segment s
         JOIN public.knowledge_document d ON d.id = s.document_id
         WHERE s.dataset_id = $1 AND s.enabled = true AND s.status = 'completed'
           AND d.enabled = true AND d.archived = false
           AND ($2::uuid[] IS NULL OR s.document_id = ANY($2))",
    )
    .bind(dataset_id)
    .bind(document_ids_filter)
    .fetch_one(pool)
    .await
    .map_err(|error| format!("统计知识库分段总数失败：{error}"))?;

    if total_segments == 0 {
        return Ok(Vec::new());
    }

    let index_rows = sqlx::query(
        "SELECT k.segment_id, k.keyword, k.term_frequency
         FROM public.knowledge_keyword_index k
         JOIN public.knowledge_segment s ON s.id = k.segment_id
         JOIN public.knowledge_document d ON d.id = k.document_id
         WHERE k.dataset_id = $1
           AND k.keyword = ANY($2)
           AND s.enabled = true AND s.status = 'completed'
           AND d.enabled = true AND d.archived = false
           AND ($3::uuid[] IS NULL OR k.document_id = ANY($3))",
    )
    .bind(dataset_id)
    .bind(&query_terms)
    .bind(document_ids_filter)
    .fetch_all(pool)
    .await
    .map_err(|error| format!("查询知识库关键词索引失败：{error}"))?;

    if index_rows.is_empty() {
        let patterns: Vec<String> = query_terms
            .iter()
            .take(8)
            .map(|term| format!("%{term}%"))
            .collect();
        let fallback_rows = sqlx::query(
            "SELECT DISTINCT s.id, s.document_id, s.index_node_id, s.content, s.position
             FROM public.knowledge_segment s
             JOIN public.knowledge_document d ON d.id = s.document_id
             LEFT JOIN public.knowledge_child_chunk c ON c.segment_id = s.id
             WHERE s.dataset_id = $1 AND s.enabled = true AND s.status = 'completed'
               AND d.enabled = true AND d.archived = false
               AND ($2::uuid[] IS NULL OR s.document_id = ANY($2))
               AND (
                   s.content ILIKE ANY($3)
                   OR s.answer ILIKE ANY($3)
                   OR c.content ILIKE ANY($3)
               )
             ORDER BY s.position ASC
             LIMIT $4",
        )
        .bind(dataset_id)
        .bind(document_ids_filter)
        .bind(&patterns)
        .bind(top_k.max(1) as i64)
        .fetch_all(pool)
        .await
        .map_err(|error| format!("全文模糊检索知识库分段失败：{error}"))?;

        let mut hits = Vec::new();
        for row in fallback_rows {
            let score = 0.35f64;
            if score_threshold.is_some_and(|threshold| score < threshold) {
                continue;
            }
            hits.push(RawHit {
                segment_id: row.try_get("id").map_err(|error| error.to_string())?,
                index_node_id: row.try_get("index_node_id").unwrap_or_default(),
                content: row.try_get("content").unwrap_or_default(),
                score,
            });
        }
        return Ok(hits);
    }

    let mut document_frequency: HashMap<String, usize> = HashMap::new();
    let mut segment_term_frequencies: HashMap<Uuid, HashMap<String, i32>> = HashMap::new();
    for row in index_rows {
        let segment_id: Uuid = row
            .try_get("segment_id")
            .map_err(|error| error.to_string())?;
        let keyword: String = row.try_get("keyword").unwrap_or_default();
        let term_frequency: i32 = row.try_get("term_frequency").unwrap_or(1);
        let entry = segment_term_frequencies.entry(segment_id).or_default();
        if !entry.contains_key(&keyword) {
            *document_frequency.entry(keyword.clone()).or_insert(0) += 1;
        }
        entry.insert(keyword, term_frequency);
    }

    let candidate_ids: Vec<Uuid> = segment_term_frequencies.keys().copied().collect();
    let segment_rows = sqlx::query(
        "SELECT id, document_id, index_node_id, content, word_count
         FROM public.knowledge_segment
         WHERE id = ANY($1) AND enabled = true AND status = 'completed'",
    )
    .bind(&candidate_ids)
    .fetch_all(pool)
    .await
    .map_err(|error| format!("加载候选分段信息失败：{error}"))?;

    if segment_rows.is_empty() {
        return Ok(Vec::new());
    }

    struct SegmentCandidate {
        index_node_id: String,
        content: String,
        word_count: i32,
    }

    let mut candidates = HashMap::new();
    let mut total_words = 0usize;
    for row in segment_rows {
        let id: Uuid = row.try_get("id").map_err(|error| error.to_string())?;
        let word_count: i32 = row.try_get("word_count").unwrap_or(1).max(1);
        total_words += word_count as usize;
        candidates.insert(
            id,
            SegmentCandidate {
                index_node_id: row.try_get("index_node_id").unwrap_or_default(),
                content: row.try_get("content").unwrap_or_default(),
                word_count,
            },
        );
    }

    let average_length = (total_words as f64 / candidates.len() as f64).max(1.0);
    let k1 = 1.5f64;
    let b = 0.75f64;
    let total_documents = total_segments as f64;

    let mut raw_scores: Vec<(Uuid, f64)> = Vec::new();
    let mut maximum_raw = 1.0f64;
    for (segment_id, term_map) in &segment_term_frequencies {
        let Some(candidate) = candidates.get(segment_id) else {
            continue;
        };
        let document_length = candidate.word_count.max(1) as f64;
        let mut score = 0.0f64;
        for (term, term_frequency) in term_map {
            let frequency = *document_frequency.get(term).unwrap_or(&1) as f64;
            let idf = (((total_documents - frequency + 0.5) / (frequency + 0.5)) + 1.0).ln();
            let tf = *term_frequency as f64;
            let numerator = tf * (k1 + 1.0);
            let denominator = tf + k1 * (1.0 - b + b * (document_length / average_length));
            score += idf * (numerator / denominator);
        }
        if score > maximum_raw {
            maximum_raw = score;
        }
        raw_scores.push((*segment_id, score));
    }

    raw_scores.sort_by(|left, right| right.1.total_cmp(&left.1));
    let mut results = Vec::new();
    for (segment_id, raw_score) in raw_scores {
        let normalized = (raw_score / (maximum_raw + 0.25) * 1.15).min(1.0);
        if score_threshold.is_some_and(|threshold| normalized < threshold) {
            continue;
        }
        if let Some(candidate) = candidates.get(&segment_id) {
            results.push(RawHit {
                segment_id,
                index_node_id: candidate.index_node_id.clone(),
                content: candidate.content.clone(),
                score: (normalized * 1_000_000.0).round() / 1_000_000.0,
            });
            if results.len() >= top_k.max(1) {
                break;
            }
        }
    }
    Ok(results)
}

pub fn rerank_by_weights(
    vector_hits: &[RawHit],
    keyword_hits: &[RawHit],
    vector_weight: f64,
    keyword_weight: f64,
    top_k: usize,
    score_threshold: Option<f64>,
) -> Vec<RawHit> {
    let total = vector_weight + keyword_weight;
    let (normalized_vector_weight, normalized_keyword_weight) = if total <= 0.0 {
        (0.7, 0.3)
    } else {
        (vector_weight / total, keyword_weight / total)
    };

    let mut merged: BTreeMap<String, (RawHit, f64, f64)> = BTreeMap::new();
    for hit in vector_hits {
        let entry = merged
            .entry(hit.index_node_id.clone())
            .or_insert_with(|| (hit.clone(), 0.0, 0.0));
        if hit.score > entry.1 {
            entry.1 = hit.score;
        }
    }
    for hit in keyword_hits {
        let entry = merged
            .entry(hit.index_node_id.clone())
            .or_insert_with(|| (hit.clone(), 0.0, 0.0));
        if hit.score > entry.2 {
            entry.2 = hit.score;
        }
    }

    let mut ranked: Vec<RawHit> = merged
        .into_values()
        .filter_map(|(mut hit, vector_score, keyword_score)| {
            let combined =
                normalized_vector_weight * vector_score + normalized_keyword_weight * keyword_score;
            if score_threshold.is_some_and(|threshold| combined < threshold) {
                return None;
            }
            hit.score = (combined * 1_000_000.0).round() / 1_000_000.0;
            Some(hit)
        })
        .collect();
    ranked.sort_by(|left, right| right.score.total_cmp(&left.score));
    ranked.truncate(top_k.max(1));
    ranked
}

pub async fn rerank_by_remote_model(
    http_client: &reqwest::Client,
    base_url: &str,
    api_key: &str,
    model: &str,
    query: &str,
    candidates: &[RawHit],
    top_k: usize,
    score_threshold: Option<f64>,
    timeout_seconds: u64,
) -> Result<Vec<RawHit>, String> {
    if candidates.is_empty() {
        return Ok(Vec::new());
    }
    let mut deduped = Vec::new();
    let mut seen_nodes = HashSet::new();
    for hit in candidates {
        if seen_nodes.insert(hit.index_node_id.clone()) {
            deduped.push(hit.clone());
        }
    }
    let trimmed_base = base_url.trim().trim_end_matches('/');
    let endpoint = if trimmed_base.ends_with("/rerank") {
        trimmed_base.to_string()
    } else {
        format!("{trimmed_base}/rerank")
    };
    let documents: Vec<String> = deduped.iter().map(|hit| hit.content.clone()).collect();
    let mut request = http_client
        .post(&endpoint)
        .timeout(Duration::from_secs(timeout_seconds.max(5)))
        .json(&json!({
            "model": model,
            "query": query,
            "documents": documents,
            "top_n": deduped.len().min(top_k.max(1))
        }));
    if !api_key.trim().is_empty() {
        request = request.header("Authorization", format!("Bearer {}", api_key.trim()));
    }
    let response = request
        .send()
        .await
        .map_err(|error| format!("请求 Rerank 模型接口失败：{error}"))?;
    if !response.status().is_success() {
        let status = response.status();
        let text = response.text().await.unwrap_or_default();
        return Err(format!(
            "Rerank 接口返回异常（HTTP {}）：{}",
            status.as_u16(),
            text.chars().take(300).collect::<String>()
        ));
    }
    let body: Value = response
        .json()
        .await
        .map_err(|error| format!("解析 Rerank 响应失败：{error}"))?;
    let raw_results = body
        .get("results")
        .or_else(|| body.get("data"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut ranked = Vec::new();
    for item in raw_results {
        let Some(index) = item
            .get("index")
            .and_then(Value::as_u64)
            .map(|value| value as usize)
        else {
            continue;
        };
        let Some(base_hit) = deduped.get(index) else {
            continue;
        };
        let score = item
            .get("relevance_score")
            .or_else(|| item.get("score"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if score_threshold.is_some_and(|threshold| score < threshold) {
            continue;
        }
        let mut updated = base_hit.clone();
        updated.score = (score * 1_000_000.0).round() / 1_000_000.0;
        ranked.push(updated);
    }
    ranked.sort_by(|left, right| right.score.total_cmp(&left.score));
    ranked.truncate(top_k.max(1));
    Ok(ranked)
}

pub struct DatasetRetrievalContext {
    pub id: Uuid,
    pub name: String,
    pub provider: String,
    pub indexing_technique: String,
    pub embedding_provider: String,
    pub embedding_model: String,
    pub retrieval_model: Value,
    pub built_in_field_enabled: bool,
}

pub async fn retrieve_dataset_from_pg(
    pool: &PgPool,
    http_client: &reqwest::Client,
    host_url: &str,
    dataset: &DatasetRetrievalContext,
    runtime_config: &RuntimeGlobalConfig,
    query: &str,
    retrieval_model_override: Option<&Value>,
    metadata_conditions: Option<&Value>,
    source: &str,
    user_id: Option<i64>,
    record_query_log: bool,
    increment_hit_count: bool,
) -> Result<Vec<Value>, String> {
    let started = Instant::now();
    let cleaned_query = query.trim();
    if cleaned_query.is_empty() {
        return Err("检索查询词不能为空。".to_string());
    }

    let mut effective_model =
        normalized_retrieval_model(&dataset.indexing_technique, &dataset.retrieval_model);
    if let Some(override_object) = retrieval_model_override.and_then(Value::as_object)
        && let Some(target_map) = effective_model.as_object_mut()
    {
        for (key, value) in override_object {
            if !value.is_null() {
                target_map.insert(key.clone(), value.clone());
            }
        }
    }

    let top_k = effective_model
        .get("top_k")
        .and_then(Value::as_u64)
        .unwrap_or(4)
        .clamp(1, 50) as usize;
    let threshold_enabled = effective_model
        .get("score_threshold_enabled")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let score_threshold = if threshold_enabled {
        Some(
            effective_model
                .get("score_threshold")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
        )
    } else {
        None
    };

    let records = if dataset.provider == "external" {
        retrieve_external_dataset(
            pool,
            http_client,
            host_url,
            dataset.id,
            &dataset.name,
            cleaned_query,
            top_k,
            score_threshold,
            metadata_conditions,
            &runtime_config.web_crawler.allowed_hosts,
        )
        .await?
    } else {
        let document_ids_filter = filter_document_ids_by_metadata(
            pool,
            dataset.id,
            dataset.built_in_field_enabled,
            metadata_conditions,
        )
        .await?;

        if document_ids_filter.as_ref().is_some_and(|ids| ids.is_empty()) {
            Vec::new()
        } else {
            let mut search_method = effective_model
                .get("search_method")
                .and_then(Value::as_str)
                .unwrap_or("hybrid_search")
                .to_string();
            if dataset.indexing_technique == "economy" {
                search_method = "keyword_search".to_string();
            }

            let reranking_enable = effective_model
                .get("reranking_enable")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let reranking_mode = effective_model
                .get("reranking_mode")
                .and_then(Value::as_str)
                .unwrap_or("weighted_score");
            let rerank_provider_id = effective_model
                .pointer("/reranking_model/reranking_provider_name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let rerank_model_name = effective_model
                .pointer("/reranking_model/reranking_model_name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let will_use_remote_rerank = reranking_enable
                && !rerank_provider_id.is_empty()
                && (search_method != "hybrid_search" || reranking_mode == "reranking_model");

            let candidate_k = if search_method == "hybrid_search" || will_use_remote_rerank {
                (top_k * 3).max(12)
            } else {
                top_k
            };
            let pre_search_threshold =
                if search_method == "hybrid_search" || will_use_remote_rerank {
                    None
                } else {
                    score_threshold
                };

            let mut vector_hits = Vec::new();
            if matches!(search_method.as_str(), "semantic_search" | "hybrid_search") {
                let (provider_config, chosen_model) = runtime_config
                    .resolve_embedding_provider(
                        &dataset.embedding_provider,
                        &dataset.embedding_model,
                    )?;
                let vectors = embed_texts_with_cache(
                    pool,
                    http_client,
                    &provider_config,
                    &chosen_model,
                    &[cleaned_query.to_string()],
                )
                .await?;
                let query_vector = vectors
                    .first()
                    .ok_or_else(|| "未能生成查询语句向量。".to_string())?;
                let vector_store = VectorStore::from_config(&runtime_config.vector_store)?;
                let raw_vector_hits = vector_store
                    .search_by_vector(
                        pool,
                        http_client,
                        dataset.id,
                        query_vector,
                        candidate_k,
                        pre_search_threshold,
                        document_ids_filter.as_deref(),
                    )
                    .await?;
                vector_hits = raw_vector_hits
                    .into_iter()
                    .map(|hit| RawHit {
                        index_node_id: hit.index_node_id,
                        segment_id: hit.segment_id,
                        content: hit.content,
                        score: hit.score,
                    })
                    .collect();
            }

            let keyword_hits = if matches!(
                search_method.as_str(),
                "full_text_search" | "keyword_search" | "hybrid_search"
            ) {
                search_by_bm25_pg(
                    pool,
                    dataset.id,
                    cleaned_query,
                    candidate_k,
                    pre_search_threshold,
                    document_ids_filter.as_deref(),
                )
                .await?
            } else {
                Vec::new()
            };

            let final_raw_hits = if search_method == "hybrid_search" {
                if will_use_remote_rerank {
                    let mut combined = vector_hits;
                    combined.extend(keyword_hits);
                    let (rerank_provider, chosen_rerank_model) = runtime_config
                        .resolve_rerank_provider(rerank_provider_id, rerank_model_name)?;
                    rerank_by_remote_model(
                        http_client,
                        &rerank_provider.base_url,
                        &rerank_provider.api_key,
                        &chosen_rerank_model,
                        cleaned_query,
                        &combined,
                        top_k * 2,
                        score_threshold,
                        rerank_provider.timeout_seconds,
                    )
                    .await?
                } else {
                    let vector_weight = effective_model
                        .pointer("/weights/vector_weight")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.7);
                    let keyword_weight = effective_model
                        .pointer("/weights/keyword_weight")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.3);
                    rerank_by_weights(
                        &vector_hits,
                        &keyword_hits,
                        vector_weight,
                        keyword_weight,
                        top_k * 2,
                        score_threshold,
                    )
                }
            } else {
                let single_hits = if search_method == "semantic_search" {
                    vector_hits
                } else {
                    keyword_hits
                };
                if will_use_remote_rerank && !single_hits.is_empty() {
                    let (rerank_provider, chosen_rerank_model) = runtime_config
                        .resolve_rerank_provider(rerank_provider_id, rerank_model_name)?;
                    rerank_by_remote_model(
                        http_client,
                        &rerank_provider.base_url,
                        &rerank_provider.api_key,
                        &chosen_rerank_model,
                        cleaned_query,
                        &single_hits,
                        top_k * 2,
                        score_threshold,
                        rerank_provider.timeout_seconds,
                    )
                    .await?
                } else {
                    single_hits
                }
            };

            hydrate_and_aggregate_hits(pool, dataset, &final_raw_hits, top_k, increment_hit_count)
                .await?
        }
    };

    if record_query_log {
        let latency_ms = started.elapsed().as_millis() as i32;
        let params = json!({
            "search_method": effective_model.get("search_method"),
            "top_k": top_k,
            "score_threshold_enabled": threshold_enabled,
            "score_threshold": score_threshold
        });
        let _ = sqlx::query(
            "INSERT INTO public.knowledge_query_log
             (id, dataset_id, content, source, retrieval_params, hit_count, latency_ms, created_by_id, created_at)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, NOW())",
        )
        .bind(Uuid::now_v7())
        .bind(dataset.id)
        .bind(cleaned_query)
        .bind(source)
        .bind(&params)
        .bind(records.len() as i32)
        .bind(latency_ms)
        .bind(user_id)
        .execute(pool)
        .await;
    }

    Ok(records)
}

async fn hydrate_and_aggregate_hits(
    pool: &PgPool,
    dataset: &DatasetRetrievalContext,
    raw_hits: &[RawHit],
    top_k: usize,
    increment_hit_count: bool,
) -> Result<Vec<Value>, String> {
    if raw_hits.is_empty() {
        return Ok(Vec::new());
    }
    let node_ids: Vec<String> = raw_hits
        .iter()
        .filter(|hit| !hit.index_node_id.is_empty())
        .map(|hit| hit.index_node_id.clone())
        .collect();

    struct ChildRow {
        id: Uuid,
        segment_id: Uuid,
        position: i32,
        content: String,
    }

    let mut child_by_node: HashMap<String, ChildRow> = HashMap::new();
    if !node_ids.is_empty() {
        let child_rows = sqlx::query(
            "SELECT c.id, c.segment_id, c.position, c.content, c.index_node_id
             FROM public.knowledge_child_chunk c
             JOIN public.knowledge_segment s ON s.id = c.segment_id
             JOIN public.knowledge_document d ON d.id = c.document_id
             WHERE c.dataset_id = $1
               AND c.index_node_id = ANY($2)
               AND s.enabled = true AND d.enabled = true AND d.archived = false",
        )
        .bind(dataset.id)
        .bind(&node_ids)
        .fetch_all(pool)
        .await
        .map_err(|error| format!("查询命中的子分段失败：{error}"))?;
        for row in child_rows {
            let node_id: String = row.try_get("index_node_id").unwrap_or_default();
            child_by_node.insert(
                node_id,
                ChildRow {
                    id: row.try_get("id").map_err(|error| error.to_string())?,
                    segment_id: row
                        .try_get("segment_id")
                        .map_err(|error| error.to_string())?,
                    position: row.try_get("position").unwrap_or(1),
                    content: row.try_get("content").unwrap_or_default(),
                },
            );
        }
    }

    let mut needed_segments: HashSet<Uuid> = HashSet::new();
    for hit in raw_hits {
        if let Some(child) = child_by_node.get(&hit.index_node_id) {
            needed_segments.insert(child.segment_id);
        } else {
            needed_segments.insert(hit.segment_id);
        }
    }
    let segment_id_list: Vec<Uuid> = needed_segments.into_iter().collect();
    let segment_rows = sqlx::query(
        "SELECT s.id, s.document_id, s.position, s.content, s.answer, s.keywords,
                s.word_count, s.hit_count, d.name AS document_name, d.doc_metadata
         FROM public.knowledge_segment s
         JOIN public.knowledge_document d ON d.id = s.document_id
         WHERE s.id = ANY($1) AND s.dataset_id = $2
           AND s.enabled = true AND d.enabled = true AND d.archived = false",
    )
    .bind(&segment_id_list)
    .bind(dataset.id)
    .fetch_all(pool)
    .await
    .map_err(|error| format!("查询命中分段详情失败：{error}"))?;

    struct SegmentDetail {
        id: Uuid,
        document_id: Uuid,
        document_name: String,
        position: i32,
        content: String,
        answer: String,
        keywords: Value,
        word_count: i32,
        hit_count: i32,
        doc_metadata: Value,
    }

    let mut segments_by_id = HashMap::new();
    for row in segment_rows {
        let id: Uuid = row.try_get("id").map_err(|error| error.to_string())?;
        segments_by_id.insert(
            id,
            SegmentDetail {
                id,
                document_id: row
                    .try_get("document_id")
                    .map_err(|error| error.to_string())?,
                document_name: row.try_get("document_name").unwrap_or_default(),
                position: row.try_get("position").unwrap_or(1),
                content: row.try_get("content").unwrap_or_default(),
                answer: row.try_get("answer").unwrap_or_default(),
                keywords: row.try_get("keywords").unwrap_or_else(|_| json!([])),
                word_count: row.try_get("word_count").unwrap_or(0),
                hit_count: row.try_get("hit_count").unwrap_or(0),
                doc_metadata: row.try_get("doc_metadata").unwrap_or_else(|_| json!({})),
            },
        );
    }

    struct Bucket {
        segment_id: Uuid,
        score: f64,
        child_chunks: Vec<Value>,
    }

    let mut aggregated: HashMap<Uuid, Bucket> = HashMap::new();
    for hit in raw_hits {
        if let Some(child) = child_by_node.get(&hit.index_node_id) {
            if !segments_by_id.contains_key(&child.segment_id) {
                continue;
            }
            let bucket = aggregated
                .entry(child.segment_id)
                .or_insert_with(|| Bucket {
                    segment_id: child.segment_id,
                    score: hit.score,
                    child_chunks: Vec::new(),
                });
            if hit.score > bucket.score {
                bucket.score = hit.score;
            }
            bucket.child_chunks.push(json!({
                "id": child.id.to_string(),
                "position": child.position,
                "content": child.content,
                "score": hit.score
            }));
        } else if segments_by_id.contains_key(&hit.segment_id) {
            let bucket = aggregated
                .entry(hit.segment_id)
                .or_insert_with(|| Bucket {
                    segment_id: hit.segment_id,
                    score: hit.score,
                    child_chunks: Vec::new(),
                });
            if hit.score > bucket.score {
                bucket.score = hit.score;
            }
        }
    }

    let mut buckets: Vec<Bucket> = aggregated.into_values().collect();
    buckets.sort_by(|left, right| right.score.total_cmp(&left.score));
    buckets.truncate(top_k.max(1));

    if increment_hit_count && !buckets.is_empty() {
        let hit_ids: Vec<Uuid> = buckets.iter().map(|bucket| bucket.segment_id).collect();
        let _ = sqlx::query(
            "UPDATE public.knowledge_segment SET hit_count = hit_count + 1 WHERE id = ANY($1)",
        )
        .bind(&hit_ids)
        .execute(pool)
        .await;
    }

    let mut records = Vec::with_capacity(buckets.len());
    for mut bucket in buckets {
        let Some(segment) = segments_by_id.get(&bucket.segment_id) else {
            continue;
        };
        bucket.child_chunks.sort_by(|left, right| {
            let left_score = left.get("score").and_then(Value::as_f64).unwrap_or(0.0);
            let right_score = right.get("score").and_then(Value::as_f64).unwrap_or(0.0);
            right_score.total_cmp(&left_score)
        });
        records.push(json!({
            "dataset_id": dataset.id.to_string(),
            "dataset_name": dataset.name,
            "document_id": segment.document_id.to_string(),
            "document_name": segment.document_name,
            "segment_id": segment.id.to_string(),
            "position": segment.position,
            "content": segment.content,
            "answer": segment.answer,
            "score": bucket.score,
            "keywords": segment.keywords,
            "word_count": segment.word_count,
            "hit_count": segment.hit_count + if increment_hit_count { 1 } else { 0 },
            "child_chunks": bucket.child_chunks,
            "metadata": segment.doc_metadata
        }));
    }
    Ok(records)
}

pub fn format_records_for_prompt(records: &[Value]) -> String {
    if records.is_empty() {
        return String::new();
    }
    let mut lines = vec![
        "以下是来自 TaskNexus 知识库的参考片段（回答时请优先基于这些事实并注明来源编号）："
            .to_string(),
    ];
    for (index, record) in records.iter().enumerate() {
        let dataset_name = record
            .get("dataset_name")
            .and_then(Value::as_str)
            .unwrap_or("");
        let document_name = record
            .get("document_name")
            .and_then(Value::as_str)
            .unwrap_or("");
        let score = record.get("score").and_then(Value::as_f64).unwrap_or(0.0);
        let content = record
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let answer = record
            .get("answer")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let body = if answer.is_empty() {
            content.to_string()
        } else {
            format!("问：{content}\n答：{answer}")
        };
        lines.push(format!(
            "[{}] 《{dataset_name} / {document_name}》（相关度 {score:.2}）\n{body}",
            index + 1
        ));
    }
    lines.join("\n\n")
}
