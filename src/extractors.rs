use std::io::{Cursor, Read};
use std::path::Path;
use std::time::Duration;

use calamine::{Data, Reader, Xlsx};
use encoding_rs::{GB18030, UTF_16BE, UTF_16LE, WINDOWS_1252};
use lopdf::{Document as PdfDocument, Object as PdfObject};
use quick_xml::Reader as XmlReader;
use quick_xml::events::Event as XmlEvent;
use regex::Regex;
use serde_json::{Value, json};
use url::Url;
use zip::ZipArchive;

use crate::config::WebCrawlerRuntimeConfig;
use crate::indexing::CallerForwardHeaders;
use crate::security::fetch_get_with_ssrf_guard;

pub const SUPPORTED_FILE_EXTENSIONS: &[&str] = &[
    ".txt", ".md", ".markdown", ".mdx", ".pdf", ".docx", ".csv", ".xlsx", ".html", ".htm",
    ".json", ".yaml", ".yml", ".tsv", ".xml", ".log", ".ini", ".cfg", ".toml", ".py", ".ts",
    ".tsx", ".js", ".jsx", ".rs", ".go", ".java", ".cs", ".cpp", ".c", ".h", ".sql", ".sh",
];

#[derive(Debug, Clone)]
pub struct ExtractedContent {
    pub title: Option<String>,
    pub texts: Vec<String>,
    pub qa_pairs: Vec<(String, String)>,
    pub source_meta: Value,
}

pub fn decode_text_bytes(raw_bytes: &[u8]) -> String {
    if raw_bytes.starts_with(&[0xef, 0xbb, 0xbf])
        && let Ok(text) = std::str::from_utf8(&raw_bytes[3..])
    {
        return text.to_string();
    }
    if let Ok(text) = std::str::from_utf8(raw_bytes) {
        return text.to_string();
    }
    if raw_bytes.starts_with(&[0xff, 0xfe]) {
        let (decoded, _, had_errors) = UTF_16LE.decode(&raw_bytes[2..]);
        if !had_errors {
            return decoded.into_owned();
        }
    }
    if raw_bytes.starts_with(&[0xfe, 0xff]) {
        let (decoded, _, had_errors) = UTF_16BE.decode(&raw_bytes[2..]);
        if !had_errors {
            return decoded.into_owned();
        }
    }
    if let Some(decoded) = GB18030.decode_without_bom_handling_and_without_replacement(raw_bytes) {
        return decoded.into_owned();
    }
    let (decoded, _, _) = WINDOWS_1252.decode(raw_bytes);
    decoded.into_owned()
}

pub fn clean_text(text: &str, process_rule: Option<&Value>) -> String {
    let mut cleaned = text.replace("<|", "<").replace("|>", ">");
    cleaned.retain(|character| {
        !matches!(
            character,
            '\u{0000}'..='\u{0008}'
                | '\u{000b}'
                | '\u{000c}'
                | '\u{000e}'..='\u{001f}'
                | '\u{007f}'
                | '\u{fffe}'
        )
    });
    cleaned = cleaned.replace("\r\n", "\n").replace('\r', "\n");

    let pre_rules = process_rule
        .and_then(|rule| rule.get("rules").or(Some(rule)))
        .and_then(|rules| rules.get("pre_processing_rules"))
        .and_then(Value::as_array);

    if let Some(rules_list) = pre_rules {
        for rule in rules_list {
            let enabled = rule.get("enabled").and_then(Value::as_bool).unwrap_or(false);
            if !enabled {
                continue;
            }
            let rule_id = rule.get("id").and_then(Value::as_str).unwrap_or("");
            if rule_id == "remove_extra_spaces" {
                let multi_newline = Regex::new(r"\n{3,}").unwrap();
                cleaned = multi_newline.replace_all(&cleaned, "\n\n").into_owned();
                let multi_space =
                    Regex::new(r"[\t\x0c\x20\u{00a0}\u{1680}\u{2000}-\u{200a}\u{202f}\u{205f}\u{3000}]{2,}")
                        .unwrap();
                cleaned = multi_space.replace_all(&cleaned, " ").into_owned();
            } else if rule_id == "remove_urls_emails" {
                let markdown_image_regex = Regex::new(r"!\[([^\]]*)\]\((https?://[^)]+)\)").unwrap();
                let markdown_link_regex = Regex::new(r"\[([^\]]*)\]\((https?://[^)]+)\)").unwrap();
                let email_regex =
                    Regex::new(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+").unwrap();
                let url_regex = Regex::new(r"https?://\S+").unwrap();

                let mut placeholders: Vec<(bool, String, String)> = Vec::new();
                cleaned = markdown_image_regex
                    .replace_all(&cleaned, |captures: &regex::Captures<'_>| {
                        let placeholder_index = placeholders.len();
                        placeholders.push((
                            true,
                            captures[1].to_string(),
                            captures[2].to_string(),
                        ));
                        format!("__KB_MD_PLACEHOLDER_{placeholder_index}__")
                    })
                    .into_owned();
                cleaned = markdown_link_regex
                    .replace_all(&cleaned, |captures: &regex::Captures<'_>| {
                        let placeholder_index = placeholders.len();
                        placeholders.push((
                            false,
                            captures[1].to_string(),
                            captures[2].to_string(),
                        ));
                        format!("__KB_MD_PLACEHOLDER_{placeholder_index}__")
                    })
                    .into_owned();
                cleaned = email_regex.replace_all(&cleaned, "").into_owned();
                cleaned = url_regex.replace_all(&cleaned, "").into_owned();
                for (placeholder_index, (is_image, label, url)) in
                    placeholders.into_iter().enumerate()
                {
                    let token = format!("__KB_MD_PLACEHOLDER_{placeholder_index}__");
                    let restored = if is_image {
                        format!("![{label}]({url})")
                    } else {
                        format!("[{label}]({url})")
                    };
                    cleaned = cleaned.replace(&token, &restored);
                }
            }
        }
    }

    cleaned.trim().to_string()
}

fn extract_pdf_page_fallback(document: &PdfDocument, page_id: lopdf::ObjectId) -> String {
    let content_data = document.get_page_content(page_id);
    if content_data.is_empty() {
        return String::new();
    }
    let Ok(content) = lopdf::content::Content::decode(&content_data) else {
        return String::new();
    };
    let mut parts = Vec::new();
    for operation in content.operations {
        match operation.operator.as_str() {
            "Tj" | "'" | "\"" => {
                for operand in operation.operands {
                    if let PdfObject::String(bytes, _) = operand {
                        let text = decode_text_bytes(&bytes);
                        if !text.trim().is_empty() {
                            parts.push(text);
                        }
                    }
                }
            }
            "TJ" => {
                for operand in operation.operands {
                    if let PdfObject::Array(items) = operand {
                        let mut line = String::new();
                        for item in items {
                            if let PdfObject::String(bytes, _) = item {
                                line.push_str(&decode_text_bytes(&bytes));
                            }
                        }
                        if !line.trim().is_empty() {
                            parts.push(line);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    parts.join("\n")
}

pub fn extract_pdf_bytes(raw_bytes: &[u8]) -> Result<Vec<String>, String> {
    let document = PdfDocument::load_mem(raw_bytes)
        .map_err(|error| format!("解析 PDF 文件失败：{error}"))?;
    let pages = document.get_pages();
    let mut extracted_pages = Vec::new();
    for (&page_number, &page_id) in &pages {
        let primary = document
            .extract_text(&[page_number])
            .unwrap_or_default();
        let trimmed_primary = primary.trim();
        if !trimmed_primary.is_empty() {
            extracted_pages.push(trimmed_primary.to_string());
        } else {
            let fallback = extract_pdf_page_fallback(&document, page_id);
            let trimmed_fallback = fallback.trim();
            if !trimmed_fallback.is_empty() {
                extracted_pages.push(trimmed_fallback.to_string());
            }
        }
    }
    Ok(extracted_pages)
}

fn xml_local_name(raw_name: &[u8]) -> String {
    let text = String::from_utf8_lossy(raw_name);
    text.rsplit(':').next().unwrap_or(&text).to_string()
}

pub fn extract_docx_bytes(raw_bytes: &[u8]) -> Result<Vec<String>, String> {
    let cursor = Cursor::new(raw_bytes);
    let mut archive =
        ZipArchive::new(cursor).map_err(|error| format!("打开 DOCX 压缩包失败：{error}"))?;
    let mut xml_bytes = Vec::new();
    {
        let mut entry = archive
            .by_name("word/document.xml")
            .map_err(|error| format!("DOCX 缺少 word/document.xml：{error}"))?;
        entry
            .read_to_end(&mut xml_bytes)
            .map_err(|error| format!("读取 DOCX 正文失败：{error}"))?;
    }
    let xml_content = decode_text_bytes(&xml_bytes);
    let mut reader = XmlReader::from_str(&xml_content);
    reader.config_mut().trim_text(false);

    let mut blocks: Vec<String> = Vec::new();
    let mut in_body = false;
    let mut in_table = false;
    let mut in_cell = false;
    let mut in_paragraph = false;
    let mut in_text = false;
    let mut current_paragraph = String::new();
    let mut current_cell_paragraphs: Vec<String> = Vec::new();
    let mut current_row_cells: Vec<String> = Vec::new();
    let mut current_table_rows: Vec<Vec<String>> = Vec::new();

    loop {
        match reader.read_event() {
            Ok(XmlEvent::Start(element)) => {
                let local = xml_local_name(element.name().as_ref());
                match local.as_str() {
                    "body" => in_body = true,
                    "tbl" if in_body => {
                        in_table = true;
                        current_table_rows.clear();
                    }
                    "tr" if in_table => {
                        current_row_cells.clear();
                    }
                    "tc" if in_table => {
                        in_cell = true;
                        current_cell_paragraphs.clear();
                    }
                    "p" if in_body => {
                        in_paragraph = true;
                        current_paragraph.clear();
                    }
                    "t" if in_paragraph => {
                        in_text = true;
                    }
                    "tab" if in_paragraph => {
                        current_paragraph.push('\t');
                    }
                    "br" if in_paragraph => {
                        current_paragraph.push('\n');
                    }
                    _ => {}
                }
            }
            Ok(XmlEvent::Empty(element)) => {
                if in_paragraph {
                    let local = xml_local_name(element.name().as_ref());
                    if local == "tab" {
                        current_paragraph.push('\t');
                    } else if local == "br" {
                        current_paragraph.push('\n');
                    }
                }
            }
            Ok(XmlEvent::Text(text_event)) => {
                if in_text {
                    let decoded = text_event
                        .decode()
                        .map_err(|error| format!("解码 DOCX 文本失败：{error}"))?;
                    let unescaped = decode_xml_entities(&decoded);
                    current_paragraph.push_str(&unescaped);
                }
            }
            Ok(XmlEvent::GeneralRef(reference_event)) => {
                if in_text {
                    let decoded = reference_event
                        .decode()
                        .map_err(|error| format!("解码 DOCX 实体引用失败：{error}"))?;
                    let wrapped = format!("&{decoded};");
                    let unescaped = decode_xml_entities(&wrapped);
                    current_paragraph.push_str(&unescaped);
                }
            }
            Ok(XmlEvent::CData(cdata_event)) => {
                if in_text {
                    let decoded = cdata_event
                        .decode()
                        .map_err(|error| format!("解码 DOCX CDATA 失败：{error}"))?;
                    current_paragraph.push_str(&decoded);
                }
            }
            Ok(XmlEvent::End(element)) => {
                let local = xml_local_name(element.name().as_ref());
                match local.as_str() {
                    "t" => in_text = false,
                    "p" if in_paragraph => {
                        in_paragraph = false;
                        let trimmed = current_paragraph.trim().to_string();
                        current_paragraph.clear();
                        if !trimmed.is_empty() {
                            if in_cell {
                                current_cell_paragraphs.push(trimmed);
                            } else {
                                blocks.push(trimmed);
                            }
                        }
                    }
                    "tc" if in_cell => {
                        in_cell = false;
                        let cell_text = current_cell_paragraphs
                            .join(" ")
                            .replace('\n', " ")
                            .trim()
                            .to_string();
                        current_row_cells.push(cell_text);
                        current_cell_paragraphs.clear();
                    }
                    "tr" if in_table => {
                        if current_row_cells.iter().any(|cell| !cell.is_empty()) {
                            current_table_rows.push(std::mem::take(&mut current_row_cells));
                        } else {
                            current_row_cells.clear();
                        }
                    }
                    "tbl" if in_table => {
                        in_table = false;
                        if !current_table_rows.is_empty() {
                            let header = &current_table_rows[0];
                            let column_count = header.len();
                            let mut markdown_lines = vec![
                                format!("| {} |", header.join(" | ")),
                                format!("| {} |", vec!["---"; column_count].join(" | ")),
                            ];
                            for data_row in &current_table_rows[1..] {
                                let mut padded = data_row.clone();
                                while padded.len() < column_count {
                                    padded.push(String::new());
                                }
                                padded.truncate(column_count);
                                markdown_lines.push(format!("| {} |", padded.join(" | ")));
                            }
                            blocks.push(markdown_lines.join("\n"));
                        }
                        current_table_rows.clear();
                    }
                    "body" => in_body = false,
                    _ => {}
                }
            }
            Ok(XmlEvent::Eof) => break,
            Err(error) => return Err(format!("解析 DOCX XML 结构失败：{error}")),
            _ => {}
        }
    }

    if blocks.is_empty() {
        Ok(Vec::new())
    } else {
        Ok(vec![blocks.join("\n\n")])
    }
}

fn format_excel_cell(cell: &Data) -> String {
    match cell {
        Data::Empty => String::new(),
        Data::String(text) => text.trim().to_string(),
        Data::Int(number) => number.to_string(),
        Data::Float(number) => {
            if number.fract() == 0.0 && number.abs() < 1e15 {
                format!("{}", *number as i64)
            } else {
                number.to_string()
            }
        }
        Data::Bool(flag) => flag.to_string(),
        Data::DateTime(date_time) => date_time.to_string(),
        Data::DateTimeIso(text) => text.trim().to_string(),
        Data::DurationIso(text) => text.trim().to_string(),
        Data::Error(cell_error) => format!("{cell_error:?}"),
    }
}

fn is_qa_header_cell(cell: &str) -> bool {
    matches!(cell.trim().to_ascii_lowercase().as_str(), "question" | "q" | "问题")
}

pub fn extract_xlsx_bytes(
    raw_bytes: &[u8],
    doc_form: &str,
) -> Result<(Vec<String>, Vec<(String, String)>), String> {
    let cursor = Cursor::new(raw_bytes);
    let mut workbook: Xlsx<_> =
        Xlsx::new(cursor).map_err(|error| format!("解析 XLSX 文件失败：{error}"))?;
    let sheet_names = workbook.sheet_names();
    let mut texts = Vec::new();
    let mut qa_pairs = Vec::new();

    for sheet_name in sheet_names {
        let range = workbook
            .worksheet_range(&sheet_name)
            .map_err(|error| format!("读取工作表 {sheet_name} 失败：{error}"))?;
        let mut rows: Vec<Vec<String>> = Vec::new();
        for raw_row in range.rows() {
            let cells: Vec<String> = raw_row.iter().map(format_excel_cell).collect();
            if cells.iter().any(|cell| !cell.is_empty()) {
                rows.push(cells);
            }
        }
        if rows.is_empty() {
            continue;
        }
        if doc_form == "qa_model" {
            let start_index = if rows.len() > 1 && is_qa_header_cell(&rows[0][0]) {
                1
            } else {
                0
            };
            for row in &rows[start_index..] {
                if row.len() >= 2 && !row[0].is_empty() {
                    qa_pairs.push((row[0].clone(), row[1].clone()));
                }
            }
            continue;
        }
        let headers: Vec<String> = rows[0]
            .iter()
            .enumerate()
            .map(|(index, cell)| {
                if cell.is_empty() {
                    format!("列{}", index + 1)
                } else {
                    cell.clone()
                }
            })
            .collect();
        for row in &rows[1..] {
            let mut pairs = Vec::new();
            for (index, header) in headers.iter().enumerate() {
                let value = row.get(index).map(String::as_str).unwrap_or("");
                if !value.is_empty() {
                    pairs.push(format!("{header}: {value}"));
                }
            }
            if !pairs.is_empty() {
                texts.push(format!("[{sheet_name}]\n{}", pairs.join("\n")));
            }
        }
    }

    Ok((texts, qa_pairs))
}

pub fn extract_csv_bytes(
    raw_bytes: &[u8],
    doc_form: &str,
) -> Result<(Vec<String>, Vec<(String, String)>), String> {
    let content = decode_text_bytes(raw_bytes);
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .from_reader(content.as_bytes());
    let mut rows: Vec<Vec<String>> = Vec::new();
    for record_result in reader.records() {
        let record = record_result.map_err(|error| format!("解析 CSV 文件失败：{error}"))?;
        let cells: Vec<String> = record.iter().map(|cell| cell.trim().to_string()).collect();
        if cells.iter().any(|cell| !cell.is_empty()) {
            rows.push(cells);
        }
    }
    if rows.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    if doc_form == "qa_model" {
        let mut qa_pairs = Vec::new();
        let start_index = if rows.len() > 1 && is_qa_header_cell(&rows[0][0]) {
            1
        } else {
            0
        };
        for row in &rows[start_index..] {
            if row.len() >= 2 && !row[0].is_empty() {
                qa_pairs.push((row[0].clone(), row[1].clone()));
            }
        }
        return Ok((Vec::new(), qa_pairs));
    }

    let headers: Vec<String> = rows[0]
        .iter()
        .enumerate()
        .map(|(index, cell)| {
            if cell.is_empty() {
                format!("列{}", index + 1)
            } else {
                cell.clone()
            }
        })
        .collect();
    let mut records = Vec::new();
    for row in &rows[1..] {
        let mut pairs = Vec::new();
        for (index, header) in headers.iter().enumerate() {
            let value = row.get(index).map(String::as_str).unwrap_or("");
            if !value.is_empty() {
                pairs.push(format!("{header}: {value}"));
            }
        }
        if !pairs.is_empty() {
            records.push(pairs.join("\n"));
        }
    }
    if records.is_empty() {
        records.push(headers.join(" | "));
    }
    Ok((records, Vec::new()))
}

fn decode_xml_entities(text: &str) -> String {
    let mut output = text
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ");
    let numeric_regex = Regex::new(r"&#(x?[0-9A-Fa-f]+);").unwrap();
    output = numeric_regex
        .replace_all(&output, |captures: &regex::Captures<'_>| {
            let code_text = &captures[1];
            let parsed = if let Some(hex_part) = code_text
                .strip_prefix('x')
                .or_else(|| code_text.strip_prefix('X'))
            {
                u32::from_str_radix(hex_part, 16).ok()
            } else {
                code_text.parse::<u32>().ok()
            };
            parsed
                .and_then(char::from_u32)
                .map(|character| character.to_string())
                .unwrap_or_else(|| captures[0].to_string())
        })
        .into_owned();
    output
}

fn extract_tag_inner(html: &str, tag_name: &str) -> Option<String> {
    let pattern = format!(r"(?is)<{tag_name}\b[^>]*>(.*?)</{tag_name}>");
    let regex = Regex::new(&pattern).ok()?;
    regex
        .captures(html)
        .and_then(|captures| captures.get(1))
        .map(|matched| matched.as_str().to_string())
}

pub fn extract_html_document(raw_html: &str, prefer_main: bool) -> (String, String) {
    let title = extract_tag_inner(raw_html, "title")
        .map(|text| decode_xml_entities(text.trim()))
        .unwrap_or_default();

    let mut working = if prefer_main {
        extract_tag_inner(raw_html, "main")
            .or_else(|| extract_tag_inner(raw_html, "article"))
            .or_else(|| extract_tag_inner(raw_html, "body"))
            .unwrap_or_else(|| raw_html.to_string())
    } else {
        raw_html.to_string()
    };

    for stripped_tag in ["script", "style", "noscript", "nav", "footer", "aside", "svg"] {
        let pattern = format!(r"(?is)<{stripped_tag}\b[^>]*>.*?</{stripped_tag}>");
        let regex = Regex::new(&pattern).unwrap();
        working = regex.replace_all(&working, "\n").into_owned();
    }

    let comment_regex = Regex::new(r"(?s)<!--.*?-->").unwrap();
    working = comment_regex.replace_all(&working, "").into_owned();

    let block_break_regex =
        Regex::new(r"(?i)</?(?:br|p|div|li|tr|h[1-6]|section|article|blockquote|pre|hr)\b[^>]*>")
            .unwrap();
    working = block_break_regex.replace_all(&working, "\n").into_owned();

    let tag_regex = Regex::new(r"<[^>]+>").unwrap();
    working = tag_regex.replace_all(&working, "").into_owned();
    working = decode_xml_entities(&working);

    let lines: Vec<&str> = working
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    (title, lines.join("\n"))
}

pub fn extract_from_file_bytes(
    extension: &str,
    raw_bytes: &[u8],
    doc_form: &str,
) -> Result<ExtractedContent, String> {
    let normalized_extension = extension.trim().to_ascii_lowercase();
    if !SUPPORTED_FILE_EXTENSIONS.contains(&normalized_extension.as_str()) {
        return Err(format!("不支持的文件格式：{normalized_extension}。"));
    }

    let (texts, qa_pairs) = match normalized_extension.as_str() {
        ".pdf" => (extract_pdf_bytes(raw_bytes)?, Vec::new()),
        ".docx" => (extract_docx_bytes(raw_bytes)?, Vec::new()),
        ".xlsx" => extract_xlsx_bytes(raw_bytes, doc_form)?,
        ".csv" => extract_csv_bytes(raw_bytes, doc_form)?,
        ".html" | ".htm" => {
            let decoded = decode_text_bytes(raw_bytes);
            let (_, body) = extract_html_document(&decoded, false);
            let items = if body.is_empty() {
                Vec::new()
            } else {
                vec![body]
            };
            (items, Vec::new())
        }
        _ => {
            let decoded = decode_text_bytes(raw_bytes);
            let items = if decoded.trim().is_empty() {
                Vec::new()
            } else {
                vec![decoded]
            };
            (items, Vec::new())
        }
    };

    Ok(ExtractedContent {
        title: None,
        texts,
        qa_pairs,
        source_meta: json!({}),
    })
}

pub fn extract_from_file(file_path: &Path, doc_form: &str) -> Result<ExtractedContent, String> {
    let extension = file_path
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| format!(".{}", value.to_ascii_lowercase()))
        .unwrap_or_default();
    let raw_bytes =
        std::fs::read(file_path).map_err(|error| format!("读取知识库文件失败：{error}"))?;
    extract_from_file_bytes(&extension, &raw_bytes, doc_form)
}

pub async fn extract_from_web_url(
    raw_url: &str,
    crawler_config: &WebCrawlerRuntimeConfig,
) -> Result<ExtractedContent, String> {
    let fetched = fetch_get_with_ssrf_guard(
        raw_url,
        crawler_config.block_private_networks,
        &crawler_config.allowed_hosts,
        crawler_config.timeout_seconds,
        crawler_config.max_content_bytes,
        "TaskNexusKnowledgeCrawler/1.0",
    )
    .await?;

    let raw_text = decode_text_bytes(&fetched.body);
    let parsed_url = Url::parse(&fetched.final_url).ok();
    let fallback_title = parsed_url
        .as_ref()
        .and_then(|url| url.host_str().map(str::to_string))
        .unwrap_or_else(|| fetched.final_url.clone());

    let (title, body) = if fetched.content_type.contains("text/plain")
        || fetched.content_type.contains("text/markdown")
    {
        let path_title = parsed_url
            .as_ref()
            .and_then(|url| url.path().rsplit('/').find(|part| !part.is_empty()))
            .map(str::to_string)
            .unwrap_or(fallback_title);
        (path_title, raw_text.trim().to_string())
    } else {
        let (parsed_title, stripped) = extract_html_document(&raw_text, true);
        let final_title = if parsed_title.trim().is_empty() {
            fallback_title
        } else {
            parsed_title
        };
        (final_title, stripped)
    };

    if body.trim().is_empty() {
        return Err("网页正文为空，无法建立索引。".to_string());
    }

    Ok(ExtractedContent {
        title: Some(title.chars().take(255).collect()),
        texts: vec![body],
        qa_pairs: Vec::new(),
        source_meta: json!({
            "url": fetched.final_url,
            "content_type": fetched.content_type
        }),
    })
}

pub async fn call_host_plugin_service(
    http_client: &reqwest::Client,
    host_url: &str,
    caller_headers: &CallerForwardHeaders,
    service_name: &str,
    method: &str,
    payload: Value,
) -> Result<Value, String> {
    let trimmed_host = host_url.trim().trim_end_matches('/');
    if trimmed_host.is_empty() {
        return Err(format!("宿主服务网格未配置，无法调用 {service_name}。"));
    }
    let url = format!("{trimmed_host}/_internal/host/services/{service_name}/call");
    let mut request = http_client
        .post(&url)
        .timeout(Duration::from_secs(30))
        .json(&json!({ "method": method, "payload": payload }));
    if let Some(user_id) = &caller_headers.user_id {
        request = request.header("x-tasknexus-user-id", user_id.as_str());
    }
    if let Some(username) = &caller_headers.username {
        request = request.header("x-tasknexus-username", username.as_str());
    }
    if let Some(role) = &caller_headers.role {
        request = request.header("x-tasknexus-role", role.as_str());
    }
    let response = request
        .send()
        .await
        .map_err(|error| format!("调用跨插件服务 {service_name}.{method} 失败：{error}"))?;
    let status = response.status();
    let text = response.text().await.unwrap_or_default();
    if !status.is_success() {
        let parsed: Value = serde_json::from_str(&text).unwrap_or_else(|_| json!({}));
        let detail = parsed
            .get("error")
            .or_else(|| parsed.get("detail"))
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .unwrap_or(&text);
        return Err(format!(
            "跨插件服务 {service_name}.{method} 返回异常（HTTP {}）：{}",
            status.as_u16(),
            detail.chars().take(400).collect::<String>()
        ));
    }
    serde_json::from_str::<Value>(&text)
        .map_err(|error| format!("解析跨插件服务 {service_name}.{method} 响应失败：{error}"))
}

pub async fn extract_from_feishu(
    http_client: &reqwest::Client,
    host_url: &str,
    caller_headers: &CallerForwardHeaders,
    project_id: i32,
    document_url_or_token: &str,
) -> Result<ExtractedContent, String> {
    let trimmed = document_url_or_token.trim();
    if trimmed.is_empty() {
        return Err("飞书文档链接或 Token 不能为空。".to_string());
    }
    let result = call_host_plugin_service(
        http_client,
        host_url,
        caller_headers,
        "feishu.docs",
        "fetch_document_content",
        json!({
            "project_id": project_id,
            "document_url_or_token": trimmed
        }),
    )
    .await?;

    let title = result
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or("飞书文档")
        .to_string();
    let content = result
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if content.is_empty() {
        return Err("飞书文档正文为空，无法建立索引。".to_string());
    }

    Ok(ExtractedContent {
        title: Some(title.chars().take(255).collect()),
        texts: vec![content],
        qa_pairs: Vec::new(),
        source_meta: json!({
            "token": result.get("token").and_then(Value::as_str).unwrap_or(""),
            "obj_type": result.get("obj_type").and_then(Value::as_str).unwrap_or("docx"),
            "url": result.get("url").and_then(Value::as_str).unwrap_or(trimmed)
        }),
    })
}

pub async fn extract_from_gitlab(
    http_client: &reqwest::Client,
    host_url: &str,
    caller_headers: &CallerForwardHeaders,
    project_id: i32,
    repository_id: &Value,
    file_path: &str,
    reference_name: &str,
) -> Result<ExtractedContent, String> {
    let cleaned_path = file_path.trim().trim_start_matches('/');
    if cleaned_path.is_empty() {
        return Err("GitLab 文件路径不能为空。".to_string());
    }
    let result = call_host_plugin_service(
        http_client,
        host_url,
        caller_headers,
        "gitlab.repositories",
        "get_file_content",
        json!({
            "project_id": project_id,
            "repository_id": repository_id,
            "file_path": cleaned_path,
            "ref": reference_name.trim()
        }),
    )
    .await?;

    let content = result
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if content.is_empty() {
        return Err(format!("GitLab 文件 {cleaned_path} 内容为空，无法建立索引。"));
    }
    let title = result
        .get("file_name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| cleaned_path.rsplit('/').next().unwrap_or(cleaned_path))
        .to_string();

    Ok(ExtractedContent {
        title: Some(title.chars().take(255).collect()),
        texts: vec![content],
        qa_pairs: Vec::new(),
        source_meta: json!({
            "repository_id": repository_id,
            "file_path": cleaned_path,
            "ref": result.get("ref").and_then(Value::as_str).unwrap_or(reference_name.trim()),
            "commit_id": result.get("last_commit_id").and_then(Value::as_str).unwrap_or("")
        }),
    })
}
