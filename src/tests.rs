use std::io::{Cursor, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode};
use axum::response::IntoResponse;
use axum::routing::{get, post, put};
use axum::{Json, Router};
use encoding_rs::GB18030;
use lopdf::{Document as PdfDocument, Object as PdfObject, Stream as PdfStream, dictionary};
use serde_json::{Value, json};
use sqlx::postgres::PgPoolOptions;
use tower::ServiceExt;
use uuid::Uuid;
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

use crate::auth::{
    AuthenticatedCaller, decode_header_value, evaluate_action_permission, evaluate_plugin_access,
    parse_access_policy, verify_internal_token,
};
use crate::config::{
    SECRET_KEEP_SENTINEL, SECRET_MASK, VectorStoreRuntimeConfig, WebCrawlerRuntimeConfig,
    build_runtime_global_config, decrypt_secret_map_via_host, serialize_global_config_with_secrets,
    validate_and_split_global_config,
};
use crate::extractors::{
    clean_text, decode_text_bytes, extract_csv_bytes, extract_docx_bytes, extract_from_feishu,
    extract_from_file_bytes, extract_from_gitlab, extract_from_web_url, extract_html_document,
    extract_pdf_bytes, extract_xlsx_bytes,
};
use crate::indexing::CallerForwardHeaders;
use crate::mcp::{
    build_prepare_run_inject_response, build_prepare_run_mcp_response, compact_search_record,
    generate_mcp_lease_credentials, should_use_mcp_mode, stream_mcp_tools_definition,
};
use crate::rag::{
    RawHit, bytes_to_vector, compute_hashed_embedding, cosine_similarity,
    evaluate_metadata_condition, normalize_process_rule, normalized_retrieval_model,
    rerank_by_remote_model, rerank_by_weights, split_into_prepared_segments, split_text_chunks,
    vector_to_bytes,
};
use crate::security::{
    delete_stored_file, fetch_get_with_ssrf_guard, is_forbidden_ip, resolve_stored_file,
    save_uploaded_file_bytes, validate_outbound_url, validate_relative_storage_path,
};
use crate::vector_store::{
    VectorRecord, VectorStore, build_external_kb_retrieval_request, build_pgvector_search_sql,
    build_qdrant_delete_document_payload, build_qdrant_delete_nodes_payload,
    build_qdrant_search_payload, build_qdrant_upsert_payload, embed_texts_remote,
    format_pgvector_literal, qdrant_collection_name,
};
use crate::{
    KnowledgePluginState, build_service, compute_document_display_status,
    normalize_gitlab_tree_response,
};

fn build_sample_pdf_bytes() -> Vec<u8> {
    let mut document = PdfDocument::with_version("1.5");
    let pages_id = document.new_object_id();
    let font_id = document.add_object(dictionary! {
        "Type" => "Font",
        "Subtype" => "Type1",
        "BaseFont" => "Helvetica",
    });
    let resources_id = document.add_object(dictionary! {
        "Font" => dictionary! {
            "F1" => font_id,
        },
    });
    let content_bytes = b"BT /F1 12 Tf 72 720 Td (Hello TaskNexus PDF Parser) Tj ET".to_vec();
    let content_id = document.add_object(PdfStream::new(dictionary! {}, content_bytes));
    let page_id = document.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "Contents" => content_id,
        "Resources" => resources_id,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
    });
    let pages = dictionary! {
        "Type" => "Pages",
        "Kids" => vec![page_id.into()],
        "Count" => 1,
    };
    document.objects.insert(pages_id, PdfObject::Dictionary(pages));
    let catalog_id = document.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    document.trailer.set("Root", catalog_id);
    let mut buffer = Vec::new();
    document.save_to(&mut buffer).unwrap();
    buffer
}

fn build_sample_docx_bytes() -> Vec<u8> {
    let document_xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>TaskNexus 知识库架构</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>模块</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>说明</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>RAG</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>混合检索 &amp; 重排</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"#;

    let mut cursor = Cursor::new(Vec::new());
    {
        let mut writer = ZipWriter::new(&mut cursor);
        let options = SimpleFileOptions::default();
        writer.start_file("word/document.xml", options).unwrap();
        writer.write_all(document_xml.as_bytes()).unwrap();
        writer.finish().unwrap();
    }
    cursor.into_inner()
}

fn build_sample_xlsx_bytes() -> Vec<u8> {
    let content_types = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
  <Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>
</Types>"#;

    let root_rels = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>
</Relationships>"#;

    let workbook_xml = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="FAQ" sheetId="1" r:id="rId1"/>
  </sheets>
</workbook>"#;

    let workbook_rels = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>
</Relationships>"#;

    let shared_strings = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="4" uniqueCount="4">
  <si><t>问题</t></si>
  <si><t>答案</t></si>
  <si><t>如何发版？</t></si>
  <si><t>运行工作流流水线</t></si>
</sst>"#;

    let sheet1 = r#"<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>
    <row r="1">
      <c r="A1" t="s"><v>0</v></c>
      <c r="B1" t="s"><v>1</v></c>
    </row>
    <row r="2">
      <c r="A2" t="s"><v>2</v></c>
      <c r="B2" t="s"><v>3</v></c>
    </row>
  </sheetData>
</worksheet>"#;

    let mut cursor = Cursor::new(Vec::new());
    {
        let mut writer = ZipWriter::new(&mut cursor);
        let options = SimpleFileOptions::default();
        for (path, content) in [
            ("[Content_Types].xml", content_types),
            ("_rels/.rels", root_rels),
            ("xl/workbook.xml", workbook_xml),
            ("xl/_rels/workbook.xml.rels", workbook_rels),
            ("xl/sharedStrings.xml", shared_strings),
            ("xl/worksheets/sheet1.xml", sheet1),
        ] {
            writer.start_file(path, options).unwrap();
            writer.write_all(content.as_bytes()).unwrap();
        }
        writer.finish().unwrap();
    }
    cursor.into_inner()
}

fn sample_caller(user_id: i64, platform_role: &str, is_superuser: bool) -> AuthenticatedCaller {
    AuthenticatedCaller {
        id: user_id,
        username: format!("user_{user_id}"),
        platform_role: platform_role.to_string(),
        is_superuser,
        is_active: true,
    }
}

#[test]
fn parses_pdf_docx_xlsx_html_csv_and_gb18030() {
    let pdf_bytes = build_sample_pdf_bytes();
    let pdf_pages = extract_pdf_bytes(&pdf_bytes).unwrap();
    assert_eq!(pdf_pages.len(), 1);
    assert!(pdf_pages[0].contains("Hello TaskNexus PDF Parser"));

    let docx_bytes = build_sample_docx_bytes();
    let docx_blocks = extract_docx_bytes(&docx_bytes).unwrap();
    assert_eq!(docx_blocks.len(), 1);
    assert!(docx_blocks[0].contains("TaskNexus 知识库架构"));
    assert!(docx_blocks[0].contains("| 模块 | 说明 |"));
    assert!(docx_blocks[0].contains("| RAG | 混合检索 & 重排 |"));

    let xlsx_bytes = build_sample_xlsx_bytes();
    let (xlsx_texts, xlsx_empty_qa) = extract_xlsx_bytes(&xlsx_bytes, "text_model").unwrap();
    assert!(xlsx_empty_qa.is_empty());
    assert_eq!(xlsx_texts.len(), 1);
    assert!(xlsx_texts[0].contains("[FAQ]"));
    assert!(xlsx_texts[0].contains("问题: 如何发版？"));
    assert!(xlsx_texts[0].contains("答案: 运行工作流流水线"));

    let (xlsx_qa_texts, xlsx_qa) = extract_xlsx_bytes(&xlsx_bytes, "qa_model").unwrap();
    assert!(xlsx_qa_texts.is_empty());
    assert_eq!(
        xlsx_qa,
        vec![("如何发版？".to_string(), "运行工作流流水线".to_string())]
    );

    let html = "<html><head><title>发布 &amp; 运维</title><style>body{color:red}</style></head>\
                <body><nav>顶部导航</nav><main><h1>核心步骤</h1><p>检查监控 &lt;100ms</p>\
                <script>alert('xss')</script></main><footer>版权信息</footer></body></html>";
    let (title, body) = extract_html_document(html, true);
    assert_eq!(title, "发布 & 运维");
    assert!(body.contains("核心步骤"));
    assert!(body.contains("检查监控 <100ms"));
    assert!(!body.contains("alert"));
    assert!(!body.contains("顶部导航"));
    assert!(!body.contains("版权信息"));

    let csv_bytes = "question,answer\n如何回滚？,选择上一版本执行回滚\n".as_bytes();
    let (csv_texts, _) = extract_csv_bytes(csv_bytes, "text_model").unwrap();
    assert_eq!(csv_texts.len(), 1);
    assert!(csv_texts[0].contains("question: 如何回滚？"));
    let (_, csv_qa) = extract_csv_bytes(csv_bytes, "qa_model").unwrap();
    assert_eq!(
        csv_qa,
        vec![("如何回滚？".to_string(), "选择上一版本执行回滚".to_string())]
    );

    let (gb18030_encoded, _, had_errors) = GB18030.encode("中文GB18030编码测试文档");
    assert!(!had_errors);
    assert_eq!(decode_text_bytes(&gb18030_encoded), "中文GB18030编码测试文档");

    let mut bom_utf8 = vec![0xef, 0xbb, 0xbf];
    bom_utf8.extend_from_slice("带BOM的Markdown文档".as_bytes());
    let mdx_extracted = extract_from_file_bytes(".mdx", &bom_utf8, "text_model").unwrap();
    assert_eq!(mdx_extracted.texts, vec!["带BOM的Markdown文档"]);
}

#[test]
fn cleans_text_and_splits_recursive_hierarchical_and_qa_chunks() {
    let rule = json!({
        "rules": {
            "pre_processing_rules": [
                { "id": "remove_extra_spaces", "enabled": true },
                { "id": "remove_urls_emails", "enabled": true }
            ]
        }
    });
    let raw = "请参考 [架构文档](https://docs.example.com/arch) 和 ![拓扑](https://img.example.com/a.png)   以及\n\n\n裸链接 https://spam.example.com/path 联系 ops@example.com <|tag|>";
    let cleaned = clean_text(raw, Some(&rule));
    assert!(cleaned.contains("[架构文档](https://docs.example.com/arch)"));
    assert!(cleaned.contains("![拓扑](https://img.example.com/a.png)"));
    assert!(!cleaned.contains("https://spam.example.com/path"));
    assert!(!cleaned.contains("ops@example.com"));
    assert!(!cleaned.contains("\n\n\n"));
    assert!(!cleaned.contains("   "));
    assert!(cleaned.contains("<tag>"));

    let chunks =
        split_text_chunks("当 Pod 出现 CrashLoopBackOff 时请检查容器日志与内存上限配置。", 16, 4)
            .unwrap();
    assert!(chunks.len() >= 2);
    let vector_a = compute_hashed_embedding("Pod CrashLoopBackOff 容器日志", 64);
    let vector_b = compute_hashed_embedding("检查 Pod CrashLoopBackOff 日志配置", 64);
    let encoded = vector_to_bytes(&vector_a);
    let decoded = bytes_to_vector(&encoded);
    assert_eq!(vector_a.len(), decoded.len());
    assert!(cosine_similarity(&decoded, &vector_b).unwrap() > 0.3);

    let hierarchical_rule = normalize_process_rule(
        Some(&json!({
            "mode": "hierarchical",
            "rules": {
                "parent_mode": "paragraph",
                "segmentation": { "separator": "\n\n", "max_tokens": 50, "chunk_overlap": 0 },
                "subchunk_segmentation": { "separator": "。", "max_tokens": 50, "chunk_overlap": 0 }
            }
        })),
        "hierarchical_model",
    );
    let hierarchical_segments = split_into_prepared_segments(
        "第一段第一句关于任务调度。第一段第二句关于工作流。\n\n第二段关于真机压测与监控。",
        "hierarchical_model",
        &hierarchical_rule,
        &[],
        None,
    );
    assert!(!hierarchical_segments.is_empty());
    assert!(!hierarchical_segments[0].child_chunks.is_empty());

    let qa_rule = normalize_process_rule(None, "qa_model");
    let qa_segments = split_into_prepared_segments(
        "Q: 如何触发发版？\nA: 在工作流平台点击执行。\n\nQ: 如何回滚？\nA: 选择上一稳定版本。",
        "qa_model",
        &qa_rule,
        &[],
        None,
    );
    assert_eq!(qa_segments.len(), 2);
    assert_eq!(qa_segments[0].content, "如何触发发版？");
    assert_eq!(qa_segments[0].answer, "在工作流平台点击执行。");
}

#[tokio::test]
async fn guards_ssrf_schemes_private_metadata_ips_and_redirects() {
    for forbidden_ip in [
        IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
        IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)),
        IpAddr::V4(Ipv4Addr::new(172, 16, 0, 1)),
        IpAddr::V4(Ipv4Addr::new(172, 31, 255, 254)),
        IpAddr::V4(Ipv4Addr::new(192, 168, 1, 1)),
        IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)),
        IpAddr::V4(Ipv4Addr::new(100, 100, 100, 200)),
        IpAddr::V6(Ipv6Addr::LOCALHOST),
        IpAddr::V6("fc00::1".parse().unwrap()),
        IpAddr::V6("fd12:3456::1".parse().unwrap()),
        IpAddr::V6("fe80::1".parse().unwrap()),
        IpAddr::V6("::ffff:127.0.0.1".parse().unwrap()),
        IpAddr::V6("::ffff:169.254.169.254".parse().unwrap()),
    ] {
        assert!(is_forbidden_ip(forbidden_ip));
    }
    assert!(!is_forbidden_ip(IpAddr::V4(Ipv4Addr::new(8, 8, 8, 8))));
    assert!(!is_forbidden_ip(IpAddr::V6(
        "2606:4700:4700::1111".parse().unwrap()
    )));

    for blocked_url in [
        "file:///etc/passwd",
        "ftp://example.com/file.txt",
        "http://127.0.0.1:8000/admin",
        "http://localhost/internal",
        "http://10.0.0.8/secret",
        "http://172.16.5.4/secret",
        "http://192.168.0.1/router",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.100.100.200/latest/meta-data/",
        "http://[::1]:8000/internal",
        "http://[fc00::1]/internal",
        "http://[fe80::1]/internal",
        "http://metadata.google.internal/computeMetadata/v1/",
    ] {
        assert!(validate_outbound_url(blocked_url, true, &[]).await.is_err());
    }

    let redirect_app = Router::new().route(
        "/start",
        get(|| async {
            (
                StatusCode::FOUND,
                [(
                    axum::http::header::LOCATION,
                    "http://169.254.169.254/latest/meta-data/",
                )],
            )
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, redirect_app).await;
    });

    let redirect_result = fetch_get_with_ssrf_guard(
        &format!("http://{address}/start"),
        true,
        &["127.0.0.1".to_string()],
        10,
        1024 * 1024,
        "TaskNexusTest/1.0",
    )
    .await;
    assert!(redirect_result.is_err());
    assert!(redirect_result.unwrap_err().contains("169.254.169.254"));
}

#[test]
fn guards_upload_path_traversal_and_deletes_stored_files() {
    for invalid_path in [
        "",
        "../secret.txt",
        "staging/../../etc/passwd",
        "/etc/passwd",
        "staging\\nested\\file.txt",
        "staging/\0file.txt",
        "./file.txt",
    ] {
        assert!(validate_relative_storage_path(invalid_path).is_err());
    }

    let temp_root =
        std::env::temp_dir().join(format!("tasknexus_kb_test_{}", Uuid::now_v7().simple()));
    std::fs::create_dir_all(&temp_root).unwrap();

    let saved = save_uploaded_file_bytes(&temp_root, "dataset-1", "../notes.md", b"hello").unwrap();
    assert_eq!(saved.file_name, "notes.md");
    assert_eq!(saved.extension, ".md");
    let resolved = resolve_stored_file(&temp_root, &saved.relative_path).unwrap();
    assert!(resolved.exists());

    assert!(resolve_stored_file(&temp_root, "../escape.txt").is_err());

    delete_stored_file(&temp_root, &saved.relative_path);
    assert!(!resolved.exists());
    let _ = std::fs::remove_dir_all(&temp_root);
}

#[tokio::test]
async fn splits_serializes_and_decrypts_global_config_secrets() {
    let crypto_host = Router::new()
        .route(
            "/_internal/host/crypto/encrypt",
            post(|Json(body): Json<Value>| async move {
                let plaintext = body["plaintext"].as_str().unwrap_or("");
                Json(json!({ "ciphertext": format!("gAAAAA_ENC_{plaintext}") }))
            }),
        )
        .route(
            "/_internal/host/crypto/decrypt",
            post(|Json(body): Json<Value>| async move {
                let ciphertext = body["ciphertext"].as_str().unwrap_or("");
                let plaintext = ciphertext.strip_prefix("gAAAAA_ENC_").unwrap_or(ciphertext);
                Json(json!({ "plaintext": plaintext }))
            }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let host_address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, crypto_host).await;
    });
    let host_url = format!("http://{host_address}");
    let http_client = reqwest::Client::new();

    let raw_input = json!({
        "vector_store": {
            "backend": "qdrant",
            "qdrant_url": "https://qdrant.example.com:6333/",
            "qdrant_api_key": "qd-secret-123",
            "qdrant_collection_prefix": "kb_prod",
            "pgvector_table": "knowledge_pgvector_entries"
        },
        "embedding_providers": [
            {
                "id": "openai",
                "name": "OpenAI",
                "base_url": "https://api.openai.com/v1/",
                "api_key": "sk-embed-secret",
                "models": ["text-embedding-3-small"],
                "batch_size": 16,
                "dimensions": 512,
                "timeout_seconds": 30,
                "enabled": true
            }
        ],
        "rerank_providers": [
            {
                "id": "siliconflow",
                "name": "SiliconFlow",
                "base_url": "https://api.siliconflow.cn/v1",
                "rerank_api_key": "sk-rerank-secret",
                "models": "BAAI/bge-reranker-v2-m3",
                "timeout_seconds": 20,
                "enabled": true
            }
        ],
        "default_embedding_provider": "openai",
        "default_embedding_model": "text-embedding-3-small",
        "default_rerank_provider": "siliconflow",
        "default_rerank_model": "BAAI/bge-reranker-v2-m3"
    });

    let (cleaned, secrets, _) = validate_and_split_global_config(
        &http_client,
        &host_url,
        &raw_input,
        &json!({}),
        &json!({}),
    )
    .await
    .unwrap();

    assert!(cleaned["vector_store"].get("qdrant_api_key").is_none());
    assert_eq!(cleaned["vector_store"]["has_qdrant_api_key"], json!(true));
    assert!(cleaned["embedding_providers"][0].get("api_key").is_none());
    assert_eq!(cleaned["embedding_providers"][0]["has_api_key"], json!(true));
    assert_eq!(cleaned["embedding_providers"][0]["batch_size"], json!(16));
    assert_eq!(cleaned["embedding_providers"][0]["dimensions"], json!(512));
    assert!(cleaned["rerank_providers"][0].get("api_key").is_none());
    assert!(cleaned["rerank_providers"][0].get("rerank_api_key").is_none());
    assert_eq!(cleaned["rerank_providers"][0]["has_api_key"], json!(true));

    assert_eq!(secrets["qdrant_api_key"], json!("gAAAAA_ENC_qd-secret-123"));
    assert_eq!(secrets["embedding:openai"], json!("gAAAAA_ENC_sk-embed-secret"));
    assert_eq!(
        secrets["rerank:siliconflow"],
        json!("gAAAAA_ENC_sk-rerank-secret")
    );

    let serialized = serialize_global_config_with_secrets(&cleaned, &secrets).unwrap();
    assert_eq!(serialized["vector_store"]["qdrant_api_key"], json!(SECRET_MASK));
    assert_eq!(serialized["vector_store"]["has_qdrant_api_key"], json!(true));
    assert_eq!(serialized["embedding_providers"][0]["api_key"], json!(SECRET_MASK));
    assert_eq!(serialized["rerank_providers"][0]["api_key"], json!(SECRET_MASK));

    let decrypted = decrypt_secret_map_via_host(&http_client, &host_url, &secrets)
        .await
        .unwrap();
    assert_eq!(decrypted["qdrant_api_key"], json!("qd-secret-123"));
    assert_eq!(decrypted["embedding:openai"], json!("sk-embed-secret"));
    assert_eq!(decrypted["rerank:siliconflow"], json!("sk-rerank-secret"));

    let runtime = build_runtime_global_config(&cleaned, &decrypted);
    assert_eq!(runtime.vector_store.qdrant_api_key, "qd-secret-123");
    assert_eq!(runtime.embedding_providers[0].api_key, "sk-embed-secret");
    assert_eq!(runtime.embedding_providers[0].batch_size, 16);
    assert_eq!(runtime.embedding_providers[0].dimensions, Some(512));
    assert_eq!(runtime.rerank_providers[0].api_key, "sk-rerank-secret");

    let keep_update = json!({
        "vector_store": {
            "backend": "qdrant",
            "qdrant_url": "https://qdrant.example.com:6333",
            "qdrant_api_key": SECRET_KEEP_SENTINEL
        },
        "embedding_providers": [
            {
                "id": "openai",
                "name": "OpenAI",
                "base_url": "https://api.openai.com/v1",
                "api_key": SECRET_MASK,
                "models": ["text-embedding-3-small"]
            }
        ],
        "rerank_providers": []
    });
    let (_, kept_secrets, cleared_keys) = validate_and_split_global_config(
        &http_client,
        &host_url,
        &keep_update,
        &secrets,
        &decrypted,
    )
    .await
    .unwrap();
    assert_eq!(
        kept_secrets["qdrant_api_key"],
        json!("gAAAAA_ENC_qd-secret-123")
    );
    assert_eq!(
        kept_secrets["embedding:openai"],
        json!("gAAAAA_ENC_sk-embed-secret")
    );
    assert!(kept_secrets.get("rerank:siliconflow").is_none());
    assert!(cleared_keys.contains(&"rerank:siliconflow".to_string()));

    let fail_decrypt = decrypt_secret_map_via_host(&http_client, "", &secrets).await;
    assert!(fail_decrypt.is_err());
}

#[tokio::test]
async fn formats_qdrant_pgvector_external_kb_and_embedding_batches() {
    let dataset_id = Uuid::now_v7();
    let document_id = Uuid::now_v7();
    let segment_id = Uuid::now_v7();

    assert_eq!(
        format_pgvector_literal(&[0.5, -0.25, 1.0]),
        "[0.5000000,-0.2500000,1.0000000]"
    );
    let pgvector_sql = build_pgvector_search_sql("knowledge_pgvector_entries", true).unwrap();
    assert!(pgvector_sql.contains("1 - (embedding <=> $1::vector) AS similarity"));
    assert!(pgvector_sql.contains("document_id = ANY($4::uuid[])"));
    assert!(build_pgvector_search_sql("bad; DROP TABLE users;--", false).is_err());

    let collection = qdrant_collection_name("tasknexus_kb", dataset_id);
    assert!(collection.starts_with("tasknexus_kb_"));
    assert!(!collection.contains('-'));

    let upsert_body = build_qdrant_upsert_payload(
        dataset_id,
        &[VectorRecord {
            index_node_id: "node-1".to_string(),
            document_id,
            segment_id,
            content: "向量片段".to_string(),
            vector: vec![3.0, 4.0],
        }],
    );
    assert_eq!(upsert_body["points"][0]["id"], json!("node-1"));
    assert_eq!(
        upsert_body["points"][0]["payload"]["document_id"],
        json!(document_id.to_string())
    );

    let search_body =
        build_qdrant_search_payload(&[1.0, 0.0], 5, Some(0.6), Some(&[document_id]));
    assert_eq!(search_body["limit"], json!(5));
    assert_eq!(search_body["score_threshold"], json!(0.6));
    assert_eq!(
        search_body["filter"]["must"][0]["match"]["any"][0],
        json!(document_id.to_string())
    );

    let delete_nodes = build_qdrant_delete_nodes_payload(&["n1".to_string()]);
    assert_eq!(delete_nodes["points"], json!(["n1"]));
    let delete_doc = build_qdrant_delete_document_payload(document_id);
    assert_eq!(
        delete_doc["filter"]["must"][0]["match"]["value"],
        json!(document_id.to_string())
    );

    let (ext_url, ext_payload) = build_external_kb_retrieval_request(
        "https://external.example.com/api/",
        "ext-kb-01",
        "灰度策略",
        4,
        Some(0.45),
        Some(&json!({ "logical_operator": "and", "conditions": [] })),
    );
    assert_eq!(ext_url, "https://external.example.com/api/retrieval");
    assert_eq!(ext_payload["knowledge_id"], json!("ext-kb-01"));
    assert_eq!(ext_payload["retrieval_setting"]["top_k"], json!(4));
    assert_eq!(
        ext_payload["retrieval_setting"]["score_threshold"],
        json!(0.45)
    );
    assert!(ext_payload.get("metadata_condition").is_some());

    let seen_headers: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_embed_batches: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let header_sink = Arc::clone(&seen_headers);
    let embed_sink = Arc::clone(&seen_embed_batches);
    let expected_collection = collection.clone();

    let mock_server = Router::new()
        .route(
            "/collections",
            get({
                let sink = Arc::clone(&header_sink);
                move |headers: HeaderMap| async move {
                    let key = headers
                        .get("api-key")
                        .and_then(|value| value.to_str().ok())
                        .unwrap_or("")
                        .to_string();
                    sink.lock().unwrap().push(key);
                    Json(json!({ "result": { "collections": [{ "name": "c1" }] } }))
                }
            }),
        )
        .route(
            &format!("/collections/{expected_collection}"),
            get(|| async { StatusCode::NOT_FOUND })
                .put(|| async { Json(json!({ "result": true })) })
                .delete(|| async { Json(json!({ "result": true })) }),
        )
        .route(
            &format!("/collections/{expected_collection}/points"),
            put(|| async { Json(json!({ "result": { "status": "completed" } })) }),
        )
        .route(
            &format!("/collections/{expected_collection}/points/search"),
            post(move || async move {
                Json(json!({
                    "result": [{
                        "id": "node-1",
                        "score": 0.92,
                        "payload": {
                            "index_node_id": "node-1",
                            "document_id": document_id.to_string(),
                            "segment_id": segment_id.to_string(),
                            "content": "向量片段"
                        }
                    }]
                }))
            }),
        )
        .route(
            &format!("/collections/{expected_collection}/points/delete"),
            post(|| async { Json(json!({ "result": { "status": "completed" } })) }),
        )
        .route(
            "/v1/embeddings",
            post({
                let sink = Arc::clone(&embed_sink);
                move |Json(payload): Json<Value>| async move {
                    sink.lock().unwrap().push(payload.clone());
                    let inputs = payload["input"].as_array().cloned().unwrap_or_default();
                    let data: Vec<Value> = inputs
                        .iter()
                        .enumerate()
                        .map(|(index, _)| json!({ "index": index, "embedding": [0.6, 0.8] }))
                        .collect();
                    Json(json!({ "data": data }))
                }
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, mock_server).await;
    });

    let pool = PgPoolOptions::new()
        .connect_lazy("postgres://tasknexus:tasknexus@127.0.0.1:5432/tasknexus")
        .unwrap();
    let http_client = reqwest::Client::new();
    let qdrant = VectorStore::from_config(&VectorStoreRuntimeConfig {
        backend: "qdrant".to_string(),
        qdrant_url: format!("http://{address}"),
        qdrant_api_key: "secret-qdrant-key".to_string(),
        qdrant_collection_prefix: "tasknexus_kb".to_string(),
        pgvector_table: "knowledge_pgvector_entries".to_string(),
    })
    .unwrap();

    let probe = qdrant.health_check(&pool, &http_client).await.unwrap();
    assert_eq!(probe["ok"], json!(true));
    assert_eq!(probe["backend"], json!("qdrant"));
    assert_eq!(seen_headers.lock().unwrap()[0], "secret-qdrant-key");

    qdrant
        .upsert_vectors(
            &pool,
            &http_client,
            dataset_id,
            &[VectorRecord {
                index_node_id: "node-1".to_string(),
                document_id,
                segment_id,
                content: "向量片段".to_string(),
                vector: vec![0.6, 0.8],
            }],
        )
        .await
        .unwrap();

    let hits = qdrant
        .search_by_vector(&pool, &http_client, dataset_id, &[0.6, 0.8], 3, Some(0.5), None)
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].index_node_id, "node-1");

    qdrant
        .delete_by_document_id(&pool, &http_client, dataset_id, document_id)
        .await
        .unwrap();
    qdrant
        .delete_dataset(&pool, &http_client, dataset_id)
        .await
        .unwrap();

    let vectors = embed_texts_remote(
        &http_client,
        &format!("http://{address}/v1"),
        "sk-test",
        "text-embedding-3-small",
        &["a".to_string(), "b".to_string(), "c".to_string()],
        2,
        10,
        Some(128),
    )
    .await
    .unwrap();
    assert_eq!(vectors.len(), 3);
    let recorded_batches = seen_embed_batches.lock().unwrap();
    assert_eq!(recorded_batches.len(), 2);
    assert_eq!(recorded_batches[0]["dimensions"], json!(128));
    assert_eq!(recorded_batches[0]["input"].as_array().unwrap().len(), 2);
    assert_eq!(recorded_batches[1]["input"].as_array().unwrap().len(), 1);
}

#[test]
fn verifies_rbac_percent_decoding_stream_mcp_and_prepare_run_helpers() {
    assert_eq!(decode_header_value("%E6%9E%97%E7%BA%AF%E6%9D%B0"), "林纯杰");

    let mut headers = HeaderMap::new();
    assert!(verify_internal_token(&headers, "").is_err());
    assert!(verify_internal_token(&headers, "secret-token").is_err());
    headers.insert(
        "x-tasknexus-plugin-token",
        HeaderValue::from_static("wrong-token"),
    );
    assert!(verify_internal_token(&headers, "secret-token").is_err());
    headers.insert(
        "x-tasknexus-plugin-token",
        HeaderValue::from_static("secret-token"),
    );
    assert!(verify_internal_token(&headers, "secret-token").is_ok());

    let reporter = sample_caller(11, "REPORTER", false);
    let developer = sample_caller(12, "DEVELOPER", false);
    let owner = sample_caller(1, "OWNER", false);
    let empty_policy = parse_access_policy(&json!([]), &json!([]), &json!({}));

    assert!(evaluate_action_permission(&reporter, "REPORTER", "knowledge.view", &empty_policy, None).is_ok());
    assert!(evaluate_action_permission(&reporter, "REPORTER", "knowledge.manage", &empty_policy, None).is_err());
    assert!(evaluate_action_permission(&developer, "DEVELOPER", "knowledge.manage", &empty_policy, None).is_ok());
    assert!(evaluate_action_permission(&developer, "DEVELOPER", "platform.plugin_manage", &empty_policy, None).is_err());
    assert!(evaluate_action_permission(&owner, "OWNER", "platform.plugin_manage", &empty_policy, None).is_ok());

    let custom_policy = parse_access_policy(
        &json!(["DEVELOPER", "MAINTAINER"]),
        &json!([11]),
        &json!({
            "knowledge.manage": {
                "allowed_roles": ["MAINTAINER"],
                "allowed_user_ids": [11]
            }
        }),
    );
    assert!(evaluate_plugin_access(&reporter, &custom_policy));
    assert!(evaluate_action_permission(&reporter, "REPORTER", "knowledge.manage", &custom_policy, None).is_ok());
    assert!(evaluate_action_permission(&developer, "DEVELOPER", "knowledge.manage", &custom_policy, None).is_err());

    let tools = stream_mcp_tools_definition();
    let tools_array = tools.as_array().unwrap();
    assert_eq!(tools_array.len(), 3);
    for tool in tools_array {
        assert!(tool.get("inputSchema").is_some());
        assert_eq!(tool["inputSchema"]["type"], json!("object"));
    }
    assert!(tools_array[1]["inputSchema"]["properties"].get("max_chars").is_some());
    assert!(tools_array[1]["inputSchema"]["properties"].get("dataset_id").is_some());

    let long_text = "知识库".repeat(120);
    let compacted = compact_search_record(
        &json!({
            "document_id": "doc-1",
            "document_name": "手册.md",
            "position": 1,
            "score": 0.87654321,
            "content": long_text,
            "answer": "简短答案",
            "child_chunks": [{ "content": "ignored" }],
            "metadata": { "env": "prod" }
        }),
        200,
    );
    assert_eq!(compacted["truncated"], json!(true));
    assert!(compacted["content"].as_str().unwrap().contains("knowledge_read_document"));
    assert_eq!(compacted["score"], json!(0.8765));
    assert!(compacted.get("child_chunks").is_none());
    assert!(compacted.get("metadata").is_none());

    let (lease_id, token, hash) = generate_mcp_lease_credentials();
    assert_eq!(lease_id.len(), 32);
    assert!(token.starts_with("tnkbl_"));
    assert_eq!(hash.len(), 64);

    assert!(should_use_mcp_mode("auto", true));
    assert!(!should_use_mcp_mode("auto", false));
    assert!(should_use_mcp_mode("mcp", false));
    assert!(!should_use_mcp_mode("inject", true));

    let mcp_prepared = build_prepare_run_mcp_response(&json!({
        "lease_id": "lease-1",
        "endpoint": "http://websocket:8001/api/stream/knowledge/mcp/lease-1/",
        "token": "tnkbl_abc",
        "dataset_ids": ["ds-1"]
    }));
    assert_eq!(mcp_prepared["mcp_servers"][0]["name"], json!("tasknexus-knowledge"));
    assert_eq!(
        mcp_prepared["cleanup_handlers"][0]["payload"]["lease_id"],
        json!("lease-1")
    );

    let inject_prepared = build_prepare_run_inject_response(
        &["ds-1".to_string()],
        &[json!({
            "dataset_id": "ds-1",
            "dataset_name": "运维手册",
            "document_id": "doc-1",
            "document_name": "发布指南.md",
            "segment_id": "seg-1",
            "position": 1,
            "score": 0.9,
            "content": "执行灰度发布前先核查监控指标。"
        })],
    );
    assert!(inject_prepared["prompt_prefix"].as_str().unwrap().contains("用户问题："));
    assert_eq!(inject_prepared["citations"].as_array().unwrap().len(), 1);

    let gitlab_tree = normalize_gitlab_tree_response(
        &json!({ "branches": ["main", "develop"] }),
        &json!({ "items": [{ "path": "docs/README.md", "name": "README.md", "type": "blob" }] }),
    );
    assert_eq!(gitlab_tree["branches"], json!(["main", "develop"]));
    assert_eq!(gitlab_tree["entries"][0]["path"], json!("docs/README.md"));
    assert_eq!(gitlab_tree["entries"][0]["type"], json!("blob"));

    assert!(evaluate_metadata_condition(
        Some(&json!("android")),
        "is",
        Some(&json!("android"))
    ));
    assert_eq!(
        compute_document_display_status("completed", true, false, false),
        "available"
    );
    assert_eq!(
        normalized_retrieval_model("high_quality", &json!({ "top_k": 6 }))["search_method"],
        json!("hybrid_search")
    );
}

#[tokio::test]
async fn enforces_internal_routes_cleanup_config_services_and_fail_closed_auth() {
    let pool = PgPoolOptions::new()
        .connect_lazy("postgres://tasknexus:tasknexus@127.0.0.1:5432/tasknexus")
        .unwrap();
    let state = Arc::new(KnowledgePluginState::new(
        pool,
        String::new(),
        "internal-secret".to_string(),
        None,
    ));
    let service = build_service(state);

    let health_response = service
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/_internal/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_response.status(), StatusCode::OK);

    for (method, uri, body_text) in [
        ("GET", "/_internal/manifest", ""),
        ("POST", "/_internal/config/global/serialize", "{}"),
        ("POST", "/_internal/config/global/validate_and_split", "{}"),
        ("POST", "/_internal/config/global/after_save", "{}"),
        ("GET", "/_internal/cleanup/providers", ""),
        ("POST", "/_internal/cleanup/preview", "{}"),
        ("POST", "/_internal/cleanup/run", "{}"),
        ("POST", "/_internal/mcp/knowledge_list/call", "{}"),
        (
            "POST",
            "/_internal/services/ai.context_provider.knowledge/call",
            r#"{"method":"prepare_run","payload":{}}"#,
        ),
        (
            "POST",
            "/_internal/services/knowledge.mcp/call",
            r#"{"method":"create_lease","payload":{}}"#,
        ),
        (
            "POST",
            "/_internal/services/ai.run_cleanup.knowledge/call",
            r#"{"method":"cleanup","payload":{}}"#,
        ),
    ] {
        let unauthorized_response = service
            .clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(body_text.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(unauthorized_response.status(), StatusCode::UNAUTHORIZED);
    }

    let manifest_response = service
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/_internal/manifest")
                .header("x-tasknexus-plugin-token", "internal-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(manifest_response.status(), StatusCode::OK);
    let manifest_bytes = axum::body::to_bytes(manifest_response.into_body(), usize::MAX)
        .await
        .unwrap();
    let manifest: Value = serde_json::from_slice(&manifest_bytes).unwrap();
    assert!(
        manifest["services"]
            .as_array()
            .unwrap()
            .contains(&json!("ai.run_cleanup.knowledge"))
    );
    assert_eq!(manifest["cleanup_providers"].as_array().unwrap().len(), 2);
    assert_eq!(manifest["permission_groups"].as_array().unwrap().len(), 1);
    assert!(
        manifest["mcp_tools"][1]["input_schema"]["properties"]
            .get("query")
            .is_some()
    );

    let cleanup_providers_response = service
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/_internal/cleanup/providers")
                .header("x-tasknexus-plugin-token", "internal-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cleanup_providers_response.status(), StatusCode::OK);
    let cleanup_bytes = axum::body::to_bytes(cleanup_providers_response.into_body(), usize::MAX)
        .await
        .unwrap();
    let cleanup_json: Value = serde_json::from_slice(&cleanup_bytes).unwrap();
    let provider_keys: Vec<&str> = cleanup_json["providers"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|item| item["key"].as_str())
        .collect();
    assert_eq!(provider_keys, vec!["query_logs", "expired_mcp_leases"]);

    let unknown_cleanup = service
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/_internal/cleanup/preview")
                .header("x-tasknexus-plugin-token", "internal-secret")
                .header("content-type", "application/json")
                .body(Body::from(json!({ "provider_key": "unknown" }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unknown_cleanup.status(), StatusCode::NOT_FOUND);

    let serialize_response = service
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/_internal/config/global/serialize")
                .header("x-tasknexus-plugin-token", "internal-secret")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "config": {
                            "vector_store": { "backend": "qdrant", "qdrant_url": "https://qdrant.local" },
                            "embedding_providers": [{ "id": "p1", "name": "P1", "base_url": "https://e.local", "models": ["m1"] }]
                        },
                        "secrets": {
                            "qdrant_api_key": "secret-q",
                            "embedding:p1": "secret-e"
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(serialize_response.status(), StatusCode::OK);
    let serialize_bytes = axum::body::to_bytes(serialize_response.into_body(), usize::MAX)
        .await
        .unwrap();
    let serialize_json: Value = serde_json::from_slice(&serialize_bytes).unwrap();
    assert_eq!(
        serialize_json["config"]["vector_store"]["qdrant_api_key"],
        json!(SECRET_MASK)
    );
    assert_eq!(
        serialize_json["config"]["embedding_providers"][0]["api_key"],
        json!(SECRET_MASK)
    );

    let split_response = service
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/_internal/config/global/validate_and_split")
                .header("x-tasknexus-plugin-token", "internal-secret")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "raw_config": {
                            "vector_store": {
                                "backend": "pg_builtin",
                                "qdrant_api_key": "q-key"
                            },
                            "embedding_providers": [{
                                "id": "embed1",
                                "name": "Embed 1",
                                "base_url": "https://embed.example.com/v1",
                                "api_key": "e-key",
                                "models": ["text-embedding-3-small"]
                            }],
                            "rerank_providers": [{
                                "id": "rerank1",
                                "name": "Rerank 1",
                                "base_url": "https://rerank.example.com/v1",
                                "rerank_api_key": "r-key",
                                "models": ["bge-reranker-v2-m3"]
                            }]
                        },
                        "existing_config": {},
                        "existing_secrets": {}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(split_response.status(), StatusCode::OK);
    let split_bytes = axum::body::to_bytes(split_response.into_body(), usize::MAX)
        .await
        .unwrap();
    let split_json: Value = serde_json::from_slice(&split_bytes).unwrap();
    assert!(split_json["config"]["vector_store"].get("qdrant_api_key").is_none());
    assert!(split_json["config"]["embedding_providers"][0].get("api_key").is_none());
    assert!(split_json["config"]["rerank_providers"][0].get("api_key").is_none());
    assert_eq!(split_json["secrets"]["qdrant_api_key"], json!("q-key"));
    assert_eq!(split_json["secrets"]["embedding:embed1"], json!("e-key"));
    assert_eq!(split_json["secrets"]["rerank:rerank1"], json!("r-key"));

    let after_save_response = service
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/_internal/config/global/after_save")
                .header("x-tasknexus-plugin-token", "internal-secret")
                .header("content-type", "application/json")
                .body(Body::from(json!({ "config": {} }).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(after_save_response.status(), StatusCode::OK);

    let mcp_no_user = service
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/_internal/mcp/knowledge_list/call")
                .header("x-tasknexus-plugin-token", "internal-secret")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(mcp_no_user.status(), StatusCode::UNAUTHORIZED);

    let prepare_run_no_user = service
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/_internal/services/ai.context_provider.knowledge/call")
                .header("x-tasknexus-plugin-token", "internal-secret")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "method": "prepare_run",
                        "payload": { "project_id": 1, "config": { "dataset_ids": [] } }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(prepare_run_no_user.status(), StatusCode::UNAUTHORIZED);

    let create_lease_no_user = service
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/_internal/services/knowledge.mcp/call")
                .header("x-tasknexus-plugin-token", "internal-secret")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "method": "create_lease",
                        "payload": { "project_id": 1, "dataset_ids": [] }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(create_lease_no_user.status(), StatusCode::UNAUTHORIZED);

    let unauth_http = service
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/api/knowledge/datasets/")
                .header("x-tasknexus-plugin-token", "internal-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unauth_http.status(), StatusCode::UNAUTHORIZED);

    let stream_no_bearer = service
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/stream/knowledge/mcp/lease-1/")
                .header("content-type", "application/json")
                .body(Body::from(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(stream_no_bearer.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn extracts_feishu_gitlab_web_sources_and_enforces_rerank_threshold() {
    let mock_host = Router::new()
        .route(
            "/_internal/host/services/feishu.docs/call",
            post(|headers: HeaderMap, Json(body): Json<Value>| async move {
                let user_id = headers
                    .get("x-tasknexus-user-id")
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or("");
                assert_eq!(user_id, "42");
                assert_eq!(body["method"], json!("fetch_document_content"));
                let reference = body["payload"]["document_url_or_token"]
                    .as_str()
                    .unwrap_or("");
                if reference == "empty-doc" {
                    return Json(json!({ "title": "空文档", "content": "" }));
                }
                Json(json!({
                    "title": "飞书发布规范",
                    "content": "发版前必须完成自动化冒烟回归测试。",
                    "token": "doxcn123",
                    "obj_type": "docx",
                    "url": reference
                }))
            }),
        )
        .route(
            "/_internal/host/services/gitlab.repositories/call",
            post(|Json(body): Json<Value>| async move {
                assert_eq!(body["method"], json!("get_file_content"));
                let file_path = body["payload"]["file_path"].as_str().unwrap_or("");
                if file_path == "missing.md" {
                    return (
                        StatusCode::NOT_FOUND,
                        Json(json!({ "error": "文件不存在" })),
                    )
                        .into_response();
                }
                Json(json!({
                    "file_name": "RUNBOOK.md",
                    "content": "回滚步骤：切换稳定版本镜像并校验探针。",
                    "ref": "main",
                    "last_commit_id": "abc1234"
                }))
                .into_response()
            }),
        )
        .route(
            "/page",
            get(|| async {
                (
                    [(axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8")],
                    "<html><head><title>网页指南</title></head><body><main><p>灰度发布检查清单</p><script>bad()</script></main></body></html>",
                )
            }),
        )
        .route("/broken", get(|| async { StatusCode::INTERNAL_SERVER_ERROR }))
        .route(
            "/rerank",
            post(|Json(body): Json<Value>| async move {
                assert_eq!(body["model"], json!("bge-reranker-v2-m3"));
                Json(json!({
                    "results": [
                        { "index": 0, "relevance_score": 0.85 },
                        { "index": 1, "relevance_score": 0.25 }
                    ]
                }))
            }),
        );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, mock_host).await;
    });
    let host_url = format!("http://{address}");
    let http_client = reqwest::Client::new();
    let caller_headers = CallerForwardHeaders {
        user_id: Some("42".to_string()),
        username: Some("%E6%9E%97%E7%BA%AF%E6%9D%B0".to_string()),
        role: Some("DEVELOPER".to_string()),
    };

    let feishu = extract_from_feishu(
        &http_client,
        &host_url,
        &caller_headers,
        7,
        "https://example.feishu.cn/docx/doxcn123",
    )
    .await
    .unwrap();
    assert_eq!(feishu.title.as_deref(), Some("飞书发布规范"));
    assert!(feishu.texts[0].contains("冒烟回归测试"));
    assert_eq!(feishu.source_meta["token"], json!("doxcn123"));
    assert!(
        extract_from_feishu(&http_client, &host_url, &caller_headers, 7, "empty-doc")
            .await
            .is_err()
    );

    let gitlab = extract_from_gitlab(
        &http_client,
        &host_url,
        &caller_headers,
        7,
        &json!(99),
        "docs/RUNBOOK.md",
        "main",
    )
    .await
    .unwrap();
    assert_eq!(gitlab.title.as_deref(), Some("RUNBOOK.md"));
    assert!(gitlab.texts[0].contains("切换稳定版本镜像"));
    assert_eq!(gitlab.source_meta["commit_id"], json!("abc1234"));
    assert!(
        extract_from_gitlab(
            &http_client,
            &host_url,
            &caller_headers,
            7,
            &json!(99),
            "missing.md",
            "main",
        )
        .await
        .is_err()
    );

    let crawler_config = WebCrawlerRuntimeConfig {
        block_private_networks: true,
        allowed_hosts: vec!["127.0.0.1".to_string()],
        timeout_seconds: 10,
        max_content_bytes: 1024 * 1024,
    };
    let web_doc = extract_from_web_url(&format!("{host_url}/page"), &crawler_config)
        .await
        .unwrap();
    assert_eq!(web_doc.title.as_deref(), Some("网页指南"));
    assert!(web_doc.texts[0].contains("灰度发布检查清单"));
    assert!(!web_doc.texts[0].contains("bad()"));
    assert!(
        extract_from_web_url(&format!("{host_url}/broken"), &crawler_config)
            .await
            .is_err()
    );

    let segment_a = Uuid::now_v7();
    let segment_b = Uuid::now_v7();
    let candidates = vec![
        RawHit {
            index_node_id: "node-a".to_string(),
            segment_id: segment_a,
            content: "高相关度内容".to_string(),
            score: 0.4,
        },
        RawHit {
            index_node_id: "node-b".to_string(),
            segment_id: segment_b,
            content: "低相关度内容".to_string(),
            score: 0.9,
        },
    ];
    let weighted = rerank_by_weights(
        &[candidates[0].clone()],
        &[candidates[1].clone()],
        0.7,
        0.3,
        5,
        Some(0.275),
    );
    assert_eq!(weighted.len(), 1);
    assert_eq!(weighted[0].index_node_id, "node-a");

    let reranked = rerank_by_remote_model(
        &http_client,
        &host_url,
        "sk-rerank",
        "bge-reranker-v2-m3",
        "灰度发布",
        &candidates,
        5,
        Some(0.5),
        10,
    )
    .await
    .unwrap();
    assert_eq!(reranked.len(), 1);
    assert_eq!(reranked[0].index_node_id, "node-a");
    assert_eq!(reranked[0].score, 0.85);
}
