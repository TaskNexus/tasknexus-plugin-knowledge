use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use reqwest::StatusCode;
use serde_json::Value;
use url::Url;
use uuid::Uuid;

const MAX_REDIRECT_HOPS: usize = 5;

#[derive(Debug, Clone)]
pub struct ValidatedUrlTarget {
    pub url: Url,
    pub host: String,
    pub resolved_addresses: Vec<SocketAddr>,
}

#[derive(Debug, Clone)]
pub struct SsrfFetchResponse {
    pub final_url: String,
    pub status: StatusCode,
    pub content_type: String,
    pub body: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct SavedUploadInfo {
    pub file_id: String,
    pub file_name: String,
    pub relative_path: String,
    pub extension: String,
    pub size_bytes: usize,
}

fn is_forbidden_ipv4(address: Ipv4Addr) -> bool {
    let octets = address.octets();
    if octets[0] == 0
        || octets[0] == 10
        || octets[0] == 127
        || (octets[0] == 100 && (octets[1] & 0b1100_0000) == 64)
        || (octets[0] == 169 && octets[1] == 254)
        || (octets[0] == 172 && (16..=31).contains(&octets[1]))
        || (octets[0] == 192 && octets[1] == 168)
        || (octets[0] == 192 && octets[1] == 0 && (octets[2] == 0 || octets[2] == 2))
        || (octets[0] == 198 && (octets[1] == 18 || octets[1] == 19))
        || (octets[0] == 198 && octets[1] == 51 && octets[2] == 100)
        || (octets[0] == 203 && octets[1] == 0 && octets[2] == 113)
        || octets[0] >= 224
    {
        return true;
    }
    false
}

fn is_forbidden_ipv6(address: Ipv6Addr) -> bool {
    if address.is_unspecified() || address.is_loopback() || address.is_multicast() {
        return true;
    }
    if let Some(mapped_ipv4) = address.to_ipv4_mapped() {
        return is_forbidden_ipv4(mapped_ipv4);
    }
    let segments = address.segments();
    if segments[0] == 0
        && segments[1] == 0
        && segments[2] == 0
        && segments[3] == 0
        && segments[4] == 0
        && segments[5] == 0
    {
        let compat_ipv4 = Ipv4Addr::new(
            (segments[6] >> 8) as u8,
            (segments[6] & 0xff) as u8,
            (segments[7] >> 8) as u8,
            (segments[7] & 0xff) as u8,
        );
        return is_forbidden_ipv4(compat_ipv4);
    }
    if (segments[0] & 0xfe00) == 0xfc00
        || (segments[0] & 0xffc0) == 0xfe80
        || (segments[0] == 0x0100 && segments[1] == 0 && segments[2] == 0 && segments[3] == 0)
        || (segments[0] == 0x2001 && segments[1] == 0x0db8)
    {
        return true;
    }
    false
}

pub fn is_forbidden_ip(address: IpAddr) -> bool {
    match address {
        IpAddr::V4(ipv4) => is_forbidden_ipv4(ipv4),
        IpAddr::V6(ipv6) => is_forbidden_ipv6(ipv6),
    }
}

fn is_blocked_hostname(hostname: &str) -> bool {
    matches!(
        hostname,
        "localhost"
            | "localhost.localdomain"
            | "metadata"
            | "metadata.internal"
            | "metadata.google.internal"
            | "instance-data"
    ) || hostname.ends_with(".localhost")
}

pub async fn validate_outbound_url(
    raw_url: &str,
    block_private_networks: bool,
    allowed_hosts: &[String],
) -> Result<ValidatedUrlTarget, String> {
    let cleaned = raw_url.trim();
    let parsed = Url::parse(cleaned)
        .map_err(|_| "目标地址必须以 http:// 或 https:// 开头且包含有效域名。".to_string())?;
    let scheme = parsed.scheme();
    if scheme != "http" && scheme != "https" {
        return Err("仅允许 http:// 或 https:// 协议地址。".to_string());
    }
    let raw_host = parsed
        .host_str()
        .ok_or_else(|| "目标地址缺少有效主机名。".to_string())?;
    let unbracketed_host = raw_host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if unbracketed_host.is_empty() {
        return Err("目标地址缺少有效主机名。".to_string());
    }

    let port = parsed
        .port_or_known_default()
        .ok_or_else(|| "目标地址端口非法。".to_string())?;

    let is_explicitly_allowed = allowed_hosts
        .iter()
        .any(|item| item.trim().to_ascii_lowercase() == unbracketed_host);

    if block_private_networks && !is_explicitly_allowed {
        if is_blocked_hostname(&unbracketed_host) {
            return Err(format!("禁止访问受保护的内网主机：{unbracketed_host}。"));
        }
        if let Ok(ip_literal) = unbracketed_host.parse::<IpAddr>() {
            if is_forbidden_ip(ip_literal) {
                return Err(format!(
                    "目标地址 {unbracketed_host} 属于受限内网或元数据 IP（{ip_literal}），已拒绝访问。"
                ));
            }
            return Ok(ValidatedUrlTarget {
                url: parsed,
                host: unbracketed_host,
                resolved_addresses: vec![SocketAddr::new(ip_literal, port)],
            });
        }
        let resolved: Vec<SocketAddr> = tokio::net::lookup_host((unbracketed_host.as_str(), port))
            .await
            .map_err(|error| format!("无法解析目标域名 {unbracketed_host}：{error}"))?
            .collect();
        if resolved.is_empty() {
            return Err(format!("域名 {unbracketed_host} 未解析到任何可用 IP 地址。"));
        }
        for socket_address in &resolved {
            if is_forbidden_ip(socket_address.ip()) {
                return Err(format!(
                    "目标地址 {unbracketed_host} 解析为受限内网或元数据 IP（{}），已拒绝访问。",
                    socket_address.ip()
                ));
            }
        }
        return Ok(ValidatedUrlTarget {
            url: parsed,
            host: unbracketed_host,
            resolved_addresses: resolved,
        });
    }

    let resolved_addresses = if let Ok(ip_literal) = unbracketed_host.parse::<IpAddr>() {
        vec![SocketAddr::new(ip_literal, port)]
    } else {
        Vec::new()
    };
    Ok(ValidatedUrlTarget {
        url: parsed,
        host: unbracketed_host,
        resolved_addresses,
    })
}

fn build_pinned_client(
    validated: &ValidatedUrlTarget,
    timeout_seconds: u64,
    user_agent: Option<&str>,
) -> Result<reqwest::Client, String> {
    let mut builder = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(timeout_seconds.max(5)));
    if let Some(agent) = user_agent {
        builder = builder.user_agent(agent);
    }
    if !validated.resolved_addresses.is_empty() && validated.host.parse::<IpAddr>().is_err() {
        builder = builder.resolve_to_addrs(&validated.host, &validated.resolved_addresses);
    }
    builder
        .build()
        .map_err(|error| format!("初始化安全 HTTP 客户端失败：{error}"))
}

pub async fn fetch_get_with_ssrf_guard(
    raw_url: &str,
    block_private_networks: bool,
    allowed_hosts: &[String],
    timeout_seconds: u64,
    max_content_bytes: usize,
    user_agent: &str,
) -> Result<SsrfFetchResponse, String> {
    let mut current_url = raw_url.trim().to_string();
    for _hop in 0..=MAX_REDIRECT_HOPS {
        let validated =
            validate_outbound_url(&current_url, block_private_networks, allowed_hosts).await?;
        let client = build_pinned_client(&validated, timeout_seconds, Some(user_agent))?;
        let mut response = client
            .get(validated.url.clone())
            .send()
            .await
            .map_err(|error| format!("抓取网页失败：{error}"))?;
        let status = response.status();
        if status.is_redirection() {
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(|| "网页重定向响应缺少 Location 地址。".to_string())?;
            let next_url = validated
                .url
                .join(location)
                .map_err(|error| format!("解析网页重定向地址失败：{error}"))?;
            current_url = next_url.to_string();
            continue;
        }
        if !status.is_success() {
            return Err(format!("抓取网页返回异常状态码（HTTP {}）。", status.as_u16()));
        }
        if let Some(content_length) = response.content_length()
            && content_length as usize > max_content_bytes
        {
            return Err(format!("网页响应体超出上限（{max_content_bytes} 字节）。"));
        }
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mut body = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|error| format!("读取网页响应内容失败：{error}"))?
        {
            if body.len() + chunk.len() > max_content_bytes {
                return Err(format!("网页响应体超出上限（{max_content_bytes} 字节）。"));
            }
            body.extend_from_slice(&chunk);
        }
        return Ok(SsrfFetchResponse {
            final_url: validated.url.to_string(),
            status,
            content_type,
            body,
        });
    }
    Err("网页重定向次数超过限制，已中止抓取。".to_string())
}

pub async fn post_json_with_ssrf_guard(
    raw_url: &str,
    headers: &[(String, String)],
    payload: &Value,
    block_private_networks: bool,
    allowed_hosts: &[String],
    timeout_seconds: u64,
) -> Result<(StatusCode, String), String> {
    let validated = validate_outbound_url(raw_url, block_private_networks, allowed_hosts).await?;
    let client = build_pinned_client(&validated, timeout_seconds, None)?;
    let mut request = client.post(validated.url.clone()).json(payload);
    for (header_name, header_value) in headers {
        request = request.header(header_name.as_str(), header_value.as_str());
    }
    let response = request
        .send()
        .await
        .map_err(|error| format!("请求外部知识库接口失败：{error}"))?;
    let status = response.status();
    if status.is_redirection() {
        return Err("外部知识库接口不允许重定向，请配置最终目标地址。".to_string());
    }
    let body = response
        .text()
        .await
        .map_err(|error| format!("读取外部知识库响应失败：{error}"))?;
    Ok((status, body))
}

pub fn resolve_uploads_root(data_directory: Option<&Path>) -> Result<PathBuf, String> {
    let base_directory = if let Some(directory) = data_directory {
        directory.to_path_buf()
    } else if let Ok(configured) = std::env::var("PLUGIN_STORAGE_DIR") {
        let trimmed = configured.trim();
        if trimmed.is_empty() {
            std::env::temp_dir()
        } else {
            PathBuf::from(trimmed)
        }
    } else {
        std::env::temp_dir()
    };
    let root = base_directory.join("knowledge_uploads");
    std::fs::create_dir_all(&root)
        .map_err(|error| format!("创建上传根目录失败：{error}"))?;
    std::fs::canonicalize(&root)
        .map_err(|error| format!("规范化上传根目录失败：{error}"))
}

pub fn sanitize_filename(raw_filename: &str) -> String {
    let basename = raw_filename
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("untitled.txt");
    let mut sanitized = String::with_capacity(basename.len());
    for character in basename.chars() {
        let allowed = character.is_ascii_alphanumeric()
            || matches!(character, '.' | '_' | '-')
            || ('\u{4e00}'..='\u{9fff}').contains(&character);
        if allowed {
            sanitized.push(character);
        } else {
            sanitized.push('_');
        }
    }
    let trimmed = sanitized.trim_matches(['.', '_']);
    if trimmed.is_empty() {
        "untitled.txt".to_string()
    } else {
        trimmed.to_string()
    }
}

pub fn sanitize_scope(raw_scope: &str) -> String {
    let filtered: String = raw_scope
        .trim()
        .chars()
        .filter(|character| character.is_ascii_alphanumeric() || matches!(*character, '-' | '_'))
        .collect();
    if filtered.is_empty() {
        "staging".to_string()
    } else {
        filtered
    }
}

pub fn validate_relative_storage_path(relative_path: &str) -> Result<PathBuf, String> {
    let raw = relative_path.trim();
    if raw.is_empty() || raw.contains('\0') || raw.contains('\\') || raw.starts_with('/') {
        return Err("非法的知识库文件路径。".to_string());
    }
    let mut validated = PathBuf::new();
    for component in Path::new(raw).components() {
        match component {
            Component::Normal(segment) => {
                let text = segment.to_string_lossy();
                if text.is_empty() || text == "." || text == ".." {
                    return Err("非法的知识库文件路径。".to_string());
                }
                validated.push(segment);
            }
            Component::CurDir
            | Component::ParentDir
            | Component::RootDir
            | Component::Prefix(_) => {
                return Err("非法的知识库文件路径。".to_string());
            }
        }
    }
    if validated.as_os_str().is_empty() {
        return Err("非法的知识库文件路径。".to_string());
    }
    Ok(validated)
}

pub fn resolve_stored_file(root: &Path, relative_path: &str) -> Result<PathBuf, String> {
    let canonical_root = std::fs::canonicalize(root)
        .map_err(|error| format!("上传根目录不可访问：{error}"))?;
    let validated_relative = validate_relative_storage_path(relative_path)?;
    let candidate = canonical_root.join(&validated_relative);
    let canonical_target = std::fs::canonicalize(&candidate)
        .map_err(|_| "知识库原始文件不存在或已被清理。".to_string())?;
    if !canonical_target.starts_with(&canonical_root) || canonical_target == canonical_root {
        return Err("知识库文件路径越界。".to_string());
    }
    if !canonical_target.is_file() {
        return Err("知识库原始文件不存在或已被清理。".to_string());
    }
    Ok(canonical_target)
}

pub fn save_uploaded_file_bytes(
    root: &Path,
    dataset_scope: &str,
    raw_filename: &str,
    bytes: &[u8],
) -> Result<SavedUploadInfo, String> {
    let canonical_root = std::fs::canonicalize(root)
        .map_err(|error| format!("上传根目录不可访问：{error}"))?;
    let safe_scope = sanitize_scope(dataset_scope);
    let file_id = Uuid::now_v7().to_string();
    let safe_name = sanitize_filename(raw_filename);
    let extension = safe_name
        .rsplit_once('.')
        .map(|(_, suffix)| format!(".{}", suffix.to_ascii_lowercase()))
        .unwrap_or_default();
    let relative_path = format!("{safe_scope}/{file_id}/{safe_name}");
    let validated_relative = validate_relative_storage_path(&relative_path)?;
    let target_path = canonical_root.join(&validated_relative);
    let parent_directory = target_path
        .parent()
        .ok_or_else(|| "无法解析上传文件目标目录。".to_string())?;
    std::fs::create_dir_all(parent_directory)
        .map_err(|error| format!("创建上传目录失败：{error}"))?;
    let canonical_parent = std::fs::canonicalize(parent_directory)
        .map_err(|error| format!("校验上传目录失败：{error}"))?;
    if !canonical_parent.starts_with(&canonical_root) {
        return Err("上传文件路径越界。".to_string());
    }
    std::fs::write(&target_path, bytes)
        .map_err(|error| format!("保存上传文件失败：{error}"))?;
    let _ = resolve_stored_file(&canonical_root, &relative_path)?;
    Ok(SavedUploadInfo {
        file_id,
        file_name: safe_name,
        relative_path,
        extension,
        size_bytes: bytes.len(),
    })
}

pub fn delete_stored_file(root: &Path, relative_path: &str) {
    if relative_path.trim().is_empty() {
        return;
    }
    let Ok(canonical_root) = std::fs::canonicalize(root) else {
        return;
    };
    let Ok(file_path) = resolve_stored_file(&canonical_root, relative_path) else {
        return;
    };
    let _ = std::fs::remove_file(&file_path);
    if let Some(parent_directory) = file_path.parent()
        && parent_directory != canonical_root
        && parent_directory.starts_with(&canonical_root)
    {
        let _ = std::fs::remove_dir(parent_directory);
    }
}
