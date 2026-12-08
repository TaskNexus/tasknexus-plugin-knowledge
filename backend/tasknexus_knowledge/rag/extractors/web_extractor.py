from __future__ import annotations

import ipaddress
import re
import socket
from typing import Any
from urllib.parse import urlparse

import httpx

from ...config_schema import get_runtime_global_config


def validate_crawl_url(url: str) -> str:
    cleaned = str(url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("网页地址必须以 http:// 或 https:// 开头且包含有效域名。")

    crawler_config = get_runtime_global_config(include_secrets=False)["web_crawler"]
    hostname = parsed.hostname.lower()
    allowed_hosts = set(crawler_config.get("allowed_hosts") or [])
    if hostname in allowed_hosts:
        return cleaned

    if crawler_config.get("block_private_networks", True):
        if hostname in {"localhost", "metadata.google.internal", "metadata"}:
            raise ValueError(f"禁止抓取受保护的内网主机：{hostname}。")
        try:
            infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        except socket.gaierror as exc:
            raise ValueError(f"无法解析目标域名 {hostname}：{exc}") from exc
        for info in infos:
            ip_text = info[4][0]
            ip_obj = ipaddress.ip_address(ip_text)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_reserved
                or ip_obj.is_multicast
                or ip_obj.is_unspecified
            ):
                raise ValueError(f"目标地址 {hostname} 解析为受限内网 IP（{ip_text}），已拒绝抓取。")
    return cleaned


def _strip_html(raw_html: str) -> tuple[str, str]:
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(raw_html, "html.parser")
        title_tag = soup.find("title")
        title = title_tag.get_text(strip=True) if title_tag else ""
        for tag in soup(["script", "style", "noscript", "nav", "footer", "aside", "svg"]):
            tag.decompose()
        main_node = soup.find("main") or soup.find("article") or soup.body or soup
        lines = [line.strip() for line in main_node.get_text(separator="\n").splitlines() if line.strip()]
        return title, "\n".join(lines)
    except ImportError:
        title_match = re.search(r"<title[^>]*>(.*?)</title>", raw_html, re.IGNORECASE | re.DOTALL)
        title = title_match.group(1).strip() if title_match else ""
        cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", raw_html, flags=re.IGNORECASE | re.DOTALL)
        cleaned = re.sub(r"<[^>]+>", "\n", cleaned)
        lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
        return title, "\n".join(lines)


def extract_from_web_url(url: str) -> dict[str, Any]:
    validated_url = validate_crawl_url(url)
    crawler_config = get_runtime_global_config(include_secrets=False)["web_crawler"]
    timeout_seconds = int(crawler_config.get("timeout_seconds") or 20)
    max_bytes = int(crawler_config.get("max_content_bytes") or 5 * 1024 * 1024)

    try:
        with httpx.Client(
            timeout=timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": "TaskNexusKnowledgeCrawler/1.0"},
        ) as client:
            response = client.get(validated_url)
            response.raise_for_status()
            if len(response.content) > max_bytes:
                raise ValueError(f"网页响应体超出上限（{max_bytes} 字节）。")
            final_url = str(response.url)
            if final_url != validated_url:
                validate_crawl_url(final_url)
            content_type = str(response.headers.get("content-type") or "").lower()
            raw_text = response.text
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"抓取网页失败：{exc}") from exc

    if "text/plain" in content_type or "text/markdown" in content_type:
        title = urlparse(validated_url).path.rsplit("/", 1)[-1] or urlparse(validated_url).hostname or validated_url
        body = raw_text.strip()
    else:
        parsed_title, body = _strip_html(raw_text)
        title = parsed_title or urlparse(validated_url).hostname or validated_url

    if not body:
        raise ValueError("网页正文为空，无法建立索引。")

    return {
        "title": title[:255],
        "texts": [body],
        "source_meta": {
            "url": validated_url,
            "content_type": content_type,
        },
    }
