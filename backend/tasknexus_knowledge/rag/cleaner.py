from __future__ import annotations

import re
from typing import Any


MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]*)\]\((https?://[^)]+)\)")
MARKDOWN_IMAGE_PATTERN = re.compile(r"!\[([^\]]*)\]\((https?://[^)]+)\)")
EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
URL_PATTERN = re.compile(r"https?://\S+")


def clean_text(text: str, process_rule: dict[str, Any] | None = None) -> str:
    cleaned = re.sub(r"<\|", "<", str(text or ""))
    cleaned = re.sub(r"\|>", ">", cleaned)
    cleaned = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F\ufffe]", "", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    rules = (process_rule or {}).get("rules") or {}
    pre_rules = rules.get("pre_processing_rules") or []
    for rule in pre_rules:
        rule_id = rule.get("id")
        if not rule.get("enabled"):
            continue
        if rule_id == "remove_extra_spaces":
            cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
            cleaned = re.sub(r"[\t\f\x20\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]{2,}", " ", cleaned)
        elif rule_id == "remove_urls_emails":
            placeholders: list[tuple[str, str, str]] = []

            def protect_image(match: re.Match[str]) -> str:
                token = f"__KB_MD_PLACEHOLDER_{len(placeholders)}__"
                placeholders.append(("image", match.group(1), match.group(2)))
                return token

            def protect_link(match: re.Match[str]) -> str:
                token = f"__KB_MD_PLACEHOLDER_{len(placeholders)}__"
                placeholders.append(("link", match.group(1), match.group(2)))
                return token

            cleaned = MARKDOWN_IMAGE_PATTERN.sub(protect_image, cleaned)
            cleaned = MARKDOWN_LINK_PATTERN.sub(protect_link, cleaned)
            cleaned = EMAIL_PATTERN.sub("", cleaned)
            cleaned = URL_PATTERN.sub("", cleaned)
            for index, (kind, label, url) in enumerate(placeholders):
                token = f"__KB_MD_PLACEHOLDER_{index}__"
                restored = f"![{label}]({url})" if kind == "image" else f"[{label}]({url})"
                cleaned = cleaned.replace(token, restored)

    return cleaned.strip()
