from __future__ import annotations

import hashlib
import re
from typing import Any
import uuid


DEFAULT_SEPARATORS = ["\n\n", "\n", "。", ". ", " ", ""]


def estimate_token_count(text: str) -> int:
    if not text:
        return 0
    chinese_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    other_chars = max(0, len(text) - chinese_chars)
    return max(1, chinese_chars + (other_chars + 3) // 4)


def compute_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def decode_separator(raw_separator: str) -> str:
    if not raw_separator:
        return ""
    return (
        raw_separator.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\t", "\t")
    )


class FixedRecursiveTextSplitter:
    def __init__(
        self,
        *,
        fixed_separator: str = "\n\n",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        separators: list[str] | None = None,
    ):
        self.fixed_separator = decode_separator(fixed_separator)
        self.chunk_size = max(50, int(chunk_size or 500))
        self.chunk_overlap = max(0, min(int(chunk_overlap or 0), self.chunk_size - 1))
        self.separators = list(separators or DEFAULT_SEPARATORS)

    def split_text(self, text: str) -> list[str]:
        if not text or not text.strip():
            return []
        initial_parts = text.split(self.fixed_separator) if self.fixed_separator else [text]
        final_chunks: list[str] = []
        pending_parts: list[str] = []
        pending_length = 0
        joiner = self.fixed_separator or ""

        def flush_pending() -> None:
            nonlocal pending_parts, pending_length
            if pending_parts:
                merged = self._merge_splits(pending_parts, joiner)
                final_chunks.extend(merged)
                pending_parts = []
                pending_length = 0

        for part in initial_parts:
            stripped = part.strip()
            if not stripped:
                continue
            if len(stripped) > self.chunk_size:
                flush_pending()
                final_chunks.extend(self._recursive_split(stripped, self.separators))
            else:
                if pending_length + len(stripped) + len(joiner) > self.chunk_size and pending_parts:
                    flush_pending()
                pending_parts.append(stripped)
                pending_length += len(stripped) + len(joiner)
        flush_pending()

        cleaned_chunks: list[str] = []
        for chunk in final_chunks:
            normalized = chunk.strip()
            if normalized.startswith(".") or normalized.startswith("。"):
                normalized = normalized[1:].strip()
            if normalized:
                cleaned_chunks.append(normalized)
        return cleaned_chunks

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        chosen_separator = ""
        remaining_separators: list[str] = []
        for index, candidate in enumerate(separators):
            if candidate == "":
                chosen_separator = ""
                remaining_separators = []
                break
            if candidate in text:
                chosen_separator = candidate
                remaining_separators = separators[index + 1 :]
                break

        if not chosen_separator:
            return self._split_by_characters(text)

        raw_parts = re.split(r" +", text) if chosen_separator == " " else text.split(chosen_separator)
        parts = [part for part in raw_parts if part and part.strip()]
        good_splits: list[str] = []
        results: list[str] = []

        for part in parts:
            if len(part) <= self.chunk_size:
                good_splits.append(part)
            else:
                if good_splits:
                    results.extend(self._merge_splits(good_splits, chosen_separator))
                    good_splits = []
                if remaining_separators:
                    results.extend(self._recursive_split(part, remaining_separators))
                else:
                    results.extend(self._split_by_characters(part))

        if good_splits:
            results.extend(self._merge_splits(good_splits, chosen_separator))
        return results

    def _merge_splits(self, splits: list[str], separator: str) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        current_length = 0
        separator_length = len(separator)

        for item in splits:
            item_length = len(item)
            added_length = item_length + (separator_length if current else 0)
            if current and current_length + added_length > self.chunk_size:
                joined = separator.join(current).strip()
                if joined:
                    chunks.append(joined)
                while current and (
                    current_length > self.chunk_overlap
                    or (current_length + item_length + separator_length > self.chunk_size and current_length > 0)
                ):
                    removed = current.pop(0)
                    current_length -= len(removed) + (separator_length if current else 0)
            current.append(item)
            current_length += item_length + (separator_length if len(current) > 1 else 0)

        if current:
            joined = separator.join(current).strip()
            if joined:
                chunks.append(joined)
        return chunks

    def _split_by_characters(self, text: str) -> list[str]:
        chunks: list[str] = []
        step = max(1, self.chunk_size - self.chunk_overlap)
        start = 0
        text_length = len(text)
        while start < text_length:
            piece = text[start : start + self.chunk_size].strip()
            if piece:
                chunks.append(piece)
            if start + self.chunk_size >= text_length:
                break
            start += step
        return chunks


def normalize_process_rule(raw_rule: dict[str, Any] | None, *, doc_form: str = "text_model") -> dict[str, Any]:
    rule_input = raw_rule if isinstance(raw_rule, dict) else {}
    default_mode = "hierarchical" if doc_form == "hierarchical_model" else "automatic"
    mode = str(rule_input.get("mode") or default_mode).strip()
    if mode not in {"automatic", "custom", "hierarchical"}:
        mode = default_mode

    rules_in = rule_input.get("rules") if isinstance(rule_input.get("rules"), dict) else {}
    pre_rules = rules_in.get("pre_processing_rules")
    if not isinstance(pre_rules, list) or not pre_rules:
        pre_rules = [
            {"id": "remove_extra_spaces", "enabled": True},
            {"id": "remove_urls_emails", "enabled": False},
        ]

    seg_in = rules_in.get("segmentation") if isinstance(rules_in.get("segmentation"), dict) else {}
    max_tokens = max(50, min(8000, int(seg_in.get("max_tokens") or 500)))
    chunk_overlap = max(0, min(max_tokens - 1, int(seg_in.get("chunk_overlap") or 50)))
    separator = str(seg_in.get("separator") if seg_in.get("separator") is not None else "\n\n")

    parent_mode = str(rules_in.get("parent_mode") or "paragraph").strip()
    if parent_mode not in {"paragraph", "full_doc"}:
        parent_mode = "paragraph"

    sub_in = rules_in.get("subchunk_segmentation") if isinstance(rules_in.get("subchunk_segmentation"), dict) else {}
    sub_max_tokens = max(50, min(4000, int(sub_in.get("max_tokens") or 200)))
    sub_overlap = max(0, min(sub_max_tokens - 1, int(sub_in.get("chunk_overlap") or 20)))
    sub_separator = str(sub_in.get("separator") if sub_in.get("separator") is not None else "\n")

    return {
        "mode": mode,
        "rules": {
            "pre_processing_rules": [
                {"id": str(item.get("id") or ""), "enabled": bool(item.get("enabled"))}
                for item in pre_rules
                if isinstance(item, dict) and item.get("id")
            ],
            "segmentation": {
                "separator": separator,
                "max_tokens": max_tokens,
                "chunk_overlap": chunk_overlap,
            },
            "parent_mode": parent_mode,
            "subchunk_segmentation": {
                "separator": sub_separator,
                "max_tokens": sub_max_tokens,
                "chunk_overlap": sub_overlap,
            },
        },
    }


def split_into_chunks(
    extracted_texts: list[str],
    *,
    doc_form: str,
    process_rule: dict[str, Any],
    qa_pairs: list[tuple[str, str]] | None = None,
    preview_limit: int | None = None,
) -> list[dict[str, Any]]:
    rules = process_rule["rules"]
    segmentation = rules["segmentation"]
    results: list[dict[str, Any]] = []

    if doc_form == "qa_model":
        pairs = list(qa_pairs or [])
        if not pairs:
            pairs = _parse_qa_from_text("\n\n".join(extracted_texts))
        for index, (question, answer) in enumerate(pairs, start=1):
            question_text = question.strip()
            answer_text = answer.strip()
            if not question_text:
                continue
            combined_for_hash = f"{question_text}\n{answer_text}"
            results.append(
                {
                    "position": index,
                    "content": question_text,
                    "answer": answer_text,
                    "word_count": len(question_text) + len(answer_text),
                    "tokens": estimate_token_count(combined_for_hash),
                    "index_node_id": str(uuid.uuid4()),
                    "index_node_hash": compute_text_hash(question_text),
                    "child_chunks": [],
                }
            )
            if preview_limit and len(results) >= preview_limit:
                break
        return results

    if doc_form == "hierarchical_model":
        parent_mode = rules.get("parent_mode", "paragraph")
        sub_config = rules["subchunk_segmentation"]
        child_splitter = FixedRecursiveTextSplitter(
            fixed_separator=sub_config["separator"],
            chunk_size=sub_config["max_tokens"],
            chunk_overlap=sub_config["chunk_overlap"],
        )
        if parent_mode == "full_doc":
            parent_texts = ["\n\n".join(part for part in extracted_texts if part.strip())]
        else:
            parent_splitter = FixedRecursiveTextSplitter(
                fixed_separator=segmentation["separator"],
                chunk_size=segmentation["max_tokens"],
                chunk_overlap=segmentation["chunk_overlap"],
            )
            parent_texts = []
            for block in extracted_texts:
                parent_texts.extend(parent_splitter.split_text(block))

        for index, parent_text in enumerate(parent_texts, start=1):
            cleaned_parent = parent_text.strip()
            if not cleaned_parent:
                continue
            raw_children = child_splitter.split_text(cleaned_parent)
            if not raw_children:
                raw_children = [cleaned_parent]
            children = [
                {
                    "position": child_index,
                    "content": child_content,
                    "word_count": len(child_content),
                    "index_node_id": str(uuid.uuid4()),
                    "index_node_hash": compute_text_hash(child_content),
                }
                for child_index, child_content in enumerate(raw_children, start=1)
            ]
            results.append(
                {
                    "position": index,
                    "content": cleaned_parent,
                    "answer": "",
                    "word_count": len(cleaned_parent),
                    "tokens": estimate_token_count(cleaned_parent),
                    "index_node_id": str(uuid.uuid4()),
                    "index_node_hash": compute_text_hash(cleaned_parent),
                    "child_chunks": children,
                }
            )
            if preview_limit and len(results) >= preview_limit:
                break
        return results

    splitter = FixedRecursiveTextSplitter(
        fixed_separator=segmentation["separator"],
        chunk_size=segmentation["max_tokens"],
        chunk_overlap=segmentation["chunk_overlap"],
    )
    position = 0
    for block in extracted_texts:
        for chunk in splitter.split_text(block):
            position += 1
            results.append(
                {
                    "position": position,
                    "content": chunk,
                    "answer": "",
                    "word_count": len(chunk),
                    "tokens": estimate_token_count(chunk),
                    "index_node_id": str(uuid.uuid4()),
                    "index_node_hash": compute_text_hash(chunk),
                    "child_chunks": [],
                }
            )
            if preview_limit and len(results) >= preview_limit:
                return results
    return results


def _parse_qa_from_text(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    blocks = re.split(r"\n{2,}", text.strip())
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        question_match = re.match(r"^(?:Q|问|Question)\s*[:：]\s*(.+)$", lines[0], re.IGNORECASE)
        if question_match:
            question = question_match.group(1).strip()
            answer_lines = []
            for line in lines[1:]:
                answer_match = re.match(r"^(?:A|答|Answer)\s*[:：]\s*(.+)$", line, re.IGNORECASE)
                answer_lines.append(answer_match.group(1).strip() if answer_match else line)
            pairs.append((question, "\n".join(answer_lines).strip()))
        else:
            pairs.append((lines[0], "\n".join(lines[1:]).strip()))
    return pairs
