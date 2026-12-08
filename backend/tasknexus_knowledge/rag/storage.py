from __future__ import annotations

import os
from pathlib import Path
import re
import uuid


SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._\u4e00-\u9fff-]+")


def get_knowledge_files_root() -> Path:
    configured = str(os.environ.get("PLUGIN_STORAGE_DIR") or "").strip()
    if configured:
        root = Path(configured).resolve() / "knowledge_files"
    else:
        root = Path("/tmp/tasknexus_knowledge_files").resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def sanitize_filename(filename: str) -> str:
    basename = Path(str(filename or "untitled.txt")).name
    cleaned = SAFE_FILENAME_PATTERN.sub("_", basename).strip("._")
    return cleaned or "untitled.txt"


def save_uploaded_file(uploaded_file, *, dataset_scope: str = "staging") -> dict:
    root = get_knowledge_files_root()
    file_id = str(uuid.uuid4())
    safe_name = sanitize_filename(getattr(uploaded_file, "name", "document.txt"))
    relative_path = f"{dataset_scope}/{file_id}/{safe_name}"
    target_path = (root / relative_path).resolve()
    target_path.relative_to(root)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    size_bytes = 0
    with target_path.open("wb") as handle:
        for chunk in uploaded_file.chunks():
            handle.write(chunk)
            size_bytes += len(chunk)

    return {
        "file_id": file_id,
        "file_name": safe_name,
        "relative_path": relative_path,
        "extension": target_path.suffix.lower(),
        "size_bytes": size_bytes,
    }


def resolve_stored_file(relative_path: str) -> Path:
    normalized = str(relative_path or "").replace("\\", "/").lstrip("/")
    if not normalized or ".." in normalized.split("/"):
        raise ValueError("非法的知识库文件路径。")
    root = get_knowledge_files_root()
    resolved = (root / normalized).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("知识库文件路径越界。") from exc
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError("知识库原始文件不存在或已被清理。")
    return resolved


def delete_stored_file(relative_path: str) -> None:
    if not relative_path:
        return
    try:
        file_path = resolve_stored_file(relative_path)
    except (ValueError, FileNotFoundError):
        return
    file_path.unlink(missing_ok=True)
    parent = file_path.parent
    if parent != get_knowledge_files_root():
        try:
            parent.rmdir()
        except OSError:
            return
