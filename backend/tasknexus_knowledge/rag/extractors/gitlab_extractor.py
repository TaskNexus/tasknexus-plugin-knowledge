from __future__ import annotations

from typing import Any

from plugin_system.sdk.services import get_service


def extract_from_gitlab(
    *,
    project,
    repository_id: int | str,
    file_path: str,
    ref: str = "",
) -> dict[str, Any]:
    gitlab_repos = get_service("gitlab.repositories")
    if not isinstance(gitlab_repos, dict) or not callable(gitlab_repos.get("get_file_content")):
        raise RuntimeError("未检测到 GitLab 插件的仓库文档服务（gitlab.repositories），请确认已安装并启用最新版 GitLab 插件。")
    result = gitlab_repos["get_file_content"](
        project=project,
        repository_id=repository_id,
        file_path=file_path,
        ref=ref,
    )
    content = str(result.get("content") or "").strip()
    if not content:
        raise ValueError(f"GitLab 文件 {file_path} 内容为空，无法建立索引。")
    return {
        "title": str(result.get("file_name") or file_path.rsplit("/", 1)[-1]),
        "texts": [content],
        "source_meta": {
            "repository_id": repository_id,
            "file_path": file_path,
            "ref": str(result.get("ref") or ref),
            "commit_id": str(result.get("last_commit_id") or ""),
        },
    }
