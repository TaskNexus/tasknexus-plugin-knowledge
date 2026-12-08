from __future__ import annotations

from typing import Any

import httpx

from ..config_schema import resolve_rerank_provider


def rerank_by_weights(
    vector_candidates: list[dict[str, Any]],
    keyword_candidates: list[dict[str, Any]],
    *,
    vector_weight: float = 0.7,
    keyword_weight: float = 0.3,
    top_k: int = 4,
    score_threshold: float | None = None,
) -> list[dict[str, Any]]:
    total_weight = float(vector_weight) + float(keyword_weight)
    if total_weight <= 0:
        v_weight, k_weight = 0.7, 0.3
    else:
        v_weight = float(vector_weight) / total_weight
        k_weight = float(keyword_weight) / total_weight

    merged: dict[str, dict[str, Any]] = {}
    for item in vector_candidates:
        key = str(item["index_node_id"])
        entry = merged.setdefault(
            key,
            {
                **item,
                "vector_score": 0.0,
                "keyword_score": 0.0,
            },
        )
        entry["vector_score"] = max(entry["vector_score"], float(item.get("score") or 0.0))

    for item in keyword_candidates:
        key = str(item["index_node_id"])
        entry = merged.setdefault(
            key,
            {
                **item,
                "vector_score": 0.0,
                "keyword_score": 0.0,
            },
        )
        entry["keyword_score"] = max(entry["keyword_score"], float(item.get("score") or 0.0))

    scored: list[dict[str, Any]] = []
    for entry in merged.values():
        combined_score = v_weight * entry["vector_score"] + k_weight * entry["keyword_score"]
        if score_threshold is not None and combined_score < float(score_threshold):
            continue
        entry["score"] = round(combined_score, 6)
        scored.append(entry)

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[: max(1, int(top_k))]


def rerank_by_model(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    provider_id: str,
    model_name: str = "",
    top_k: int = 4,
    score_threshold: float | None = None,
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    deduped: list[dict[str, Any]] = []
    seen_nodes: set[str] = set()
    for item in candidates:
        node_key = str(item["index_node_id"])
        if node_key not in seen_nodes:
            seen_nodes.add(node_key)
            deduped.append(dict(item))

    config = resolve_rerank_provider(provider_id, model_name)
    base_url = config["base_url"].rstrip("/")
    endpoint = base_url if base_url.endswith("/rerank") else f"{base_url}/rerank"
    headers = {"Content-Type": "application/json"}
    if config.get("api_key"):
        headers["Authorization"] = f"Bearer {config['api_key']}"

    payload = {
        "model": config["model"],
        "query": query,
        "documents": [item["content"] for item in deduped],
        "top_n": min(len(deduped), max(1, int(top_k))),
    }
    try:
        with httpx.Client(timeout=int(config.get("timeout_seconds") or 30)) as client:
            response = client.post(endpoint, headers=headers, json=payload)
    except Exception as exc:
        raise RuntimeError(f"请求 Rerank 模型接口失败：{exc}") from exc
    if response.status_code >= 400:
        raise RuntimeError(f"Rerank 接口返回异常（HTTP {response.status_code}）：{response.text[:300]}")

    body = response.json()
    raw_results = body.get("results") or body.get("data") or []
    ranked: list[dict[str, Any]] = []
    for result in raw_results:
        index = int(result.get("index", -1))
        if index < 0 or index >= len(deduped):
            continue
        score = float(result.get("relevance_score", result.get("score", 0.0)))
        if score_threshold is not None and score < float(score_threshold):
            continue
        entry = dict(deduped[index])
        entry["score"] = round(score, 6)
        ranked.append(entry)

    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[: max(1, int(top_k))]
