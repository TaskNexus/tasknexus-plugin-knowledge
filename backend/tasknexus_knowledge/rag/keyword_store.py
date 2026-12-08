from __future__ import annotations

from collections import Counter
import math
import re

from django.db.models import Q

from ..models import KnowledgeKeywordIndex, KnowledgeSegment


STOPWORDS = frozenset(
    {
        "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个", "上", "也",
        "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好", "自己", "这", "那",
        "为", "之", "与", "及", "或", "等", "中", "对", "将", "把", "被", "从", "而", "但", "并",
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
        "not", "but", "you", "your", "can", "will", "into", "about", "what", "how", "when", "where",
    }
)

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")


def tokenize_text(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    try:
        import jieba

        raw_tokens = list(jieba.lcut_for_search(text))
    except Exception:
        raw_tokens = TOKEN_PATTERN.findall(text)

    tokens: list[str] = []
    for token in raw_tokens:
        normalized = token.strip().lower()
        if not normalized or normalized in STOPWORDS:
            continue
        if len(normalized) == 1 and not re.match(r"[\u4e00-\u9fff]", normalized):
            continue
        if re.match(r"^[^\w\u4e00-\u9fff]+$", normalized):
            continue
        tokens.append(normalized[:128])
    return tokens


def extract_keywords(text: str, *, max_keywords: int = 10) -> list[str]:
    if not text or not text.strip():
        return []
    try:
        import jieba.analyse

        tags = jieba.analyse.extract_tags(text, topK=max_keywords)
        cleaned = [
            tag.strip().lower()[:128]
            for tag in tags
            if tag and tag.strip().lower() not in STOPWORDS
        ]
        if cleaned:
            return list(dict.fromkeys(cleaned))[:max_keywords]
    except Exception:
        pass
    counts = Counter(tokenize_text(text))
    return [word for word, _ in counts.most_common(max_keywords)]


def index_segment_keywords(segment: KnowledgeSegment, *, explicit_keywords: list[str] | None = None) -> list[str]:
    KnowledgeKeywordIndex.objects.filter(segment=segment).delete()
    combined_text = f"{segment.content}\n{segment.answer}".strip()
    tokens = tokenize_text(combined_text)
    frequencies = Counter(tokens)

    chosen_keywords = (
        [str(item).strip().lower()[:128] for item in explicit_keywords if str(item).strip()]
        if explicit_keywords is not None
        else extract_keywords(combined_text, max_keywords=12)
    )
    for keyword in chosen_keywords:
        frequencies[keyword] = max(frequencies.get(keyword, 0), 2)

    rows = [
        KnowledgeKeywordIndex(
            dataset_id=segment.dataset_id,
            document_id=segment.document_id,
            segment_id=segment.id,
            keyword=term,
            term_frequency=count,
        )
        for term, count in frequencies.most_common(80)
    ]
    if rows:
        KnowledgeKeywordIndex.objects.bulk_create(rows, batch_size=200)
    return chosen_keywords


def delete_document_keywords(dataset_id: str, document_id: str) -> None:
    KnowledgeKeywordIndex.objects.filter(dataset_id=dataset_id, document_id=document_id).delete()


def search_by_bm25(
    dataset_id: str,
    query: str,
    *,
    top_k: int = 4,
    score_threshold: float | None = None,
    document_ids_filter: list[str] | None = None,
) -> list[dict]:
    query_terms = list(dict.fromkeys(tokenize_text(query)))
    if not query_terms:
        return []
    if document_ids_filter is not None and not document_ids_filter:
        return []

    segment_qs = KnowledgeSegment.objects.filter(
        dataset_id=dataset_id,
        enabled=True,
        status=KnowledgeSegment.STATUS_COMPLETED,
        document__enabled=True,
        document__archived=False,
    )
    if document_ids_filter is not None:
        segment_qs = segment_qs.filter(document_id__in=document_ids_filter)

    total_segments = segment_qs.count()
    if total_segments == 0:
        return []

    index_qs = KnowledgeKeywordIndex.objects.filter(
        dataset_id=dataset_id,
        keyword__in=query_terms,
        segment__enabled=True,
        segment__status=KnowledgeSegment.STATUS_COMPLETED,
        document__enabled=True,
        document__archived=False,
    )
    if document_ids_filter is not None:
        index_qs = index_qs.filter(document_id__in=document_ids_filter)

    entries = list(index_qs.values_list("segment_id", "keyword", "term_frequency"))
    if not entries:
        fallback_query = Q()
        for term in query_terms[:6]:
            fallback_query |= Q(content__icontains=term) | Q(answer__icontains=term)
        matched_segments = list(segment_qs.filter(fallback_query)[: max(1, int(top_k))])
        return [
            {
                "segment_id": str(segment.id),
                "document_id": str(segment.document_id),
                "index_node_id": segment.index_node_id,
                "content": segment.content,
                "score": 0.35,
            }
            for segment in matched_segments
            if score_threshold is None or 0.35 >= float(score_threshold)
        ]

    doc_freq: Counter[str] = Counter()
    seg_term_freqs: dict[str, dict[str, int]] = {}
    for segment_id, keyword, term_frequency in entries:
        seg_key = str(segment_id)
        if seg_key not in seg_term_freqs:
            seg_term_freqs[seg_key] = {}
        seg_term_freqs[seg_key][keyword] = int(term_frequency)
        doc_freq[keyword] += 1

    candidate_segments = {
        str(segment.id): segment
        for segment in segment_qs.filter(id__in=list(seg_term_freqs.keys()))
    }
    if not candidate_segments:
        return []

    avg_length = sum(max(1, seg.word_count) for seg in candidate_segments.values()) / len(candidate_segments)
    k1 = 1.5
    b = 0.75

    raw_scores: dict[str, float] = {}
    for seg_key, term_map in seg_term_freqs.items():
        segment = candidate_segments.get(seg_key)
        if segment is None:
            continue
        doc_len = max(1, segment.word_count)
        score = 0.0
        for term, tf in term_map.items():
            df = doc_freq[term]
            idf = math.log((total_segments - df + 0.5) / (df + 0.5) + 1.0)
            numerator = tf * (k1 + 1.0)
            denominator = tf + k1 * (1.0 - b + b * (doc_len / max(1.0, avg_length)))
            score += idf * (numerator / denominator)
        raw_scores[seg_key] = score

    max_raw = max(raw_scores.values()) if raw_scores else 1.0
    normalizer = max(max_raw, 1.0)

    ranked = sorted(raw_scores.items(), key=lambda item: item[1], reverse=True)
    results: list[dict] = []
    for seg_key, raw_score in ranked:
        normalized_score = min(1.0, raw_score / (normalizer + 0.25) * 1.15)
        if score_threshold is not None and normalized_score < float(score_threshold):
            continue
        segment = candidate_segments[seg_key]
        results.append(
            {
                "segment_id": seg_key,
                "document_id": str(segment.document_id),
                "index_node_id": segment.index_node_id,
                "content": segment.content,
                "score": round(normalized_score, 6),
            }
        )
        if len(results) >= max(1, int(top_k)):
            break
    return results
