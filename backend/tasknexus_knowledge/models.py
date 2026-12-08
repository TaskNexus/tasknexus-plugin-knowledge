from __future__ import annotations

import uuid

from django.db import models
from users.models import User


class KnowledgeDataset(models.Model):
    PROVIDER_VENDOR = "vendor"
    PROVIDER_EXTERNAL = "external"
    PROVIDER_CHOICES = [
        (PROVIDER_VENDOR, "内置知识库"),
        (PROVIDER_EXTERNAL, "外部知识库"),
    ]

    PERMISSION_ONLY_ME = "only_me"
    PERMISSION_PROJECT_MEMBERS = "project_members"
    PERMISSION_PARTIAL_MEMBERS = "partial_members"
    PERMISSION_CHOICES = [
        (PERMISSION_ONLY_ME, "仅自己"),
        (PERMISSION_PROJECT_MEMBERS, "本项目成员"),
        (PERMISSION_PARTIAL_MEMBERS, "指定成员"),
    ]

    TECHNIQUE_HIGH_QUALITY = "high_quality"
    TECHNIQUE_ECONOMY = "economy"
    TECHNIQUE_CHOICES = [
        (TECHNIQUE_HIGH_QUALITY, "高质量"),
        (TECHNIQUE_ECONOMY, "经济模式"),
    ]

    DOC_FORM_TEXT = "text_model"
    DOC_FORM_HIERARCHICAL = "hierarchical_model"
    DOC_FORM_QA = "qa_model"
    DOC_FORM_CHOICES = [
        (DOC_FORM_TEXT, "通用分段"),
        (DOC_FORM_HIERARCHICAL, "父子分段"),
        (DOC_FORM_QA, "Q&A 分段"),
    ]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project_id = models.IntegerField(db_index=True)
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True, default="")
    provider = models.CharField(max_length=32, choices=PROVIDER_CHOICES, default=PROVIDER_VENDOR)
    permission = models.CharField(
        max_length=32,
        choices=PERMISSION_CHOICES,
        default=PERMISSION_PROJECT_MEMBERS,
    )
    is_shared = models.BooleanField(default=False, db_index=True)
    indexing_technique = models.CharField(
        max_length=32,
        choices=TECHNIQUE_CHOICES,
        default=TECHNIQUE_ECONOMY,
    )
    doc_form = models.CharField(max_length=32, choices=DOC_FORM_CHOICES, default=DOC_FORM_TEXT)
    embedding_provider = models.CharField(max_length=128, blank=True, default="")
    embedding_model = models.CharField(max_length=255, blank=True, default="")
    vector_dimension = models.IntegerField(null=True, blank=True)
    retrieval_model = models.JSONField(default=dict, blank=True)
    built_in_field_enabled = models.BooleanField(default=False)
    enable_api = models.BooleanField(default=True)
    created_by = models.ForeignKey(User, on_delete=models.CASCADE, related_name="created_knowledge_datasets")
    updated_by = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="updated_knowledge_datasets",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        app_label = "knowledge"
        db_table = "knowledge_dataset"
        ordering = ["-updated_at"]
        indexes = [
            models.Index(fields=["project_id", "updated_at"], name="kb_dataset_project_upd_idx"),
            models.Index(fields=["is_shared", "updated_at"], name="kb_dataset_shared_upd_idx"),
        ]

    @property
    def normalized_retrieval_model(self) -> dict:
        default_method = (
            "hybrid_search"
            if self.indexing_technique == self.TECHNIQUE_HIGH_QUALITY
            else "keyword_search"
        )
        base = {
            "search_method": default_method,
            "reranking_enable": False,
            "reranking_mode": "weighted_score",
            "reranking_model": {
                "reranking_provider_name": "",
                "reranking_model_name": "",
            },
            "weights": {
                "vector_weight": 0.7,
                "keyword_weight": 0.3,
            },
            "top_k": 4,
            "score_threshold_enabled": False,
            "score_threshold": 0.5,
        }
        stored = self.retrieval_model or {}
        merged = {**base, **stored}
        if not merged.get("search_method"):
            merged["search_method"] = default_method
        if not merged.get("reranking_model"):
            merged["reranking_model"] = base["reranking_model"]
        if not merged.get("weights"):
            merged["weights"] = base["weights"]
        return merged


class KnowledgeDatasetPermission(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    dataset = models.ForeignKey(KnowledgeDataset, on_delete=models.CASCADE, related_name="member_permissions")
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="knowledge_dataset_permissions")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        app_label = "knowledge"
        db_table = "knowledge_dataset_permission"
        constraints = [
            models.UniqueConstraint(fields=["dataset", "user"], name="kb_dataset_perm_unique"),
        ]


class KnowledgeProcessRule(models.Model):
    MODE_AUTOMATIC = "automatic"
    MODE_CUSTOM = "custom"
    MODE_HIERARCHICAL = "hierarchical"
    MODE_CHOICES = [
        (MODE_AUTOMATIC, "自动"),
        (MODE_CUSTOM, "自定义"),
        (MODE_HIERARCHICAL, "父子分段"),
    ]

    DEFAULT_RULES = {
        "pre_processing_rules": [
            {"id": "remove_extra_spaces", "enabled": True},
            {"id": "remove_urls_emails", "enabled": False},
        ],
        "segmentation": {
            "separator": "\n\n",
            "max_tokens": 500,
            "chunk_overlap": 50,
        },
        "parent_mode": "paragraph",
        "subchunk_segmentation": {
            "separator": "\n",
            "max_tokens": 200,
            "chunk_overlap": 20,
        },
    }

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    dataset = models.ForeignKey(KnowledgeDataset, on_delete=models.CASCADE, related_name="process_rules")
    mode = models.CharField(max_length=32, choices=MODE_CHOICES, default=MODE_AUTOMATIC)
    rules = models.JSONField(default=dict, blank=True)
    created_by = models.ForeignKey(User, on_delete=models.CASCADE, related_name="created_knowledge_process_rules")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        app_label = "knowledge"
        db_table = "knowledge_process_rule"
        ordering = ["-created_at"]


class KnowledgeDocument(models.Model):
    SOURCE_UPLOAD_FILE = "upload_file"
    SOURCE_MANUAL_TEXT = "manual_text"
    SOURCE_FEISHU_DOC = "feishu_doc"
    SOURCE_GITLAB_REPO = "gitlab_repo"
    SOURCE_WEB_CRAWL = "web_crawl"
    SOURCE_CHOICES = [
        (SOURCE_UPLOAD_FILE, "本地文件"),
        (SOURCE_MANUAL_TEXT, "手动文本"),
        (SOURCE_FEISHU_DOC, "飞书文档"),
        (SOURCE_GITLAB_REPO, "GitLab 文档"),
        (SOURCE_WEB_CRAWL, "网页抓取"),
    ]

    STATUS_WAITING = "waiting"
    STATUS_PARSING = "parsing"
    STATUS_CLEANING = "cleaning"
    STATUS_SPLITTING = "splitting"
    STATUS_INDEXING = "indexing"
    STATUS_COMPLETED = "completed"
    STATUS_ERROR = "error"
    STATUS_PAUSED = "paused"
    STATUS_CHOICES = [
        (STATUS_WAITING, "排队中"),
        (STATUS_PARSING, "解析中"),
        (STATUS_CLEANING, "清洗中"),
        (STATUS_SPLITTING, "分段中"),
        (STATUS_INDEXING, "索引中"),
        (STATUS_COMPLETED, "已完成"),
        (STATUS_ERROR, "错误"),
        (STATUS_PAUSED, "已暂停"),
    ]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    dataset = models.ForeignKey(KnowledgeDataset, on_delete=models.CASCADE, related_name="documents")
    position = models.IntegerField(default=1)
    batch = models.CharField(max_length=64, db_index=True)
    name = models.CharField(max_length=255)
    data_source_type = models.CharField(max_length=32, choices=SOURCE_CHOICES, default=SOURCE_UPLOAD_FILE)
    data_source_info = models.JSONField(default=dict, blank=True)
    process_rule = models.ForeignKey(
        KnowledgeProcessRule,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="documents",
    )
    doc_form = models.CharField(max_length=32, default=KnowledgeDataset.DOC_FORM_TEXT)
    indexing_status = models.CharField(max_length=32, choices=STATUS_CHOICES, default=STATUS_WAITING, db_index=True)
    word_count = models.IntegerField(default=0)
    tokens = models.IntegerField(default=0)
    indexing_latency = models.FloatField(null=True, blank=True)
    enabled = models.BooleanField(default=True, db_index=True)
    archived = models.BooleanField(default=False, db_index=True)
    is_paused = models.BooleanField(default=False)
    error = models.TextField(blank=True, default="")
    doc_metadata = models.JSONField(default=dict, blank=True)
    content_hash = models.CharField(max_length=64, blank=True, default="")
    created_by = models.ForeignKey(User, on_delete=models.CASCADE, related_name="created_knowledge_documents")
    processing_started_at = models.DateTimeField(null=True, blank=True)
    parsing_completed_at = models.DateTimeField(null=True, blank=True)
    cleaning_completed_at = models.DateTimeField(null=True, blank=True)
    splitting_completed_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    last_synced_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        app_label = "knowledge"
        db_table = "knowledge_document"
        ordering = ["-created_at"]
        indexes = [
            models.Index(fields=["dataset", "indexing_status"], name="kb_doc_dataset_status_idx"),
            models.Index(fields=["dataset", "enabled", "archived"], name="kb_doc_dataset_active_idx"),
        ]

    @property
    def display_status(self) -> str:
        if self.indexing_status not in {self.STATUS_COMPLETED, self.STATUS_ERROR} and self.is_paused:
            return "paused"
        if self.indexing_status == self.STATUS_WAITING:
            return "queuing"
        if self.indexing_status in {
            self.STATUS_PARSING,
            self.STATUS_CLEANING,
            self.STATUS_SPLITTING,
            self.STATUS_INDEXING,
        }:
            return "indexing"
        if self.indexing_status == self.STATUS_ERROR:
            return "error"
        if self.indexing_status == self.STATUS_COMPLETED and self.archived:
            return "archived"
        if self.indexing_status == self.STATUS_COMPLETED and not self.enabled:
            return "disabled"
        return "available"


class KnowledgeSegment(models.Model):
    STATUS_WAITING = "waiting"
    STATUS_INDEXING = "indexing"
    STATUS_COMPLETED = "completed"
    STATUS_ERROR = "error"
    STATUS_CHOICES = [
        (STATUS_WAITING, "等待中"),
        (STATUS_INDEXING, "索引中"),
        (STATUS_COMPLETED, "已完成"),
        (STATUS_ERROR, "错误"),
    ]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    dataset = models.ForeignKey(KnowledgeDataset, on_delete=models.CASCADE, related_name="segments")
    document = models.ForeignKey(KnowledgeDocument, on_delete=models.CASCADE, related_name="segments")
    position = models.IntegerField(default=1)
    content = models.TextField()
    answer = models.TextField(blank=True, default="")
    word_count = models.IntegerField(default=0)
    tokens = models.IntegerField(default=0)
    keywords = models.JSONField(default=list, blank=True)
    index_node_id = models.CharField(max_length=64, db_index=True)
    index_node_hash = models.CharField(max_length=64)
    enabled = models.BooleanField(default=True, db_index=True)
    status = models.CharField(max_length=32, choices=STATUS_CHOICES, default=STATUS_WAITING)
    hit_count = models.IntegerField(default=0)
    error = models.TextField(blank=True, default="")
    created_by = models.ForeignKey(User, on_delete=models.CASCADE, related_name="created_knowledge_segments")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        app_label = "knowledge"
        db_table = "knowledge_segment"
        ordering = ["position", "created_at"]
        indexes = [
            models.Index(fields=["dataset", "index_node_id"], name="kb_seg_dataset_node_idx"),
            models.Index(fields=["document", "position"], name="kb_seg_doc_pos_idx"),
        ]


class KnowledgeChildChunk(models.Model):
    TYPE_AUTOMATIC = "automatic"
    TYPE_CUSTOMIZED = "customized"
    TYPE_CHOICES = [
        (TYPE_AUTOMATIC, "自动"),
        (TYPE_CUSTOMIZED, "自定义"),
    ]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    dataset = models.ForeignKey(KnowledgeDataset, on_delete=models.CASCADE, related_name="child_chunks")
    document = models.ForeignKey(KnowledgeDocument, on_delete=models.CASCADE, related_name="child_chunks")
    segment = models.ForeignKey(KnowledgeSegment, on_delete=models.CASCADE, related_name="child_chunks")
    position = models.IntegerField(default=1)
    content = models.TextField()
    word_count = models.IntegerField(default=0)
    index_node_id = models.CharField(max_length=64, db_index=True)
    index_node_hash = models.CharField(max_length=64)
    chunk_type = models.CharField(max_length=32, choices=TYPE_CHOICES, default=TYPE_AUTOMATIC)
    created_by = models.ForeignKey(User, on_delete=models.CASCADE, related_name="created_knowledge_child_chunks")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        app_label = "knowledge"
        db_table = "knowledge_child_chunk"
        ordering = ["position", "created_at"]
        indexes = [
            models.Index(fields=["dataset", "index_node_id"], name="kb_child_dataset_node_idx"),
            models.Index(fields=["segment", "position"], name="kb_child_seg_pos_idx"),
        ]


class KnowledgeEmbeddingCache(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    provider = models.CharField(max_length=128)
    model_name = models.CharField(max_length=255)
    content_hash = models.CharField(max_length=64)
    dimension = models.IntegerField()
    vector_bytes = models.BinaryField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        app_label = "knowledge"
        db_table = "knowledge_embedding_cache"
        constraints = [
            models.UniqueConstraint(
                fields=["provider", "model_name", "content_hash"],
                name="kb_embed_cache_unique",
            ),
        ]


class KnowledgeVectorEntry(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    dataset = models.ForeignKey(KnowledgeDataset, on_delete=models.CASCADE, related_name="vector_entries")
    document = models.ForeignKey(KnowledgeDocument, on_delete=models.CASCADE, related_name="vector_entries")
    segment_id = models.UUIDField(db_index=True)
    index_node_id = models.CharField(max_length=64, db_index=True)
    dimension = models.IntegerField()
    vector_bytes = models.BinaryField()
    content = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        app_label = "knowledge"
        db_table = "knowledge_vector_entry"
        constraints = [
            models.UniqueConstraint(fields=["dataset", "index_node_id"], name="kb_vector_dataset_node_unique"),
        ]
        indexes = [
            models.Index(fields=["dataset", "document"], name="kb_vector_dataset_doc_idx"),
        ]


class KnowledgeKeywordIndex(models.Model):
    id = models.BigAutoField(primary_key=True)
    dataset = models.ForeignKey(KnowledgeDataset, on_delete=models.CASCADE, related_name="keyword_entries")
    document = models.ForeignKey(KnowledgeDocument, on_delete=models.CASCADE, related_name="keyword_entries")
    segment = models.ForeignKey(KnowledgeSegment, on_delete=models.CASCADE, related_name="keyword_entries")
    keyword = models.CharField(max_length=128, db_index=True)
    term_frequency = models.IntegerField(default=1)

    class Meta:
        app_label = "knowledge"
        db_table = "knowledge_keyword_index"
        indexes = [
            models.Index(fields=["dataset", "keyword"], name="kb_kw_dataset_keyword_idx"),
            models.Index(fields=["segment"], name="kb_kw_segment_idx"),
        ]


class KnowledgeMetadataField(models.Model):
    TYPE_STRING = "string"
    TYPE_NUMBER = "number"
    TYPE_TIME = "time"
    TYPE_CHOICES = [
        (TYPE_STRING, "字符串"),
        (TYPE_NUMBER, "数字"),
        (TYPE_TIME, "时间"),
    ]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    dataset = models.ForeignKey(KnowledgeDataset, on_delete=models.CASCADE, related_name="metadata_fields")
    name = models.CharField(max_length=255)
    field_type = models.CharField(max_length=32, choices=TYPE_CHOICES, default=TYPE_STRING)
    created_by = models.ForeignKey(User, on_delete=models.CASCADE, related_name="created_knowledge_metadata_fields")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        app_label = "knowledge"
        db_table = "knowledge_metadata_field"
        constraints = [
            models.UniqueConstraint(fields=["dataset", "name"], name="kb_metadata_dataset_name_unique"),
        ]


class KnowledgeQueryLog(models.Model):
    SOURCE_HIT_TESTING = "hit_testing"
    SOURCE_AI_CHAT = "ai_chat"
    SOURCE_MCP = "mcp"
    SOURCE_API = "api"
    SOURCE_CHOICES = [
        (SOURCE_HIT_TESTING, "召回测试"),
        (SOURCE_AI_CHAT, "AI 对话"),
        (SOURCE_MCP, "MCP 检索"),
        (SOURCE_API, "开放 API"),
    ]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    dataset = models.ForeignKey(KnowledgeDataset, on_delete=models.CASCADE, related_name="query_logs")
    content = models.TextField()
    source = models.CharField(max_length=32, choices=SOURCE_CHOICES, default=SOURCE_HIT_TESTING)
    retrieval_params = models.JSONField(default=dict, blank=True)
    hit_count = models.IntegerField(default=0)
    latency_ms = models.IntegerField(default=0)
    created_by = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True, related_name="knowledge_queries")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        app_label = "knowledge"
        db_table = "knowledge_query_log"
        ordering = ["-created_at"]


class KnowledgeExternalApi(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project_id = models.IntegerField(null=True, blank=True, db_index=True)
    name = models.CharField(max_length=255)
    description = models.TextField(blank=True, default="")
    endpoint = models.CharField(max_length=1024)
    api_key_encrypted = models.TextField(blank=True, default="")
    created_by = models.ForeignKey(User, on_delete=models.CASCADE, related_name="created_knowledge_external_apis")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        app_label = "knowledge"
        db_table = "knowledge_external_api"
        ordering = ["-updated_at"]


class KnowledgeExternalBinding(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    dataset = models.OneToOneField(KnowledgeDataset, on_delete=models.CASCADE, related_name="external_binding")
    external_api = models.ForeignKey(KnowledgeExternalApi, on_delete=models.CASCADE, related_name="bindings")
    external_knowledge_id = models.CharField(max_length=512)
    created_by = models.ForeignKey(User, on_delete=models.CASCADE, related_name="created_knowledge_external_bindings")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        app_label = "knowledge"
        db_table = "knowledge_external_binding"


class KnowledgeMcpLease(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    lease_id = models.CharField(max_length=64, unique=True, db_index=True)
    token_hash = models.CharField(max_length=64, db_index=True)
    project_id = models.IntegerField(db_index=True)
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="knowledge_mcp_leases")
    dataset_ids = models.JSONField(default=list, blank=True)
    expires_at = models.DateTimeField(db_index=True)
    revoked = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        app_label = "knowledge"
        db_table = "knowledge_mcp_lease"
        ordering = ["-created_at"]
