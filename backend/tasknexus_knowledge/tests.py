from __future__ import annotations

import hashlib
import json
from unittest.mock import MagicMock, patch

from django.test import TestCase
from plugin_system.models import PluginGlobalConfig
from projects.models import Project, ProjectMember
from rest_framework.test import APIClient
from users.models import PersonalAccessToken, User

from .config_schema import PLUGIN_ID
from .mcp_tools import build_knowledge_mcp_tools
from .models import (
    KnowledgeChildChunk,
    KnowledgeDataset,
    KnowledgeDatasetPermission,
    KnowledgeDocument,
    KnowledgeEmbeddingCache,
    KnowledgeExternalApi,
    KnowledgeMetadataField,
    KnowledgeQueryLog,
    KnowledgeSegment,
    KnowledgeVectorEntry,
)
from .rag.cleaner import clean_text
from .rag.extractors.web_extractor import validate_crawl_url
from .rag.indexing import index_document, preview_chunking
from .rag.retrieval import retrieve_dataset
from .services import create_mcp_lease, revoke_mcp_lease, verify_mcp_lease
from .stream_views import _dispatch_rpc_sync


class KnowledgePluginTests(TestCase):
    def setUp(self):
        self.owner = User.objects.create_user(username="kb_owner", password="pwd", platform_role="OWNER")
        self.dev_a = User.objects.create_user(username="kb_dev_a", password="pwd", platform_role="MEMBER")
        self.dev_b = User.objects.create_user(username="kb_dev_b", password="pwd", platform_role="MEMBER")
        self.project_a = Project.objects.create(name="Project Alpha", created_by=self.owner)
        self.project_b = Project.objects.create(name="Project Beta", created_by=self.owner)
        ProjectMember.objects.create(project=self.project_a, user=self.dev_a, role="DEVELOPER")
        ProjectMember.objects.create(project=self.project_b, user=self.dev_b, role="DEVELOPER")

        self.client_a = APIClient()
        self.client_a.force_authenticate(user=self.dev_a)
        self.client_b = APIClient()
        self.client_b.force_authenticate(user=self.dev_b)

    def test_clean_text_preserves_markdown_links_while_stripping_bare_urls_and_emails(self):
        rule = {
            "rules": {
                "pre_processing_rules": [
                    {"id": "remove_extra_spaces", "enabled": True},
                    {"id": "remove_urls_emails", "enabled": True},
                ]
            }
        }
        raw = "请参考 [架构文档](https://docs.example.com/arch)  以及\n\n\n裸链接 https://spam.example.com 联系 test@example.com"
        cleaned = clean_text(raw, rule)
        self.assertIn("[架构文档](https://docs.example.com/arch)", cleaned)
        self.assertNotIn("https://spam.example.com", cleaned)
        self.assertNotIn("test@example.com", cleaned)
        self.assertNotIn("\n\n\n", cleaned)

    def test_preview_chunking_supports_general_hierarchical_and_qa(self):
        text = "第一段关于任务调度引擎与工作流编排的核心架构说明。\n\n第二段介绍自动化测试真机池与 AI 助手集成流程。"
        general = preview_chunking(doc_form="text_model", process_rule=None, raw_text=text)
        self.assertEqual(general["total_segments"], 1)

        hierarchical = preview_chunking(
            doc_form="hierarchical_model",
            process_rule={
                "mode": "hierarchical",
                "rules": {
                    "parent_mode": "paragraph",
                    "segmentation": {"separator": "\n\n", "max_tokens": 50, "chunk_overlap": 0},
                    "subchunk_segmentation": {"separator": "。", "max_tokens": 50, "chunk_overlap": 0},
                },
            },
            raw_text=text,
        )
        self.assertGreaterEqual(hierarchical["total_segments"], 1)
        self.assertGreaterEqual(len(hierarchical["preview"][0]["child_chunks"]), 1)

        qa = preview_chunking(
            doc_form="qa_model",
            process_rule=None,
            raw_text="Q: 如何触发发版？\nA: 在工作流平台点击执行发版流水线。\n\nQ: 如何回滚？\nA: 选择上一稳定版本执行回滚节点。",
        )
        self.assertEqual(qa["total_segments"], 2)
        self.assertEqual(qa["preview"][0]["content"], "如何触发发版？")
        self.assertIn("执行发版流水线", qa["preview"][0]["answer"])

    def test_dataset_permissions_and_cross_project_sharing(self):
        create_resp = self.client_a.post(
            "/api/knowledge/datasets/",
            {
                "project_id": self.project_a.id,
                "name": "Alpha 内部规范",
                "indexing_technique": "economy",
                "permission": "project_members",
                "is_shared": False,
            },
            format="json",
        )
        self.assertEqual(create_resp.status_code, 201)
        dataset_id = create_resp.data["id"]

        list_b_private = self.client_b.get("/api/knowledge/datasets/")
        self.assertEqual(len(list_b_private.data), 0)
        detail_b_private = self.client_b.get(f"/api/knowledge/datasets/{dataset_id}/")
        self.assertEqual(detail_b_private.status_code, 403)

        share_resp = self.client_a.patch(
            f"/api/knowledge/datasets/{dataset_id}/",
            {"is_shared": True},
            format="json",
        )
        self.assertEqual(share_resp.status_code, 200)
        self.assertTrue(share_resp.data["is_shared"])

        list_b_shared = self.client_b.get("/api/knowledge/datasets/", {"scope": "shared"})
        self.assertEqual(len(list_b_shared.data), 1)
        self.assertEqual(list_b_shared.data[0]["id"], dataset_id)

        only_me_resp = self.client_a.patch(
            f"/api/knowledge/datasets/{dataset_id}/",
            {"permission": "only_me"},
            format="json",
        )
        self.assertEqual(only_me_resp.status_code, 200)
        self.assertEqual(self.client_b.get(f"/api/knowledge/datasets/{dataset_id}/").status_code, 403)

    def test_economy_indexing_hit_testing_metadata_and_segment_lifecycle(self):
        dataset = KnowledgeDataset.objects.create(
            project_id=self.project_a.id,
            name="运维手册",
            indexing_technique=KnowledgeDataset.TECHNIQUE_ECONOMY,
            doc_form=KnowledgeDataset.DOC_FORM_TEXT,
            built_in_field_enabled=True,
            created_by=self.dev_a,
        )
        KnowledgeMetadataField.objects.create(
            dataset=dataset,
            name="env",
            field_type="string",
            created_by=self.dev_a,
        )
        resp_prod = self.client_a.post(
            f"/api/knowledge/datasets/{dataset.id}/documents/create-by-text/",
            {
                "name": "生产发布指南.md",
                "text": "生产环境灰度发布需要先检查监控告警并执行金丝雀验证。",
                "sync": True,
            },
            format="json",
        )
        self.assertEqual(resp_prod.status_code, 201)
        doc_prod_id = resp_prod.data["documents"][0]["id"]

        resp_dev = self.client_a.post(
            f"/api/knowledge/datasets/{dataset.id}/documents/create-by-text/",
            {
                "name": "测试环境指南.md",
                "text": "测试环境灰度发布可以直接重置数据库并重启服务。",
                "sync": True,
            },
            format="json",
        )
        self.assertEqual(resp_dev.status_code, 201)
        doc_dev_id = resp_dev.data["documents"][0]["id"]

        meta_resp = self.client_a.post(
            f"/api/knowledge/datasets/{dataset.id}/documents/metadata/",
            {
                "operation_data": [
                    {"document_id": doc_prod_id, "metadata": {"env": "prod"}},
                    {"document_id": doc_dev_id, "metadata": {"env": "dev"}},
                ]
            },
            format="json",
        )
        self.assertEqual(meta_resp.status_code, 200)

        hit_resp = self.client_a.post(
            f"/api/knowledge/datasets/{dataset.id}/hit-testing/",
            {
                "query": "灰度发布 金丝雀验证",
                "metadata_filtering_conditions": {
                    "logical_operator": "and",
                    "conditions": [{"name": "env", "comparison_operator": "is", "value": "prod"}],
                },
            },
            format="json",
        )
        self.assertEqual(hit_resp.status_code, 200)
        records = hit_resp.data["records"]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["document_id"], doc_prod_id)
        self.assertEqual(KnowledgeQueryLog.objects.filter(dataset=dataset).count(), 1)

        seg_id = records[0]["segment_id"]
        self.assertEqual(KnowledgeSegment.objects.get(id=seg_id).hit_count, 1)

        disable_resp = self.client_a.patch(
            f"/api/knowledge/datasets/{dataset.id}/documents/{doc_prod_id}/segments/{seg_id}/",
            {"enabled": False},
            format="json",
        )
        self.assertEqual(disable_resp.status_code, 200)
        hit_after_disable = self.client_a.post(
            f"/api/knowledge/datasets/{dataset.id}/hit-testing/",
            {
                "query": "灰度发布",
                "metadata_filtering_conditions": {
                    "logical_operator": "and",
                    "conditions": [{"name": "env", "comparison_operator": "is", "value": "prod"}],
                },
            },
            format="json",
        )
        self.assertEqual(len(hit_after_disable.data["records"]), 0)

    def test_high_quality_parent_child_embedding_cache_and_hybrid_search(self):
        PluginGlobalConfig.objects.create(
            plugin_id=PLUGIN_ID,
            config={
                "vector_store": {"backend": "pg_builtin"},
                "embedding_providers": [
                    {
                        "id": "mock-embed",
                        "name": "Mock Embed",
                        "base_url": "https://embed.mock/v1",
                        "models": ["mock-v1"],
                        "batch_size": 16,
                        "timeout_seconds": 10,
                        "enabled": True,
                    }
                ],
                "default_embedding_provider": "mock-embed",
                "default_embedding_model": "mock-v1",
            },
            secrets={},
        )

        dataset = KnowledgeDataset.objects.create(
            project_id=self.project_a.id,
            name="父子向量库",
            indexing_technique=KnowledgeDataset.TECHNIQUE_HIGH_QUALITY,
            doc_form=KnowledgeDataset.DOC_FORM_HIERARCHICAL,
            embedding_provider="mock-embed",
            embedding_model="mock-v1",
            retrieval_model={
                "search_method": "hybrid_search",
                "reranking_mode": "weighted_score",
                "weights": {"vector_weight": 0.7, "keyword_weight": 0.3},
                "top_k": 3,
            },
            created_by=self.dev_a,
        )
        document = KnowledgeDocument.objects.create(
            dataset=dataset,
            position=1,
            batch="b1",
            name="架构设计.md",
            data_source_type=KnowledgeDocument.SOURCE_MANUAL_TEXT,
            data_source_info={
                "text": "第一父段落：TaskNexus 使用 PostgreSQL 持久化核心数据，并使用 Redis 做事件总线。\n\n第二父段落：游戏压测使用真机池和 WebSocket 桥接协议。"
            },
            doc_form=KnowledgeDataset.DOC_FORM_HIERARCHICAL,
            created_by=self.dev_a,
        )

        def fake_embed_post(url, headers=None, json=None):
            inputs = json["input"]
            data = []
            for index, text in enumerate(inputs):
                vec = [1.0, 0.0, 0.0, 0.0] if ("PostgreSQL" in text or "数据库" in text) else [0.0, 1.0, 0.0, 0.0]
                data.append({"index": index, "embedding": vec})
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"data": data}
            return resp

        with patch("httpx.Client.post", side_effect=fake_embed_post) as mock_post:
            index_document(str(document.id))
            self.assertEqual(mock_post.call_count, 1)
            self.assertGreater(KnowledgeChildChunk.objects.filter(document=document).count(), 0)
            self.assertGreater(KnowledgeVectorEntry.objects.filter(dataset=dataset).count(), 0)
            self.assertGreater(KnowledgeEmbeddingCache.objects.count(), 0)

            hits = retrieve_dataset(dataset=dataset, query="PostgreSQL 数据库", user=self.dev_a)
            self.assertGreaterEqual(len(hits), 1)
            self.assertIn("PostgreSQL", hits[0]["content"])
            self.assertGreaterEqual(len(hits[0]["child_chunks"]), 1)

            index_document(str(document.id))
            self.assertEqual(mock_post.call_count, 2)

    def test_public_dify_compatible_retrieval_and_external_client(self):
        dataset = KnowledgeDataset.objects.create(
            project_id=self.project_a.id,
            name="开放知识库",
            indexing_technique=KnowledgeDataset.TECHNIQUE_ECONOMY,
            enable_api=True,
            created_by=self.dev_a,
        )
        doc = KnowledgeDocument.objects.create(
            dataset=dataset,
            position=1,
            batch="b2",
            name="FAQ.md",
            data_source_type=KnowledgeDocument.SOURCE_MANUAL_TEXT,
            data_source_info={"text": "重置密码请联系 IT 管理员或通过飞书审批提交申请。"},
            created_by=self.dev_a,
        )
        index_document(str(doc.id))

        raw_pat = "tnpat_test_knowledge_public_token_12345"
        PersonalAccessToken.objects.create(
            user=self.dev_a,
            name="kb-public-test",
            token_hash=hashlib.sha256(raw_pat.encode("utf-8")).hexdigest(),
            token_last4=raw_pat[-4:],
        )

        pat_client = APIClient()
        resp = pat_client.post(
            "/api/public/knowledge/retrieval",
            {
                "knowledge_id": str(dataset.id),
                "query": "飞书审批 重置密码",
                "retrieval_setting": {"top_k": 3, "score_threshold": 0.1},
            },
            format="json",
            HTTP_AUTHORIZATION=f"Bearer {raw_pat}",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(len(resp.data["records"]), 1)
        self.assertEqual(resp.data["records"][0]["title"], "FAQ.md")

        ext_api = KnowledgeExternalApi.objects.create(
            project_id=self.project_a.id,
            name="外部 Dify",
            endpoint="https://external.mock/api",
            created_by=self.dev_a,
        )
        ext_resp = self.client_a.post(
            "/api/knowledge/external-datasets/",
            {
                "project_id": self.project_a.id,
                "name": "外部客服库",
                "external_knowledge_api_id": str(ext_api.id),
                "external_knowledge_id": "ext-kb-001",
            },
            format="json",
        )
        self.assertEqual(ext_resp.status_code, 201)
        ext_dataset = KnowledgeDataset.objects.get(id=ext_resp.data["id"])

        mock_ext_response = MagicMock()
        mock_ext_response.status_code = 200
        mock_ext_response.json.return_value = {
            "records": [{"content": "外部知识片段内容", "score": 0.91, "title": "外部文档", "metadata": {"tag": "v1"}}]
        }
        with patch("httpx.Client.post", return_value=mock_ext_response):
            ext_hits = retrieve_dataset(dataset=ext_dataset, query="退款政策", user=self.dev_a)
            self.assertEqual(len(ext_hits), 1)
            self.assertEqual(ext_hits[0]["document_name"], "外部文档")

    def test_web_crawler_blocks_private_ssrf_targets(self):
        with self.assertRaises(ValueError):
            validate_crawl_url("http://127.0.0.1:8000/admin")
        with self.assertRaises(ValueError):
            validate_crawl_url("http://localhost/internal")
        with self.assertRaises(ValueError):
            validate_crawl_url("http://169.254.169.254/latest/meta-data/")

    def test_platform_mcp_tools_and_scoped_mcp_lease(self):
        ds1 = KnowledgeDataset.objects.create(
            project_id=self.project_a.id,
            name="绑定库",
            indexing_technique=KnowledgeDataset.TECHNIQUE_ECONOMY,
            created_by=self.dev_a,
        )
        ds2 = KnowledgeDataset.objects.create(
            project_id=self.project_a.id,
            name="未绑定库",
            indexing_technique=KnowledgeDataset.TECHNIQUE_ECONOMY,
            created_by=self.dev_a,
        )
        doc1 = KnowledgeDocument.objects.create(
            dataset=ds1,
            position=1,
            batch="bm1",
            name="协议说明.md",
            data_source_type=KnowledgeDocument.SOURCE_MANUAL_TEXT,
            data_source_info={"text": "MCP 租约限定 AI Agent 只能检索已绑定的知识库集合。"},
            created_by=self.dev_a,
        )
        index_document(str(doc1.id))

        tools = {tool.name: tool for tool in build_knowledge_mcp_tools()}
        listed = tools["knowledge_list"].handler(self.dev_a, {"project_id": self.project_a.id})
        self.assertEqual(len(listed["datasets"]), 2)
        retrieved = tools["knowledge_retrieve"].handler(
            self.dev_a,
            {"dataset_id": str(ds1.id), "query": "MCP 租约"},
        )
        self.assertEqual(len(retrieved["records"]), 1)

        lease_info = create_mcp_lease(
            user=self.dev_a,
            project_id=self.project_a.id,
            dataset_ids=[str(ds1.id)],
            ttl_seconds=600,
        )
        lease = verify_mcp_lease(lease_info["lease_id"], lease_info["token"])
        self.assertIsNotNone(lease)

        search_rpc, _ = _dispatch_rpc_sync(
            lease,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "knowledge_search", "arguments": {"query": "MCP 租约"}},
            },
        )
        self.assertFalse(search_rpc["result"]["isError"])
        search_payload = json.loads(search_rpc["result"]["content"][0]["text"])
        self.assertEqual(len(search_payload["records"]), 1)
        first_record = search_payload["records"][0]
        self.assertIn("document_id", first_record)
        self.assertIn("document_name", first_record)
        self.assertIn("content", first_record)
        self.assertNotIn("child_chunks", first_record)
        self.assertNotIn("metadata", first_record)

        truncated_rpc, _ = _dispatch_rpc_sync(
            lease,
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "knowledge_search", "arguments": {"query": "MCP 租约", "max_chars": 200}},
            },
        )
        self.assertFalse(truncated_rpc["result"]["isError"])
        truncated_payload = json.loads(truncated_rpc["result"]["content"][0]["text"])
        self.assertEqual(len(truncated_payload["records"]), 1)

        forbidden_rpc, _ = _dispatch_rpc_sync(
            lease,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "knowledge_search",
                    "arguments": {"query": "test", "dataset_id": str(ds2.id)},
                },
            },
        )
        self.assertTrue(forbidden_rpc["result"]["isError"])

        self.assertTrue(revoke_mcp_lease(lease_info["lease_id"]))
        self.assertIsNone(verify_mcp_lease(lease_info["lease_id"], lease_info["token"]))

    def test_cross_plugin_ai_chat_projects_exposes_knowledge_datasets(self):
        KnowledgeDataset.objects.create(
            project_id=self.project_a.id,
            name="AI 共享知识库",
            indexing_technique=KnowledgeDataset.TECHNIQUE_ECONOMY,
            is_shared=True,
            created_by=self.dev_a,
        )
        response = self.client_b.get("/api/chat/projects/")
        self.assertEqual(response.status_code, 200)
        beta_project = next(item for item in response.data if item["id"] == self.project_b.id)
        self.assertTrue(beta_project["knowledge_available"])
        self.assertEqual(len(beta_project["knowledge_datasets"]), 1)
        self.assertEqual(beta_project["knowledge_datasets"][0]["name"], "AI 共享知识库")
        self.assertTrue(beta_project["context_providers"]["knowledge"]["available"])
        self.assertEqual(beta_project["context_providers"]["knowledge"]["resources"][0]["name"], "AI 共享知识库")

        from plugin_system.sdk.services import get_service

        provider = get_service("ai.context_provider.knowledge")
        cleanup = get_service("ai.run_cleanup.knowledge")
        self.assertIsNotNone(provider)
        self.assertIsNotNone(cleanup)
        ds_id = beta_project["knowledge_datasets"][0]["id"]
        prepared = provider.prepare_run(
            user=self.dev_b,
            project_id=self.project_b.id,
            prompt="查询说明",
            agent_meta={"supports_dynamic_mcp": True},
            config={"dataset_ids": [ds_id], "retrieval_mode": "mcp"},
            timeout_seconds=300,
        )
        self.assertEqual(prepared["mcp_servers"][0]["name"], "tasknexus-knowledge")
        lease_id = prepared["cleanup_handlers"][0]["payload"]["lease_id"]
        cleanup({"lease_id": lease_id})
        self.assertIsNone(verify_mcp_lease(lease_id, prepared["mcp_servers"][0]["headers"]["Authorization"][7:]))
