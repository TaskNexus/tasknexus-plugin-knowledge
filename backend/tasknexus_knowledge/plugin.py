from __future__ import annotations

from typing import Any

from plugin_system.base import (
    PluginCleanupProvider,
    PluginMcpTool,
    PluginPermissionGroup,
    PluginUrlMount,
    TaskNexusPlugin,
)

PLUGIN_ID = "knowledge"


class KnowledgePlugin(TaskNexusPlugin):
    plugin_id = PLUGIN_ID
    name = "知识库"
    version = "0.1.0"
    description = "对齐 Dify 架构的企业级 RAG 知识库插件，支持多源文档同步、混合检索、召回测试、平台 MCP 与 AI 对话联动。"

    def get_django_apps(self) -> list[str]:
        return ["tasknexus_knowledge.apps.KnowledgeConfig"]

    def get_celery_imports(self) -> list[str]:
        return ["tasknexus_knowledge.tasks"]

    def get_url_mounts(self) -> list[PluginUrlMount]:
        return [
            PluginUrlMount(prefix="api/knowledge/", urlconf="tasknexus_knowledge.urls"),
            PluginUrlMount(prefix="api/public/knowledge/", urlconf="tasknexus_knowledge.public_urls"),
            PluginUrlMount(prefix="api/stream/knowledge/", urlconf="tasknexus_knowledge.stream_urls"),
        ]

    def get_global_config_handler(self):
        from .config_schema import KnowledgeGlobalConfigHandler

        return KnowledgeGlobalConfigHandler()

    def get_permissions(self) -> dict[str, str]:
        return {
            "knowledge.view": "REPORTER",
            "knowledge.manage": "DEVELOPER",
        }

    def get_permission_groups(self) -> list[PluginPermissionGroup]:
        return [
            PluginPermissionGroup(
                key="knowledge",
                label_zh="知识库",
                label_en="Knowledge Base",
                permissions=(
                    {
                        "key": "knowledge.view",
                        "default_role": "REPORTER",
                        "label_zh": "查看与检索知识库",
                        "label_en": "View and retrieve knowledge bases",
                    },
                    {
                        "key": "knowledge.manage",
                        "default_role": "DEVELOPER",
                        "label_zh": "创建、维护与同步知识库",
                        "label_en": "Create, manage, and sync knowledge bases",
                    },
                ),
            )
        ]

    def get_mcp_tools(self) -> list[PluginMcpTool]:
        from .mcp_tools import build_knowledge_mcp_tools

        return build_knowledge_mcp_tools()

    def get_cleanup_providers(self) -> list[PluginCleanupProvider]:
        from .cleanup import build_knowledge_cleanup_providers

        return build_knowledge_cleanup_providers()

    def get_services(self) -> dict[str, Any]:
        from .services import (
            cleanup_knowledge_run,
            get_ai_context_provider,
            get_mcp_lease_service,
            get_retrieval_service,
        )

        return {
            "knowledge.retrieval": get_retrieval_service(),
            "knowledge.mcp": get_mcp_lease_service(),
            "ai.context_provider.knowledge": get_ai_context_provider(),
            "ai.run_cleanup.knowledge": cleanup_knowledge_run,
        }
