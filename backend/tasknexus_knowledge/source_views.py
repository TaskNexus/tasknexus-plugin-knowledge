from __future__ import annotations

from config.permissions import check_platform_permission, check_project_permission
from django.shortcuts import get_object_or_404
import httpx
from plugin_system.crypto import encrypt_secret
from plugin_system.sdk.services import get_service
from projects.models import Project
from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from .config_schema import SECRET_MASK, get_runtime_global_config
from .models import KnowledgeDataset, KnowledgeExternalApi, KnowledgeExternalBinding
from .permissions import get_project_or_raise, has_project_action, list_user_project_ids
from .rag.embeddings import OpenAICompatibleEmbeddingClient
from .rag.vector_store import get_vector_store
from .serializers import serialize_dataset, serialize_external_api
from .views import handle_api_errors


class KnowledgeOptionsView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request):
        project_ids = list_user_project_ids(request.user, "knowledge.view")
        projects = list(Project.objects.filter(id__in=project_ids).order_by("id"))
        runtime_config = get_runtime_global_config(include_secrets=False)
        feishu_docs = get_service("feishu.docs")
        gitlab_repos = get_service("gitlab.repositories")
        return Response(
            {
                "projects": [
                    {
                        "id": project.id,
                        "name": project.name,
                        "can_manage": has_project_action(request.user, project, "knowledge.manage"),
                    }
                    for project in projects
                ],
                "vector_backend": runtime_config["vector_store"]["backend"],
                "embedding_providers": [
                    {
                        "id": item["id"],
                        "name": item["name"],
                        "models": item["models"],
                        "enabled": item.get("enabled", True),
                    }
                    for item in runtime_config.get("embedding_providers", [])
                    if item.get("enabled", True)
                ],
                "rerank_providers": [
                    {
                        "id": item["id"],
                        "name": item["name"],
                        "models": item["models"],
                        "enabled": item.get("enabled", True),
                    }
                    for item in runtime_config.get("rerank_providers", [])
                    if item.get("enabled", True)
                ],
                "default_embedding_provider": runtime_config.get("default_embedding_provider", ""),
                "default_embedding_model": runtime_config.get("default_embedding_model", ""),
                "default_rerank_provider": runtime_config.get("default_rerank_provider", ""),
                "default_rerank_model": runtime_config.get("default_rerank_model", ""),
                "integrations": {
                    "feishu_docs": bool(isinstance(feishu_docs, dict) and callable(feishu_docs.get("fetch_document_content"))),
                    "gitlab_repositories": bool(isinstance(gitlab_repos, dict) and callable(gitlab_repos.get("get_file_content"))),
                },
            }
        )


class ExternalApiListCreateView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request):
        raw_project_id = request.query_params.get("project_id")
        queryset = KnowledgeExternalApi.objects.all()
        if raw_project_id not in (None, ""):
            project_id = int(raw_project_id)
            queryset = queryset.filter(project_id__in=[project_id, None])
        return Response([serialize_external_api(api) for api in queryset.order_by("-updated_at")])

    @handle_api_errors
    def post(self, request):
        data = request.data if isinstance(request.data, dict) else {}
        project_id = data.get("project_id")
        if project_id not in (None, ""):
            project = get_project_or_raise(project_id)
            check_project_permission(request.user, project, "knowledge.manage")
            resolved_project_id = project.id
        else:
            check_platform_permission(request.user, "platform.plugin_manage")
            resolved_project_id = None

        name = str(data.get("name") or "").strip()
        endpoint = str(data.get("endpoint") or "").strip().rstrip("/")
        if not name:
            raise ValueError("外部知识库 API 名称不能为空。")
        if not (endpoint.startswith("http://") or endpoint.startswith("https://")):
            raise ValueError("Endpoint 必须以 http:// 或 https:// 开头。")
        api_key = str(data.get("api_key") or "").strip()

        api = KnowledgeExternalApi.objects.create(
            project_id=resolved_project_id,
            name=name[:255],
            description=str(data.get("description") or "").strip(),
            endpoint=endpoint[:1024],
            api_key_encrypted=encrypt_secret(api_key) if api_key else "",
            created_by=request.user,
        )
        return Response(serialize_external_api(api), status=status.HTTP_201_CREATED)


class ExternalApiDetailView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def patch(self, request, api_id):
        api = get_object_or_404(KnowledgeExternalApi, id=api_id)
        if api.project_id is not None:
            check_project_permission(request.user, get_project_or_raise(api.project_id), "knowledge.manage")
        else:
            check_platform_permission(request.user, "platform.plugin_manage")

        data = request.data if isinstance(request.data, dict) else {}
        if "name" in data:
            name = str(data.get("name") or "").strip()
            if not name:
                raise ValueError("名称不能为空。")
            api.name = name[:255]
        if "description" in data:
            api.description = str(data.get("description") or "").strip()
        if "endpoint" in data:
            endpoint = str(data.get("endpoint") or "").strip().rstrip("/")
            if not (endpoint.startswith("http://") or endpoint.startswith("https://")):
                raise ValueError("Endpoint 必须以 http:// 或 https:// 开头。")
            api.endpoint = endpoint[:1024]
        if "api_key" in data and data["api_key"] != SECRET_MASK:
            api_key = str(data.get("api_key") or "").strip()
            api.api_key_encrypted = encrypt_secret(api_key) if api_key else ""
        api.save()
        return Response(serialize_external_api(api))

    @handle_api_errors
    def delete(self, request, api_id):
        api = get_object_or_404(KnowledgeExternalApi, id=api_id)
        if api.project_id is not None:
            check_project_permission(request.user, get_project_or_raise(api.project_id), "knowledge.manage")
        else:
            check_platform_permission(request.user, "platform.plugin_manage")
        if api.bindings.exists():
            raise ValueError("仍有外部知识库绑定此 API，请先删除对应外部知识库。")
        api.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class ExternalDatasetCreateView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def post(self, request):
        data = request.data if isinstance(request.data, dict) else {}
        project = get_project_or_raise(data.get("project_id"))
        check_project_permission(request.user, project, "knowledge.manage")

        name = str(data.get("name") or "").strip()
        api_id = str(data.get("external_knowledge_api_id") or "").strip()
        external_knowledge_id = str(data.get("external_knowledge_id") or "").strip()
        if not name or not api_id or not external_knowledge_id:
            raise ValueError("请填写外部知识库名称、外部 API 与 External Knowledge ID。")
        external_api = get_object_or_404(KnowledgeExternalApi, id=api_id)

        dataset = KnowledgeDataset.objects.create(
            project_id=project.id,
            name=name[:255],
            description=str(data.get("description") or "").strip(),
            provider=KnowledgeDataset.PROVIDER_EXTERNAL,
            permission=str(data.get("permission") or KnowledgeDataset.PERMISSION_PROJECT_MEMBERS),
            is_shared=bool(data.get("is_shared", False)),
            retrieval_model=data.get("external_retrieval_model")
            if isinstance(data.get("external_retrieval_model"), dict)
            else {"top_k": 4, "score_threshold_enabled": False, "score_threshold": 0.5},
            created_by=request.user,
            updated_by=request.user,
        )
        KnowledgeExternalBinding.objects.create(
            dataset=dataset,
            external_api=external_api,
            external_knowledge_id=external_knowledge_id[:512],
            created_by=request.user,
        )
        return Response(serialize_dataset(dataset, user=request.user), status=status.HTTP_201_CREATED)


class GitLabRepositoriesBrowseView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request):
        project = get_project_or_raise(request.query_params.get("project_id"))
        check_project_permission(request.user, project, "knowledge.manage")
        service = get_service("gitlab.repositories")
        if not isinstance(service, dict) or not callable(service.get("list_repositories")):
            raise RuntimeError("未检测到 GitLab 插件的仓库服务，请确认已启用 GitLab 插件。")
        items = service["list_repositories"](
            project=project,
            search=str(request.query_params.get("search") or ""),
            page=int(request.query_params.get("page") or 1),
            per_page=int(request.query_params.get("per_page") or 50),
        )
        return Response({"items": items})


class GitLabTreeBrowseView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request):
        project = get_project_or_raise(request.query_params.get("project_id"))
        check_project_permission(request.user, project, "knowledge.manage")
        service = get_service("gitlab.repositories")
        if not isinstance(service, dict) or not callable(service.get("list_tree")):
            raise RuntimeError("未检测到 GitLab 插件的文件树浏览服务，请升级并启用 GitLab 插件。")
        repository_id = request.query_params.get("repository_id")
        if not repository_id:
            raise ValueError("缺少 repository_id 参数。")
        ref = str(request.query_params.get("ref") or "").strip()
        path = str(request.query_params.get("path") or "").strip()
        recursive = str(request.query_params.get("recursive") or "true").lower() != "false"
        branches = service["list_branches"](project=project, repository_id=repository_id)
        entries = service["list_tree"](
            project=project,
            repository_id=repository_id,
            ref=ref,
            path=path,
            recursive=recursive,
        )
        return Response({"branches": branches, "entries": entries})


class FeishuWikiBrowseView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request):
        project = get_project_or_raise(request.query_params.get("project_id"))
        check_project_permission(request.user, project, "knowledge.manage")
        service = get_service("feishu.docs")
        if not isinstance(service, dict) or not callable(service.get("list_wiki_children")):
            raise RuntimeError("未检测到飞书插件的知识库浏览服务，请确认已启用最新版飞书插件。")
        space_id = str(request.query_params.get("space_id") or "").strip()
        parent_node_token = str(request.query_params.get("parent_node_token") or "").strip()
        if not space_id:
            raise ValueError("请提供飞书知识空间 space_id。")
        nodes = service["list_wiki_children"](
            project=project,
            user=request.user,
            space_id=space_id,
            parent_node_token=parent_node_token,
        )
        return Response({"nodes": nodes})


class AdminTestEmbeddingView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def post(self, request):
        check_platform_permission(request.user, "platform.plugin_manage")
        data = request.data if isinstance(request.data, dict) else {}
        provider_id = str(data.get("provider_id") or "").strip()
        model_name = str(data.get("model") or "").strip()
        base_url = str(data.get("base_url") or "").strip()
        api_key = str(data.get("api_key") or "").strip()

        if base_url and api_key != SECRET_MASK:
            client = OpenAICompatibleEmbeddingClient(
                provider_id=provider_id or "probe",
                base_url=base_url,
                api_key=api_key,
                model=model_name or "text-embedding-3-small",
                timeout_seconds=15,
            )
        else:
            client = OpenAICompatibleEmbeddingClient.from_provider(provider_id, model_name)
        vectors = client.embed_batch_remote(["TaskNexus 知识库连通性测试"])
        dimension = len(vectors[0]) if vectors else 0
        return Response({"ok": True, "dimension": dimension, "detail": f"Embedding 接口连通成功，向量维度：{dimension}。"})


class AdminTestRerankView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def post(self, request):
        check_platform_permission(request.user, "platform.plugin_manage")
        data = request.data if isinstance(request.data, dict) else {}
        provider_id = str(data.get("provider_id") or "").strip()
        model_name = str(data.get("model") or "").strip()
        base_url = str(data.get("base_url") or "").strip().rstrip("/")
        api_key = str(data.get("api_key") or "").strip()

        if not base_url or api_key == SECRET_MASK:
            from .config_schema import resolve_rerank_provider

            resolved = resolve_rerank_provider(provider_id, model_name)
            base_url = resolved["base_url"].rstrip("/")
            api_key = resolved.get("api_key", "")
            model_name = model_name or resolved["model"]

        endpoint = base_url if base_url.endswith("/rerank") else f"{base_url}/rerank"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model_name,
            "query": "TaskNexus 知识库",
            "documents": ["TaskNexus 知识库支持混合检索", "今日天气晴朗"],
            "top_n": 2,
        }
        try:
            with httpx.Client(timeout=15) as client:
                response = client.post(endpoint, headers=headers, json=payload)
        except Exception as exc:
            raise RuntimeError(f"连接 Rerank 接口失败：{exc}") from exc
        if response.status_code >= 400:
            raise RuntimeError(f"Rerank 接口返回异常（HTTP {response.status_code}）：{response.text[:300]}")
        return Response({"ok": True, "detail": "Rerank 接口连通成功。"})


class AdminTestVectorStoreView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def post(self, request):
        check_platform_permission(request.user, "platform.plugin_manage")
        data = request.data if isinstance(request.data, dict) else {}
        override = dict(data) if data else None
        if override and override.get("qdrant_api_key") == SECRET_MASK:
            override["qdrant_api_key"] = get_runtime_global_config(include_secrets=True)["vector_store"].get("qdrant_api_key", "")
        result = get_vector_store(override).health_check()
        return Response(result)
