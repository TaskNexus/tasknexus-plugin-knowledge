from __future__ import annotations

from functools import wraps
from typing import Any
import uuid

from config.permissions import check_project_permission
from django.db import transaction
from django.db.models import Q
from django.shortcuts import get_object_or_404
from projects.models import Project, ProjectMember
from rest_framework import status
from rest_framework.exceptions import PermissionDenied
from rest_framework.parsers import JSONParser, MultiPartParser
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView
from plugin_system.sdk.avatars import get_user_avatar_url
from users.display import get_user_display_name
from users.models import User

from .config_schema import get_runtime_global_config
from .models import (
    KnowledgeChildChunk,
    KnowledgeDataset,
    KnowledgeDatasetPermission,
    KnowledgeDocument,
    KnowledgeMetadataField,
    KnowledgeProcessRule,
    KnowledgeQueryLog,
    KnowledgeSegment,
)
from .permissions import (
    filter_accessible_datasets,
    get_project_or_raise,
    require_dataset_manage,
    require_dataset_view,
)
from .rag.extractors.file_extractor import SUPPORTED_FILE_EXTENSIONS
from .rag.indexing import (
    create_segment_record,
    index_document,
    index_single_segment,
    preview_chunking,
    remove_document_from_index,
    remove_segment_from_index,
)
from .rag.retrieval import retrieve_dataset
from .rag.splitter import compute_text_hash, estimate_token_count, normalize_process_rule
from .rag.storage import delete_stored_file, save_uploaded_file
from .rag.vector_store import get_vector_store
from .serializers import (
    serialize_child_chunk,
    serialize_dataset,
    serialize_document,
    serialize_metadata_fields,
    serialize_query_log,
    serialize_segment,
)
from .tasks import index_document_task, reindex_dataset_task


def handle_api_errors(method):
    @wraps(method)
    def wrapper(self, request, *args, **kwargs):
        try:
            return method(self, request, *args, **kwargs)
        except PermissionDenied as exc:
            return Response({"error": str(exc.detail)}, status=status.HTTP_403_FORBIDDEN)
        except LookupError as exc:
            return Response({"error": str(exc)}, status=status.HTTP_404_NOT_FOUND)
        except (ValueError, FileNotFoundError) as exc:
            return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        except RuntimeError as exc:
            return Response({"error": str(exc)}, status=status.HTTP_502_BAD_GATEWAY)

    return wrapper


def _dispatch_index_document(document_id: str, *, skip_if_unchanged: bool = False, sync_execute: bool = False) -> None:
    if sync_execute:
        index_document(document_id, skip_if_unchanged=skip_if_unchanged)
        return
    try:
        index_document_task.apply_async(args=[document_id, skip_if_unchanged])
    except Exception:
        index_document(document_id, skip_if_unchanged=skip_if_unchanged)


def _dispatch_reindex_dataset(dataset_id: str) -> None:
    try:
        reindex_dataset_task.apply_async(args=[dataset_id])
    except Exception:
        from .rag.indexing import reindex_dataset

        reindex_dataset(dataset_id)


def _create_process_rule(dataset: KnowledgeDataset, user, raw_rule: dict[str, Any] | None, doc_form: str) -> KnowledgeProcessRule:
    normalized = normalize_process_rule(raw_rule, doc_form=doc_form)
    return KnowledgeProcessRule.objects.create(
        dataset=dataset,
        mode=normalized["mode"],
        rules=normalized["rules"],
        created_by=user,
    )


def _next_document_position(dataset: KnowledgeDataset) -> int:
    last = KnowledgeDocument.objects.filter(dataset=dataset).order_by("-position").values_list("position", flat=True).first()
    return (last or 0) + 1


class DatasetListCreateView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request):
        raw_project_id = request.query_params.get("project_id")
        project_id = int(raw_project_id) if raw_project_id not in (None, "") else None
        scope = str(request.query_params.get("scope") or "all").strip()
        keyword = str(request.query_params.get("keyword") or "").strip()

        include_shared = scope != "project"
        queryset = filter_accessible_datasets(
            request.user,
            project_id=project_id if scope in {"all", "project"} else None,
            include_shared=include_shared,
        )
        if scope == "shared":
            queryset = queryset.filter(is_shared=True)
        elif scope == "external":
            queryset = queryset.filter(provider=KnowledgeDataset.PROVIDER_EXTERNAL)
        if keyword:
            queryset = queryset.filter(Q(name__icontains=keyword) | Q(description__icontains=keyword))

        datasets = list(queryset.select_related("created_by").order_by("-updated_at"))
        project_ids = {dataset.project_id for dataset in datasets}
        project_name_map = dict(Project.objects.filter(id__in=project_ids).values_list("id", "name"))
        return Response(
            [
                serialize_dataset(dataset, user=request.user, project_name_map=project_name_map)
                for dataset in datasets
            ]
        )

    @handle_api_errors
    def post(self, request):
        data = request.data if isinstance(request.data, dict) else {}
        project = get_project_or_raise(data.get("project_id"))
        check_project_permission(request.user, project, "knowledge.manage")

        name = str(data.get("name") or "").strip()
        if not name:
            raise ValueError("知识库名称不能为空。")
        permission = str(data.get("permission") or KnowledgeDataset.PERMISSION_PROJECT_MEMBERS).strip()
        if permission not in {
            KnowledgeDataset.PERMISSION_ONLY_ME,
            KnowledgeDataset.PERMISSION_PROJECT_MEMBERS,
            KnowledgeDataset.PERMISSION_PARTIAL_MEMBERS,
        }:
            raise ValueError("无效的权限范围。")

        indexing_technique = str(data.get("indexing_technique") or KnowledgeDataset.TECHNIQUE_ECONOMY).strip()
        if indexing_technique not in {
            KnowledgeDataset.TECHNIQUE_HIGH_QUALITY,
            KnowledgeDataset.TECHNIQUE_ECONOMY,
        }:
            raise ValueError("无效的索引模式。")

        doc_form = str(data.get("doc_form") or KnowledgeDataset.DOC_FORM_TEXT).strip()
        if doc_form not in {
            KnowledgeDataset.DOC_FORM_TEXT,
            KnowledgeDataset.DOC_FORM_HIERARCHICAL,
            KnowledgeDataset.DOC_FORM_QA,
        }:
            raise ValueError("无效的分段结构模式。")

        embedding_provider = str(data.get("embedding_provider") or "").strip()
        embedding_model = str(data.get("embedding_model") or "").strip()
        if indexing_technique == KnowledgeDataset.TECHNIQUE_HIGH_QUALITY:
            runtime_config = get_runtime_global_config(include_secrets=False)
            embedding_provider = embedding_provider or str(runtime_config.get("default_embedding_provider") or "")
            embedding_model = embedding_model or str(runtime_config.get("default_embedding_model") or "")
            if not embedding_provider:
                raise ValueError("高质量索引模式需要选择 Embedding 模型源，请先在全局设置中配置知识库引擎。")

        dataset = KnowledgeDataset.objects.create(
            project_id=project.id,
            name=name[:255],
            description=str(data.get("description") or "").strip(),
            provider=KnowledgeDataset.PROVIDER_VENDOR,
            permission=permission,
            is_shared=bool(data.get("is_shared", False)),
            indexing_technique=indexing_technique,
            doc_form=doc_form,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
            retrieval_model=data.get("retrieval_model") if isinstance(data.get("retrieval_model"), dict) else {},
            built_in_field_enabled=bool(data.get("built_in_field_enabled", False)),
            enable_api=bool(data.get("enable_api", True)),
            created_by=request.user,
            updated_by=request.user,
        )
        return Response(serialize_dataset(dataset, user=request.user), status=status.HTTP_201_CREATED)


class DatasetDetailView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset.objects.select_related("created_by"), id=dataset_id)
        require_dataset_view(request.user, dataset)
        return Response(serialize_dataset(dataset, user=request.user))

    @handle_api_errors
    def patch(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset.objects.select_related("created_by"), id=dataset_id)
        require_dataset_manage(request.user, dataset)
        data = request.data if isinstance(request.data, dict) else {}

        needs_reindex = False
        if "name" in data:
            name = str(data.get("name") or "").strip()
            if not name:
                raise ValueError("知识库名称不能为空。")
            dataset.name = name[:255]
        if "description" in data:
            dataset.description = str(data.get("description") or "").strip()
        if "permission" in data:
            permission = str(data.get("permission") or "").strip()
            if permission not in {
                KnowledgeDataset.PERMISSION_ONLY_ME,
                KnowledgeDataset.PERMISSION_PROJECT_MEMBERS,
                KnowledgeDataset.PERMISSION_PARTIAL_MEMBERS,
            }:
                raise ValueError("无效的权限范围。")
            dataset.permission = permission
        if "is_shared" in data:
            dataset.is_shared = bool(data.get("is_shared"))
        if "built_in_field_enabled" in data:
            dataset.built_in_field_enabled = bool(data.get("built_in_field_enabled"))
        if "enable_api" in data:
            dataset.enable_api = bool(data.get("enable_api"))
        if "retrieval_model" in data and isinstance(data.get("retrieval_model"), dict):
            dataset.retrieval_model = {**dataset.normalized_retrieval_model, **data["retrieval_model"]}

        if "indexing_technique" in data or "embedding_provider" in data or "embedding_model" in data:
            new_technique = str(data.get("indexing_technique") or dataset.indexing_technique).strip()
            new_provider = str(
                data.get("embedding_provider")
                if "embedding_provider" in data
                else dataset.embedding_provider
            ).strip()
            new_model = str(
                data.get("embedding_model")
                if "embedding_model" in data
                else dataset.embedding_model
            ).strip()
            if new_technique == KnowledgeDataset.TECHNIQUE_HIGH_QUALITY and not new_provider:
                raise ValueError("高质量索引模式必须指定 Embedding 模型源。")
            if (
                new_technique != dataset.indexing_technique
                or new_provider != dataset.embedding_provider
                or new_model != dataset.embedding_model
            ):
                dataset.indexing_technique = new_technique
                dataset.embedding_provider = new_provider
                dataset.embedding_model = new_model
                needs_reindex = True

        dataset.updated_by = request.user
        dataset.save()
        if needs_reindex and dataset.provider == KnowledgeDataset.PROVIDER_VENDOR:
            _dispatch_reindex_dataset(str(dataset.id))

        payload = serialize_dataset(dataset, user=request.user)
        payload["reindexing"] = needs_reindex
        return Response(payload)

    @handle_api_errors
    def delete(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_manage(request.user, dataset)

        relative_paths = [
            str((doc.data_source_info or {}).get("relative_path") or "")
            for doc in dataset.documents.all()
            if doc.data_source_type == KnowledgeDocument.SOURCE_UPLOAD_FILE
        ]
        if dataset.provider == KnowledgeDataset.PROVIDER_VENDOR:
            get_vector_store().delete_dataset(str(dataset.id))
        dataset.delete()
        for path in relative_paths:
            delete_stored_file(path)
        return Response(status=status.HTTP_204_NO_CONTENT)


class DatasetPermissionsView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_view(request.user, dataset)
        selected_ids = list(
            KnowledgeDatasetPermission.objects.filter(dataset=dataset).values_list("user_id", flat=True)
        )
        members = ProjectMember.objects.select_related("user").filter(project_id=dataset.project_id)
        return Response(
            {
                "permission": dataset.permission,
                "is_shared": dataset.is_shared,
                "selected_user_ids": selected_ids,
                "project_members": [
                    {
                        "id": member.user_id,
                        "username": member.user.username,
                        "display_name": get_user_display_name(member.user),
                        "avatar_url": get_user_avatar_url(member.user),
                        "role": member.role,
                    }
                    for member in members
                ],
            }
        )

    @handle_api_errors
    def put(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_manage(request.user, dataset)
        data = request.data if isinstance(request.data, dict) else {}
        raw_user_ids = data.get("user_ids") or []
        if not isinstance(raw_user_ids, list):
            raise ValueError("user_ids 必须是用户 ID 数组。")
        user_ids = [int(item) for item in raw_user_ids]
        valid_users = list(User.objects.filter(id__in=user_ids))

        with transaction.atomic():
            KnowledgeDatasetPermission.objects.filter(dataset=dataset).delete()
            KnowledgeDatasetPermission.objects.bulk_create(
                [KnowledgeDatasetPermission(dataset=dataset, user=member) for member in valid_users],
                ignore_conflicts=True,
            )
            if "permission" in data:
                dataset.permission = str(data["permission"])
            if "is_shared" in data:
                dataset.is_shared = bool(data["is_shared"])
            dataset.updated_by = request.user
            dataset.save(update_fields=["permission", "is_shared", "updated_by", "updated_at"])

        return Response({"selected_user_ids": [member.id for member in valid_users]})


class FileUploadView(APIView):
    permission_classes = [IsAuthenticated]
    parser_classes = [MultiPartParser]

    @handle_api_errors
    def post(self, request):
        uploaded = request.FILES.get("file")
        if uploaded is None:
            raise ValueError("请选择需要上传的文件。")
        max_mb = int(get_runtime_global_config(include_secrets=False).get("max_upload_file_mb") or 30)
        if uploaded.size > max_mb * 1024 * 1024:
            raise ValueError(f"文件体积超过限制（最大 {max_mb} MB）。")

        dataset_scope = str(request.data.get("dataset_id") or "staging").strip() or "staging"
        stored = save_uploaded_file(uploaded, dataset_scope=dataset_scope)
        if stored["extension"] not in SUPPORTED_FILE_EXTENSIONS:
            delete_stored_file(stored["relative_path"])
            raise ValueError(
                f"不支持的文件格式 {stored['extension']}，仅支持：{', '.join(sorted(SUPPORTED_FILE_EXTENSIONS))}。"
            )
        return Response(stored, status=status.HTTP_201_CREATED)


class IndexingEstimateView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def post(self, request):
        data = request.data if isinstance(request.data, dict) else {}
        doc_form = str(data.get("doc_form") or KnowledgeDataset.DOC_FORM_TEXT).strip()
        process_rule = data.get("process_rule") if isinstance(data.get("process_rule"), dict) else None
        result = preview_chunking(
            doc_form=doc_form,
            process_rule=process_rule,
            file_relative_path=str(data.get("relative_path") or "").strip(),
            raw_text=str(data.get("text") or ""),
            qa_pairs=data.get("qa_pairs") if isinstance(data.get("qa_pairs"), list) else None,
            preview_limit=int(data.get("preview_limit") or 20),
        )
        return Response(result)


class DocumentListView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_view(request.user, dataset)

        keyword = str(request.query_params.get("keyword") or "").strip()
        status_filter = str(request.query_params.get("status") or "").strip()
        queryset = dataset.documents.select_related("process_rule", "created_by").order_by("-created_at")
        if keyword:
            queryset = queryset.filter(name__icontains=keyword)
        documents = list(queryset)
        if status_filter and status_filter != "all":
            documents = [doc for doc in documents if doc.display_status == status_filter]
        return Response([serialize_document(doc) for doc in documents])


class DocumentCreateByFileView(APIView):
    permission_classes = [IsAuthenticated]
    parser_classes = [JSONParser]

    @handle_api_errors
    def post(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_manage(request.user, dataset)
        data = request.data if isinstance(request.data, dict) else {}
        files = data.get("files") or []
        if not isinstance(files, list) or not files:
            raise ValueError("请至少提供一个已上传文件。")

        doc_form = str(data.get("doc_form") or dataset.doc_form).strip()
        process_rule = _create_process_rule(dataset, request.user, data.get("process_rule"), doc_form)
        batch_id = uuid.uuid4().hex[:16]
        position = _next_document_position(dataset)
        sync_execute = bool(data.get("sync", False))
        created_docs: list[KnowledgeDocument] = []

        for file_item in files:
            if not isinstance(file_item, dict):
                continue
            relative_path = str(file_item.get("relative_path") or "").strip()
            if not relative_path:
                raise ValueError("文件项缺少 relative_path。")
            file_name = str(file_item.get("file_name") or relative_path.rsplit("/", 1)[-1]).strip()
            document = KnowledgeDocument.objects.create(
                dataset=dataset,
                position=position,
                batch=batch_id,
                name=file_name[:255],
                data_source_type=KnowledgeDocument.SOURCE_UPLOAD_FILE,
                data_source_info={
                    "file_id": str(file_item.get("file_id") or ""),
                    "file_name": file_name,
                    "relative_path": relative_path,
                    "extension": str(file_item.get("extension") or ""),
                    "size_bytes": int(file_item.get("size_bytes") or 0),
                },
                process_rule=process_rule,
                doc_form=doc_form,
                indexing_status=KnowledgeDocument.STATUS_WAITING,
                created_by=request.user,
            )
            position += 1
            created_docs.append(document)

        for document in created_docs:
            _dispatch_index_document(str(document.id), sync_execute=sync_execute)

        refreshed = [KnowledgeDocument.objects.select_related("process_rule", "created_by").get(id=doc.id) for doc in created_docs]
        return Response(
            {
                "batch": batch_id,
                "documents": [serialize_document(doc) for doc in refreshed],
            },
            status=status.HTTP_201_CREATED,
        )


class DocumentCreateByTextView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def post(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_manage(request.user, dataset)
        data = request.data if isinstance(request.data, dict) else {}
        name = str(data.get("name") or "").strip()
        text = str(data.get("text") or "")
        qa_pairs = data.get("qa_pairs") if isinstance(data.get("qa_pairs"), list) else []
        if not name:
            raise ValueError("文档名称不能为空。")
        if not text.strip() and not qa_pairs:
            raise ValueError("请填写文档正文或 Q&A 问答列表。")

        doc_form = str(data.get("doc_form") or dataset.doc_form).strip()
        process_rule = _create_process_rule(dataset, request.user, data.get("process_rule"), doc_form)
        batch_id = uuid.uuid4().hex[:16]
        document = KnowledgeDocument.objects.create(
            dataset=dataset,
            position=_next_document_position(dataset),
            batch=batch_id,
            name=name[:255],
            data_source_type=KnowledgeDocument.SOURCE_MANUAL_TEXT,
            data_source_info={"text": text, "qa_pairs": qa_pairs},
            process_rule=process_rule,
            doc_form=doc_form,
            indexing_status=KnowledgeDocument.STATUS_WAITING,
            created_by=request.user,
        )
        _dispatch_index_document(str(document.id), sync_execute=bool(data.get("sync", False)))
        refreshed = KnowledgeDocument.objects.select_related("process_rule", "created_by").get(id=document.id)
        return Response(
            {"batch": batch_id, "documents": [serialize_document(refreshed)]},
            status=status.HTTP_201_CREATED,
        )


class DocumentCreateByFeishuView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def post(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_manage(request.user, dataset)
        data = request.data if isinstance(request.data, dict) else {}
        items = data.get("items") or []
        if isinstance(data.get("url_or_token"), str) and data["url_or_token"].strip():
            items = [{"url_or_token": data["url_or_token"].strip(), "title": str(data.get("title") or "").strip()}]
        if not isinstance(items, list) or not items:
            raise ValueError("请提供至少一个飞书文档链接或 Token。")

        doc_form = str(data.get("doc_form") or dataset.doc_form).strip()
        process_rule = _create_process_rule(dataset, request.user, data.get("process_rule"), doc_form)
        batch_id = uuid.uuid4().hex[:16]
        position = _next_document_position(dataset)
        sync_execute = bool(data.get("sync", False))
        created_docs: list[KnowledgeDocument] = []

        for item in items:
            url_or_token = str(item.get("url_or_token") or item.get("url") or "").strip()
            if not url_or_token:
                continue
            title = str(item.get("title") or url_or_token.rsplit("/", 1)[-1] or "飞书文档").strip()
            document = KnowledgeDocument.objects.create(
                dataset=dataset,
                position=position,
                batch=batch_id,
                name=title[:255],
                data_source_type=KnowledgeDocument.SOURCE_FEISHU_DOC,
                data_source_info={"url_or_token": url_or_token},
                process_rule=process_rule,
                doc_form=doc_form,
                indexing_status=KnowledgeDocument.STATUS_WAITING,
                created_by=request.user,
            )
            position += 1
            created_docs.append(document)

        if not created_docs:
            raise ValueError("未找到有效的飞书文档条目。")

        for document in created_docs:
            _dispatch_index_document(str(document.id), sync_execute=sync_execute)

        refreshed = [KnowledgeDocument.objects.select_related("process_rule", "created_by").get(id=doc.id) for doc in created_docs]
        return Response(
            {"batch": batch_id, "documents": [serialize_document(doc) for doc in refreshed]},
            status=status.HTTP_201_CREATED,
        )


class DocumentCreateByGitLabView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def post(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_manage(request.user, dataset)
        data = request.data if isinstance(request.data, dict) else {}
        repository_id = data.get("repository_id")
        ref = str(data.get("ref") or "").strip()
        file_paths = data.get("file_paths") or []
        if not repository_id:
            raise ValueError("请选择 GitLab 仓库。")
        if not isinstance(file_paths, list) or not file_paths:
            raise ValueError("请至少选择一个 GitLab 文档路径。")

        doc_form = str(data.get("doc_form") or dataset.doc_form).strip()
        process_rule = _create_process_rule(dataset, request.user, data.get("process_rule"), doc_form)
        batch_id = uuid.uuid4().hex[:16]
        position = _next_document_position(dataset)
        sync_execute = bool(data.get("sync", False))
        created_docs: list[KnowledgeDocument] = []

        for raw_path in file_paths:
            file_path = str(raw_path or "").strip().lstrip("/")
            if not file_path:
                continue
            document = KnowledgeDocument.objects.create(
                dataset=dataset,
                position=position,
                batch=batch_id,
                name=file_path[:255],
                data_source_type=KnowledgeDocument.SOURCE_GITLAB_REPO,
                data_source_info={
                    "repository_id": repository_id,
                    "repository_name": str(data.get("repository_name") or ""),
                    "ref": ref,
                    "file_path": file_path,
                },
                process_rule=process_rule,
                doc_form=doc_form,
                indexing_status=KnowledgeDocument.STATUS_WAITING,
                created_by=request.user,
            )
            position += 1
            created_docs.append(document)

        for document in created_docs:
            _dispatch_index_document(str(document.id), sync_execute=sync_execute)

        refreshed = [KnowledgeDocument.objects.select_related("process_rule", "created_by").get(id=doc.id) for doc in created_docs]
        return Response(
            {"batch": batch_id, "documents": [serialize_document(doc) for doc in refreshed]},
            status=status.HTTP_201_CREATED,
        )


class DocumentCreateByWebView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def post(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_manage(request.user, dataset)
        data = request.data if isinstance(request.data, dict) else {}
        urls = data.get("urls") or []
        if isinstance(data.get("url"), str) and data["url"].strip():
            urls = [data["url"].strip()]
        if not isinstance(urls, list) or not urls:
            raise ValueError("请提供至少一个网页 URL。")

        doc_form = str(data.get("doc_form") or dataset.doc_form).strip()
        process_rule = _create_process_rule(dataset, request.user, data.get("process_rule"), doc_form)
        batch_id = uuid.uuid4().hex[:16]
        position = _next_document_position(dataset)
        sync_execute = bool(data.get("sync", False))
        created_docs: list[KnowledgeDocument] = []

        for raw_url in urls:
            url = str(raw_url or "").strip()
            if not url:
                continue
            document = KnowledgeDocument.objects.create(
                dataset=dataset,
                position=position,
                batch=batch_id,
                name=url[:255],
                data_source_type=KnowledgeDocument.SOURCE_WEB_CRAWL,
                data_source_info={"url": url},
                process_rule=process_rule,
                doc_form=doc_form,
                indexing_status=KnowledgeDocument.STATUS_WAITING,
                created_by=request.user,
            )
            position += 1
            created_docs.append(document)

        for document in created_docs:
            _dispatch_index_document(str(document.id), sync_execute=sync_execute)

        refreshed = [KnowledgeDocument.objects.select_related("process_rule", "created_by").get(id=doc.id) for doc in created_docs]
        return Response(
            {"batch": batch_id, "documents": [serialize_document(doc) for doc in refreshed]},
            status=status.HTTP_201_CREATED,
        )


class BatchIndexingStatusView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request, dataset_id, batch):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_view(request.user, dataset)
        documents = list(dataset.documents.filter(batch=batch).order_by("position"))
        return Response(
            {
                "batch": batch,
                "data": [
                    {
                        "id": str(doc.id),
                        "name": doc.name,
                        "indexing_status": doc.indexing_status,
                        "display_status": doc.display_status,
                        "completed_segments": doc.segments.filter(status=KnowledgeSegment.STATUS_COMPLETED).count(),
                        "total_segments": doc.segments.count(),
                        "word_count": doc.word_count,
                        "error": doc.error,
                    }
                    for doc in documents
                ],
            }
        )


class DocumentDetailView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request, dataset_id, document_id):
        document = get_object_or_404(
            KnowledgeDocument.objects.select_related("dataset", "process_rule", "created_by"),
            id=document_id,
            dataset_id=dataset_id,
        )
        require_dataset_view(request.user, document.dataset)
        return Response(serialize_document(document))

    @handle_api_errors
    def patch(self, request, dataset_id, document_id):
        document = get_object_or_404(
            KnowledgeDocument.objects.select_related("dataset", "process_rule", "created_by"),
            id=document_id,
            dataset_id=dataset_id,
        )
        require_dataset_manage(request.user, document.dataset)
        data = request.data if isinstance(request.data, dict) else {}
        if "name" in data:
            name = str(data.get("name") or "").strip()
            if not name:
                raise ValueError("文档名称不能为空。")
            document.name = name[:255]
        if "doc_metadata" in data and isinstance(data.get("doc_metadata"), dict):
            document.doc_metadata = data["doc_metadata"]
        document.save(update_fields=["name", "doc_metadata", "updated_at"])
        return Response(serialize_document(document))

    @handle_api_errors
    def delete(self, request, dataset_id, document_id):
        document = get_object_or_404(KnowledgeDocument.objects.select_related("dataset"), id=document_id, dataset_id=dataset_id)
        require_dataset_manage(request.user, document.dataset)
        relative_path = (
            str((document.data_source_info or {}).get("relative_path") or "")
            if document.data_source_type == KnowledgeDocument.SOURCE_UPLOAD_FILE
            else ""
        )
        remove_document_from_index(document)
        document.delete()
        if relative_path:
            delete_stored_file(relative_path)
        return Response(status=status.HTTP_204_NO_CONTENT)


class DocumentActionView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def post(self, request, dataset_id, document_id):
        document = get_object_or_404(
            KnowledgeDocument.objects.select_related("dataset", "process_rule", "created_by"),
            id=document_id,
            dataset_id=dataset_id,
        )
        require_dataset_manage(request.user, document.dataset)
        action = str((request.data or {}).get("action") or "").strip()
        sync_execute = bool((request.data or {}).get("sync", False))

        if action == "enable":
            document.enabled = True
            document.save(update_fields=["enabled", "updated_at"])
            for segment in document.segments.filter(enabled=True).prefetch_related("child_chunks"):
                index_single_segment(segment, explicit_keywords=segment.keywords or None)
        elif action == "disable":
            document.enabled = False
            document.save(update_fields=["enabled", "updated_at"])
            remove_document_from_index(document)
        elif action == "archive":
            document.archived = True
            document.save(update_fields=["archived", "updated_at"])
            remove_document_from_index(document)
        elif action == "unarchive":
            document.archived = False
            document.save(update_fields=["archived", "updated_at"])
            if document.enabled:
                for segment in document.segments.filter(enabled=True).prefetch_related("child_chunks"):
                    index_single_segment(segment, explicit_keywords=segment.keywords or None)
        elif action == "pause":
            document.is_paused = True
            document.indexing_status = KnowledgeDocument.STATUS_PAUSED
            document.save(update_fields=["is_paused", "indexing_status", "updated_at"])
        elif action in {"resume", "retry", "sync"}:
            document.is_paused = False
            document.indexing_status = KnowledgeDocument.STATUS_WAITING
            document.error = ""
            document.save(update_fields=["is_paused", "indexing_status", "error", "updated_at"])
            _dispatch_index_document(
                str(document.id),
                skip_if_unchanged=(action == "sync"),
                sync_execute=sync_execute,
            )
            document.refresh_from_db()
        else:
            raise ValueError(f"不支持的文档操作：{action}。")

        return Response(serialize_document(document))


class SegmentListCreateView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request, dataset_id, document_id):
        document = get_object_or_404(KnowledgeDocument.objects.select_related("dataset"), id=document_id, dataset_id=dataset_id)
        require_dataset_view(request.user, document.dataset)
        keyword = str(request.query_params.get("keyword") or "").strip()
        enabled_param = str(request.query_params.get("enabled") or "").strip().lower()

        queryset = document.segments.prefetch_related("child_chunks").order_by("position")
        if keyword:
            queryset = queryset.filter(Q(content__icontains=keyword) | Q(answer__icontains=keyword))
        if enabled_param == "true":
            queryset = queryset.filter(enabled=True)
        elif enabled_param == "false":
            queryset = queryset.filter(enabled=False)

        return Response([serialize_segment(segment) for segment in queryset])

    @handle_api_errors
    def post(self, request, dataset_id, document_id):
        document = get_object_or_404(
            KnowledgeDocument.objects.select_related("dataset", "process_rule"),
            id=document_id,
            dataset_id=dataset_id,
        )
        require_dataset_manage(request.user, document.dataset)
        data = request.data if isinstance(request.data, dict) else {}
        keywords = data.get("keywords") if isinstance(data.get("keywords"), list) else None
        segment = create_segment_record(
            document=document,
            user=request.user,
            content=str(data.get("content") or ""),
            answer=str(data.get("answer") or ""),
            keywords=keywords,
        )
        return Response(serialize_segment(segment), status=status.HTTP_201_CREATED)


class SegmentDetailView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def patch(self, request, dataset_id, document_id, segment_id):
        segment = get_object_or_404(
            KnowledgeSegment.objects.select_related("dataset", "document").prefetch_related("child_chunks"),
            id=segment_id,
            document_id=document_id,
            dataset_id=dataset_id,
        )
        require_dataset_manage(request.user, segment.dataset)
        data = request.data if isinstance(request.data, dict) else {}

        if "content" in data:
            content = str(data.get("content") or "").strip()
            if not content:
                raise ValueError("分段内容不能为空。")
            segment.content = content
            segment.index_node_hash = compute_text_hash(content)
        if "answer" in data:
            segment.answer = str(data.get("answer") or "").strip()
        if "enabled" in data:
            segment.enabled = bool(data.get("enabled"))
        explicit_keywords = None
        if "keywords" in data and isinstance(data.get("keywords"), list):
            explicit_keywords = [str(item).strip() for item in data["keywords"] if str(item).strip()]
            segment.keywords = explicit_keywords

        segment.word_count = len(segment.content) + len(segment.answer)
        segment.tokens = estimate_token_count(f"{segment.content}\n{segment.answer}".strip())
        segment.save()
        index_single_segment(segment, explicit_keywords=explicit_keywords)
        segment.refresh_from_db()
        return Response(serialize_segment(segment))

    @handle_api_errors
    def delete(self, request, dataset_id, document_id, segment_id):
        segment = get_object_or_404(
            KnowledgeSegment.objects.select_related("dataset", "document").prefetch_related("child_chunks"),
            id=segment_id,
            document_id=document_id,
            dataset_id=dataset_id,
        )
        require_dataset_manage(request.user, segment.dataset)
        remove_segment_from_index(segment)
        segment.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class ChildChunkListCreateView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request, dataset_id, document_id, segment_id):
        segment = get_object_or_404(
            KnowledgeSegment.objects.select_related("dataset"),
            id=segment_id,
            document_id=document_id,
            dataset_id=dataset_id,
        )
        require_dataset_view(request.user, segment.dataset)
        return Response([serialize_child_chunk(child) for child in segment.child_chunks.all()])

    @handle_api_errors
    def post(self, request, dataset_id, document_id, segment_id):
        segment = get_object_or_404(
            KnowledgeSegment.objects.select_related("dataset", "document"),
            id=segment_id,
            document_id=document_id,
            dataset_id=dataset_id,
        )
        require_dataset_manage(request.user, segment.dataset)
        content = str((request.data or {}).get("content") or "").strip()
        if not content:
            raise ValueError("子分段内容不能为空。")
        last_pos = segment.child_chunks.order_by("-position").values_list("position", flat=True).first() or 0
        child = KnowledgeChildChunk.objects.create(
            dataset=segment.dataset,
            document=segment.document,
            segment=segment,
            position=last_pos + 1,
            content=content,
            word_count=len(content),
            index_node_id=str(uuid.uuid4()),
            index_node_hash=compute_text_hash(content),
            chunk_type=KnowledgeChildChunk.TYPE_CUSTOMIZED,
            created_by=request.user,
        )
        index_single_segment(segment, explicit_keywords=segment.keywords or None)
        return Response(serialize_child_chunk(child), status=status.HTTP_201_CREATED)


class ChildChunkDetailView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def patch(self, request, dataset_id, document_id, segment_id, child_id):
        child = get_object_or_404(
            KnowledgeChildChunk.objects.select_related("dataset", "segment", "document"),
            id=child_id,
            segment_id=segment_id,
            document_id=document_id,
            dataset_id=dataset_id,
        )
        require_dataset_manage(request.user, child.dataset)
        content = str((request.data or {}).get("content") or "").strip()
        if not content:
            raise ValueError("子分段内容不能为空。")
        child.content = content
        child.word_count = len(content)
        child.index_node_hash = compute_text_hash(content)
        child.chunk_type = KnowledgeChildChunk.TYPE_CUSTOMIZED
        child.save()
        index_single_segment(child.segment, explicit_keywords=child.segment.keywords or None)
        return Response(serialize_child_chunk(child))

    @handle_api_errors
    def delete(self, request, dataset_id, document_id, segment_id, child_id):
        child = get_object_or_404(
            KnowledgeChildChunk.objects.select_related("dataset", "segment"),
            id=child_id,
            segment_id=segment_id,
            document_id=document_id,
            dataset_id=dataset_id,
        )
        require_dataset_manage(request.user, child.dataset)
        segment = child.segment
        child.delete()
        index_single_segment(segment, explicit_keywords=segment.keywords or None)
        return Response(status=status.HTTP_204_NO_CONTENT)


class MetadataFieldListCreateView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_view(request.user, dataset)
        return Response(serialize_metadata_fields(dataset))

    @handle_api_errors
    def post(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_manage(request.user, dataset)
        data = request.data if isinstance(request.data, dict) else {}
        name = str(data.get("name") or "").strip()
        field_type = str(data.get("field_type") or KnowledgeMetadataField.TYPE_STRING).strip()
        if not name:
            raise ValueError("元数据字段名称不能为空。")
        if field_type not in {
            KnowledgeMetadataField.TYPE_STRING,
            KnowledgeMetadataField.TYPE_NUMBER,
            KnowledgeMetadataField.TYPE_TIME,
        }:
            raise ValueError("元数据字段类型仅支持 string、number 或 time。")
        if KnowledgeMetadataField.objects.filter(dataset=dataset, name=name).exists():
            raise ValueError(f"元数据字段 '{name}' 已存在。")
        field = KnowledgeMetadataField.objects.create(
            dataset=dataset,
            name=name[:255],
            field_type=field_type,
            created_by=request.user,
        )
        return Response(
            {"id": str(field.id), "name": field.name, "field_type": field.field_type, "is_built_in": False},
            status=status.HTTP_201_CREATED,
        )


class MetadataFieldDetailView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def patch(self, request, dataset_id, field_id):
        field = get_object_or_404(KnowledgeMetadataField.objects.select_related("dataset"), id=field_id, dataset_id=dataset_id)
        require_dataset_manage(request.user, field.dataset)
        name = str((request.data or {}).get("name") or "").strip()
        if not name:
            raise ValueError("元数据字段名称不能为空。")
        old_name = field.name
        field.name = name[:255]
        field.save(update_fields=["name", "updated_at"])
        if old_name != field.name:
            for doc in KnowledgeDocument.objects.filter(dataset=field.dataset):
                metadata = dict(doc.doc_metadata or {})
                if old_name in metadata:
                    metadata[field.name] = metadata.pop(old_name)
                    doc.doc_metadata = metadata
                    doc.save(update_fields=["doc_metadata", "updated_at"])
        return Response({"id": str(field.id), "name": field.name, "field_type": field.field_type, "is_built_in": False})

    @handle_api_errors
    def delete(self, request, dataset_id, field_id):
        field = get_object_or_404(KnowledgeMetadataField.objects.select_related("dataset"), id=field_id, dataset_id=dataset_id)
        require_dataset_manage(request.user, field.dataset)
        field_name = field.name
        dataset = field.dataset
        field.delete()
        for doc in KnowledgeDocument.objects.filter(dataset=dataset):
            metadata = dict(doc.doc_metadata or {})
            if field_name in metadata:
                metadata.pop(field_name, None)
                doc.doc_metadata = metadata
                doc.save(update_fields=["doc_metadata", "updated_at"])
        return Response(status=status.HTTP_204_NO_CONTENT)


class DocumentMetadataBatchView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def post(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_manage(request.user, dataset)
        data = request.data if isinstance(request.data, dict) else {}
        operations = data.get("operation_data") or []
        if not isinstance(operations, list):
            raise ValueError("operation_data 必须是数组。")
        updated_count = 0
        for item in operations:
            doc_id = str(item.get("document_id") or "").strip()
            metadata_map = item.get("metadata")
            if not doc_id or not isinstance(metadata_map, dict):
                continue
            document = KnowledgeDocument.objects.filter(id=doc_id, dataset=dataset).first()
            if document is None:
                continue
            document.doc_metadata = {**(document.doc_metadata or {}), **metadata_map}
            document.save(update_fields=["doc_metadata", "updated_at"])
            updated_count += 1
        return Response({"updated_count": updated_count})


class HitTestingView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def post(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_view(request.user, dataset)
        data = request.data if isinstance(request.data, dict) else {}
        query = str(data.get("query") or "").strip()
        if not query:
            raise ValueError("请输入测试查询语句。")
        retrieval_model = data.get("retrieval_model") if isinstance(data.get("retrieval_model"), dict) else None
        metadata_conditions = (
            data.get("metadata_filtering_conditions")
            if isinstance(data.get("metadata_filtering_conditions"), dict)
            else None
        )
        records = retrieve_dataset(
            dataset=dataset,
            query=query,
            user=request.user,
            retrieval_model_override=retrieval_model,
            metadata_conditions=metadata_conditions,
            source=KnowledgeQueryLog.SOURCE_HIT_TESTING,
            record_query_log=True,
            increment_hit_count=True,
        )
        return Response({"query": {"content": query}, "records": records})


class QueryLogListView(APIView):
    permission_classes = [IsAuthenticated]

    @handle_api_errors
    def get(self, request, dataset_id):
        dataset = get_object_or_404(KnowledgeDataset, id=dataset_id)
        require_dataset_view(request.user, dataset)
        logs = list(dataset.query_logs.select_related("created_by").order_by("-created_at")[:50])
        return Response([serialize_query_log(item) for item in logs])
