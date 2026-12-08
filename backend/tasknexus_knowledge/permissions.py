from __future__ import annotations

from typing import Any

from config.permissions import check_project_permission
from django.db.models import Q, QuerySet
from projects.models import Project
from rest_framework.exceptions import PermissionDenied

from .models import KnowledgeDataset, KnowledgeDatasetPermission


class KnowledgePermissionError(PermissionDenied):
    pass


def get_project_or_raise(project_id: Any) -> Project:
    try:
        parsed_id = int(project_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("无效的 project_id。") from exc
    project = Project.objects.filter(id=parsed_id).first()
    if project is None:
        raise LookupError("所属项目不存在。")
    return project


def has_project_action(user, project: Project, action: str) -> bool:
    try:
        check_project_permission(user, project, action)
        return True
    except PermissionDenied:
        return False


def list_user_project_ids(user, action: str = "knowledge.view") -> list[int]:
    if getattr(user, "platform_role", "") == "OWNER" or getattr(user, "is_superuser", False):
        return list(Project.objects.values_list("id", flat=True))
    projects = Project.objects.filter(members__user=user).distinct()
    return [project.id for project in projects if has_project_action(user, project, action)]


def can_view_dataset(user, dataset: KnowledgeDataset) -> bool:
    if getattr(user, "platform_role", "") == "OWNER" or getattr(user, "is_superuser", False):
        return True
    if dataset.created_by_id == user.id:
        return True

    project = Project.objects.filter(id=dataset.project_id).first()
    in_project = project is not None and has_project_action(user, project, "knowledge.view")

    if dataset.permission == KnowledgeDataset.PERMISSION_ONLY_ME:
        return False
    if dataset.permission == KnowledgeDataset.PERMISSION_PARTIAL_MEMBERS:
        is_explicit = KnowledgeDatasetPermission.objects.filter(dataset=dataset, user=user).exists()
        if is_explicit:
            return True
        return bool(dataset.is_shared and list_user_project_ids(user, "knowledge.view"))
    if in_project:
        return True
    if dataset.is_shared and list_user_project_ids(user, "knowledge.view"):
        return True
    return False


def can_manage_dataset(user, dataset: KnowledgeDataset) -> bool:
    if getattr(user, "platform_role", "") == "OWNER" or getattr(user, "is_superuser", False):
        return True
    if dataset.created_by_id == user.id:
        return True
    project = Project.objects.filter(id=dataset.project_id).first()
    if project is None:
        return False
    if not has_project_action(user, project, "knowledge.manage"):
        return False
    if dataset.permission == KnowledgeDataset.PERMISSION_ONLY_ME:
        return False
    if dataset.permission == KnowledgeDataset.PERMISSION_PARTIAL_MEMBERS:
        return KnowledgeDatasetPermission.objects.filter(dataset=dataset, user=user).exists()
    return True


def require_dataset_view(user, dataset: KnowledgeDataset) -> None:
    if not can_view_dataset(user, dataset):
        raise KnowledgePermissionError("没有访问该知识库的权限。")


def require_dataset_manage(user, dataset: KnowledgeDataset) -> None:
    if not can_manage_dataset(user, dataset):
        raise KnowledgePermissionError("没有管理该知识库的权限。")


def filter_accessible_datasets(
    user,
    *,
    project_id: int | None = None,
    include_shared: bool = True,
) -> QuerySet[KnowledgeDataset]:
    if getattr(user, "platform_role", "") == "OWNER" or getattr(user, "is_superuser", False):
        queryset = KnowledgeDataset.objects.all()
        if project_id is not None:
            if include_shared:
                queryset = queryset.filter(Q(project_id=project_id) | Q(is_shared=True))
            else:
                queryset = queryset.filter(project_id=project_id)
        return queryset

    viewable_project_ids = list_user_project_ids(user, "knowledge.view")
    explicit_dataset_ids = list(
        KnowledgeDatasetPermission.objects.filter(user=user).values_list("dataset_id", flat=True)
    )

    access_filter = Q(created_by=user)
    if viewable_project_ids:
        access_filter |= Q(
            project_id__in=viewable_project_ids,
            permission=KnowledgeDataset.PERMISSION_PROJECT_MEMBERS,
        )
        access_filter |= Q(id__in=explicit_dataset_ids)
        if include_shared:
            access_filter |= Q(
                is_shared=True,
                permission__in=[
                    KnowledgeDataset.PERMISSION_PROJECT_MEMBERS,
                    KnowledgeDataset.PERMISSION_PARTIAL_MEMBERS,
                ],
            )
    else:
        access_filter |= Q(id__in=explicit_dataset_ids)

    queryset = KnowledgeDataset.objects.filter(access_filter).distinct()
    if project_id is not None:
        if include_shared:
            queryset = queryset.filter(Q(project_id=project_id) | Q(is_shared=True))
        else:
            queryset = queryset.filter(project_id=project_id)
    return queryset
