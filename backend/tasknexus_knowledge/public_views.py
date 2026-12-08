from __future__ import annotations

from rest_framework import status
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView
from users.authentication import PersonalAccessTokenAuthentication

from .models import KnowledgeDataset, KnowledgeQueryLog
from .permissions import require_dataset_view
from .rag.retrieval import retrieve_dataset


class PublicDifyRetrievalView(APIView):
    authentication_classes = [PersonalAccessTokenAuthentication]
    permission_classes = [IsAuthenticated]

    def post(self, request):
        data = request.data if isinstance(request.data, dict) else {}
        knowledge_id = str(data.get("knowledge_id") or "").strip()
        query = str(data.get("query") or "").strip()
        if not knowledge_id or not query:
            return Response(
                {"error_code": 2001, "error_msg": "knowledge_id 与 query 均不能为空。"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        dataset = KnowledgeDataset.objects.filter(id=knowledge_id).first()
        if dataset is None:
            return Response(
                {"error_code": 2001, "error_msg": "目标知识库不存在。"},
                status=status.HTTP_404_NOT_FOUND,
            )
        if not dataset.enable_api:
            return Response(
                {"error_code": 1002, "error_msg": "该知识库未启用外部检索 API。"},
                status=status.HTTP_403_FORBIDDEN,
            )
        require_dataset_view(request.user, dataset)

        retrieval_setting = data.get("retrieval_setting") if isinstance(data.get("retrieval_setting"), dict) else {}
        override = {}
        if retrieval_setting.get("top_k") not in (None, ""):
            override["top_k"] = int(retrieval_setting["top_k"])
        if retrieval_setting.get("score_threshold") not in (None, ""):
            override["score_threshold_enabled"] = True
            override["score_threshold"] = float(retrieval_setting["score_threshold"])

        metadata_condition = data.get("metadata_condition") if isinstance(data.get("metadata_condition"), dict) else None
        try:
            hits = retrieve_dataset(
                dataset=dataset,
                query=query,
                user=request.user,
                retrieval_model_override=override,
                metadata_conditions=metadata_condition,
                source=KnowledgeQueryLog.SOURCE_API,
            )
        except Exception as exc:
            return Response(
                {"error_code": 2002, "error_msg": str(exc)},
                status=status.HTTP_400_BAD_REQUEST,
            )

        records = []
        for hit in hits:
            content = hit["content"]
            if hit.get("answer"):
                content = f"Q: {content}\nA: {hit['answer']}"
            records.append(
                {
                    "content": content,
                    "score": hit["score"],
                    "title": hit["document_name"],
                    "metadata": {
                        **(hit.get("metadata") or {}),
                        "document_id": hit["document_id"],
                        "segment_id": hit["segment_id"],
                    },
                }
            )
        return Response({"records": records}, status=status.HTTP_200_OK)
