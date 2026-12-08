from django.urls import path

from .public_views import PublicDifyRetrievalView

urlpatterns = [
    path("retrieval", PublicDifyRetrievalView.as_view(), name="knowledge-public-retrieval-no-slash"),
    path("retrieval/", PublicDifyRetrievalView.as_view(), name="knowledge-public-retrieval"),
]
