from django.urls import path

from .stream_views import knowledge_mcp_stream_view

urlpatterns = [
    path("mcp/<str:lease_id>/", knowledge_mcp_stream_view, name="knowledge-mcp-stream"),
]
