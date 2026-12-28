from datetime import timedelta

from django.test import TestCase

from time_utils.utils import now
from users.models import User

from .cleanup import (
    execute_expired_mcp_leases,
    execute_query_logs,
    preview_expired_mcp_leases,
    preview_query_logs,
)
from .models import KnowledgeDataset, KnowledgeMcpLease, KnowledgeQueryLog


class KnowledgeCleanupTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="kb_cleanup_user", password="secret")
        self.dataset = KnowledgeDataset.objects.create(
            project_id=1,
            name="Test Dataset",
            created_by=self.user,
        )

    def test_query_logs_and_expired_mcp_leases_cleanup(self):
        old_time = now() - timedelta(days=100)
        old_log = KnowledgeQueryLog.objects.create(
            dataset=self.dataset,
            content="old query",
            created_by=self.user,
        )
        KnowledgeQueryLog.objects.filter(id=old_log.id).update(created_at=old_time)
        recent_log = KnowledgeQueryLog.objects.create(
            dataset=self.dataset,
            content="recent query",
            created_by=self.user,
        )

        expired_lease = KnowledgeMcpLease.objects.create(
            lease_id="lease-expired",
            token_hash="hash-1",
            project_id=1,
            user=self.user,
            expires_at=now() - timedelta(days=10),
        )
        active_lease = KnowledgeMcpLease.objects.create(
            lease_id="lease-active",
            token_hash="hash-2",
            project_id=1,
            user=self.user,
            expires_at=now() + timedelta(days=1),
        )

        self.assertEqual(preview_query_logs(90, 0, 100).deleted_count, 1)
        self.assertEqual(execute_query_logs(90, 0, 50, 100).deleted_count, 1)
        self.assertFalse(KnowledgeQueryLog.objects.filter(id=old_log.id).exists())
        self.assertTrue(KnowledgeQueryLog.objects.filter(id=recent_log.id).exists())

        self.assertEqual(preview_expired_mcp_leases(7, 0, 100).deleted_count, 1)
        self.assertEqual(execute_expired_mcp_leases(7, 0, 50, 100).deleted_count, 1)
        self.assertFalse(KnowledgeMcpLease.objects.filter(id=expired_lease.id).exists())
        self.assertTrue(KnowledgeMcpLease.objects.filter(id=active_lease.id).exists())
