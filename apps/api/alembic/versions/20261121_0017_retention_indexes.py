"""Add indexes for bounded stale-index retention.

Revision ID: 20261121_0017
Revises: 20261120_0016
"""

from collections.abc import Sequence

from alembic import op

revision = "20261121_0017"
down_revision: str | Sequence[str] | None = "20261120_0016"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index("ix_note_versions_note_created", "note_versions", ["note_id", "created_at"])
    op.create_index(
        "ix_content_extractions_note_status_completed",
        "content_extractions",
        ["note_version_id", "status", "completed_at"],
    )
    op.create_index(
        "ix_content_extractions_attachment_status_completed",
        "content_extractions",
        ["attachment_id", "status", "completed_at"],
    )
    op.create_index(
        "ix_extraction_jobs_note_status", "extraction_jobs", ["note_version_id", "status"]
    )
    op.create_index(
        "ix_extraction_jobs_attachment_revision_status",
        "extraction_jobs",
        ["attachment_id", "source_revision_id", "status"],
    )
    op.create_index(
        "ix_approval_requests_status_expected_revision",
        "approval_requests",
        ["status", "expected_drive_revision_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_approval_requests_status_expected_revision", table_name="approval_requests")
    op.drop_index("ix_extraction_jobs_attachment_revision_status", table_name="extraction_jobs")
    op.drop_index("ix_extraction_jobs_note_status", table_name="extraction_jobs")
    op.drop_index(
        "ix_content_extractions_attachment_status_completed",
        table_name="content_extractions",
    )
    op.drop_index("ix_content_extractions_note_status_completed", table_name="content_extractions")
    op.drop_index("ix_note_versions_note_created", table_name="note_versions")
