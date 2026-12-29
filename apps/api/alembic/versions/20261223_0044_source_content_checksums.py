"""Track source-byte checksums for content freshness and safe derivation reuse.

Revision ID: 20261223_0044
Revises: 20261223_0043
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261223_0044"
down_revision: str | Sequence[str] | None = "20261223_0043"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("note_versions", sa.Column("content_extraction_id", sa.String(36), nullable=True))
    op.create_index("ix_note_versions_content_extraction_id", "note_versions", ["content_extraction_id"])
    op.add_column("attachments", sa.Column("content_checksum", sa.String(128), nullable=True))
    op.add_column("attachments", sa.Column("content_revision_id", sa.String(255), nullable=True))
    op.add_column("attachments", sa.Column("content_extraction_id", sa.String(36), nullable=True))
    op.create_index("ix_attachments_content_extraction_id", "attachments", ["content_extraction_id"])
    op.add_column(
        "content_extractions", sa.Column("source_checksum", sa.String(128), nullable=True)
    )
    op.add_column(
        "content_extractions", sa.Column("source_mime_type", sa.String(255), nullable=True)
    )
    op.add_column("extraction_jobs", sa.Column("source_checksum", sa.String(128), nullable=True))
    op.create_index(
        "ix_content_extractions_source_checksum",
        "content_extractions",
        ["source_checksum"],
    )
    op.create_index("ix_extraction_jobs_source_checksum", "extraction_jobs", ["source_checksum"])


def downgrade() -> None:
    op.drop_index("ix_extraction_jobs_source_checksum", table_name="extraction_jobs")
    op.drop_index("ix_content_extractions_source_checksum", table_name="content_extractions")
    op.drop_column("extraction_jobs", "source_checksum")
    op.drop_column("content_extractions", "source_checksum")
    op.drop_column("content_extractions", "source_mime_type")
    op.drop_index("ix_attachments_content_extraction_id", table_name="attachments")
    op.drop_column("attachments", "content_extraction_id")
    op.drop_column("attachments", "content_revision_id")
    op.drop_column("attachments", "content_checksum")
    op.drop_index("ix_note_versions_content_extraction_id", table_name="note_versions")
    op.drop_column("note_versions", "content_extraction_id")
