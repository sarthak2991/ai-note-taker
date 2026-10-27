"""Optimize durable extraction-job polling.

Revision ID: 20261026_0009
Revises: 20261026_0008
"""

from collections.abc import Sequence

from alembic import op

revision = "20261026_0009"
down_revision: str | Sequence[str] | None = "20261026_0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "ix_extraction_jobs_status_available_at",
        "extraction_jobs",
        ["status", "available_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_extraction_jobs_status_available_at", table_name="extraction_jobs")
