"""Cache display and reconciliation metadata for workspace items.

Revision ID: 20261204_0034
Revises: 20261202_0033
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261204_0034"
down_revision: str | Sequence[str] | None = "20261202_0033"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    for table_name in ("notes", "attachments"):
        op.add_column(table_name, sa.Column("drive_name", sa.String(length=255), nullable=True))
        op.add_column(
            table_name, sa.Column("drive_mime_type", sa.String(length=255), nullable=True)
        )
        op.add_column(
            table_name,
            sa.Column(
                "drive_parent_ids",
                sa.JSON(),
                nullable=False,
                server_default="[]",
            ),
        )
        op.add_column(
            table_name,
            sa.Column(
                "drive_trashed",
                sa.Boolean(),
                nullable=False,
                server_default=sa.false(),
            ),
        )
        op.add_column(
            table_name,
            sa.Column("drive_modified_at", sa.DateTime(timezone=True), nullable=True),
        )
        op.add_column(
            table_name,
            sa.Column("drive_revision_id", sa.String(length=255), nullable=True),
        )


def downgrade() -> None:
    for table_name in ("attachments", "notes"):
        for column_name in (
            "drive_revision_id",
            "drive_modified_at",
            "drive_trashed",
            "drive_parent_ids",
            "drive_mime_type",
            "drive_name",
        ):
            op.drop_column(table_name, column_name)
