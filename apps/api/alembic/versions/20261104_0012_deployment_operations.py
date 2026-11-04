"""Add durable deployment operation queue and status events.

Revision ID: 20261104_0012
Revises: 20261103_0011
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision = "20261104_0012"
down_revision: str | Sequence[str] | None = "20261103_0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "deployment_operations",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("service", sa.String(length=80), nullable=False),
        sa.Column("action", sa.String(length=20), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("requested_by_email", sa.String(length=320), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("message", sa.String(length=255), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_deployment_operations_status_created", "deployment_operations", ["status", "created_at"]
    )
    op.create_table(
        "deployment_operation_events",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("operation_id", sa.String(length=36), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("message", sa.String(length=255), nullable=False),
        sa.ForeignKeyConstraint(["operation_id"], ["deployment_operations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_deployment_operation_events_operation_created",
        "deployment_operation_events",
        ["operation_id", "created_at"],
    )


def downgrade() -> None:
    op.drop_table("deployment_operation_events")
    op.drop_table("deployment_operations")
