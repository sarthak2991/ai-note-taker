"""Persist durable approval execution identities and reconciliation state.

Revision ID: 20261208_0039
Revises: 20261207_0038
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261208_0039"
down_revision: str | Sequence[str] | None = "20261207_0038"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "approval_executions",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("workspace_id", sa.String(length=36), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("requested_by_user_id", sa.String(length=36), sa.ForeignKey("users.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("request_hash", sa.String(length=64), nullable=False),
        sa.Column("reviewed_approval_ids", sa.JSON(), nullable=False),
        sa.Column("selected_approval_ids", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("target_note_id", sa.String(length=36), nullable=True),
        sa.Column("drive_file_id", sa.String(length=255), nullable=True),
        sa.Column("expected_content_hash", sa.String(length=64), nullable=True),
        sa.Column("desired_content_hash", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_code", sa.String(length=80), nullable=True),
    )
    op.create_index(
        "ix_approval_executions_workspace_status",
        "approval_executions",
        ["workspace_id", "status"],
    )
    with op.batch_alter_table("approval_requests") as batch:
        batch.add_column(sa.Column("execution_id", sa.String(length=36), nullable=True))
        batch.create_index("ix_approval_requests_execution_id", ["execution_id"])
        batch.create_foreign_key(
            "fk_approval_requests_execution_id_approval_executions",
            "approval_executions",
            ["execution_id"],
            ["id"],
            ondelete="SET NULL",
        )


def downgrade() -> None:
    with op.batch_alter_table("approval_requests") as batch:
        batch.drop_constraint(
            "fk_approval_requests_execution_id_approval_executions", type_="foreignkey"
        )
        batch.drop_index("ix_approval_requests_execution_id")
        batch.drop_column("execution_id")
    op.drop_index("ix_approval_executions_workspace_status", table_name="approval_executions")
    op.drop_table("approval_executions")
