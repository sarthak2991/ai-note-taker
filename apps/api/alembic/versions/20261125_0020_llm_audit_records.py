"""Add encrypted production LLM audit records.

Revision ID: 20261125_0020
Revises: 20261124_0019
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision = "20261125_0020"
down_revision: str | Sequence[str] | None = "20261124_0019"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "llm_audit_records",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("workspace_id", sa.String(length=36), sa.ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False),
        sa.Column("ai_run_id", sa.String(length=36), sa.ForeignKey("ai_runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("requested_by_user_id", sa.String(length=36), sa.ForeignKey("users.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("provider", sa.String(length=50), nullable=False),
        sa.Column("model", sa.String(length=100), nullable=False),
        sa.Column("attempt_number", sa.Integer(), nullable=False),
        sa.Column("validation", sa.JSON(), nullable=False),
        sa.Column("encrypted_request", sa.Text()),
        sa.Column("encrypted_response", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_llm_audit_records_workspace_created", "llm_audit_records", ["workspace_id", "created_at"])
    op.create_index("ix_llm_audit_records_run_attempt", "llm_audit_records", ["ai_run_id", "attempt_number"])


def downgrade() -> None:
    op.drop_index("ix_llm_audit_records_run_attempt", table_name="llm_audit_records")
    op.drop_index("ix_llm_audit_records_workspace_created", table_name="llm_audit_records")
    op.drop_table("llm_audit_records")
