"""Link Add-to-Notes approvals to their encrypted review session.

Revision ID: 20261128_0025
Revises: 20261127_0024
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261128_0025"
down_revision: str | Sequence[str] | None = "20261127_0024"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("approval_requests") as batch:
        batch.add_column(sa.Column("mcp_add_session_id", sa.String(length=36), nullable=True))
        batch.create_foreign_key(
            "fk_approval_requests_mcp_add_session",
            "mcp_add_sessions",
            ["mcp_add_session_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch.create_index("ix_approval_requests_mcp_add_session_id", ["mcp_add_session_id"])


def downgrade() -> None:
    with op.batch_alter_table("approval_requests") as batch:
        batch.drop_index("ix_approval_requests_mcp_add_session_id")
        batch.drop_constraint("fk_approval_requests_mcp_add_session", type_="foreignkey")
        batch.drop_column("mcp_add_session_id")
