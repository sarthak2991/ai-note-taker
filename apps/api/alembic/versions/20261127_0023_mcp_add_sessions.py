"""Add encrypted, expiring MCP Add-to-Notes sessions.

Revision ID: 20261127_0023
Revises: 20261126_0022
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261127_0023"
down_revision: str | Sequence[str] | None = "20261126_0022"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "mcp_add_sessions",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column(
            "workspace_id",
            sa.String(length=36),
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "requested_by_user_id",
            sa.String(length=36),
            sa.ForeignKey("users.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("encrypted_selected_content", sa.Text()),
        sa.Column("content_digest", sa.String(length=64), nullable=False),
        sa.Column("idempotency_key_hash", sa.String(length=64), nullable=False),
        sa.Column("item_count", sa.Integer(), nullable=False),
        sa.Column("character_count", sa.Integer(), nullable=False),
        sa.Column("browser_state_hash", sa.String(length=64), nullable=False, unique=True),
        sa.Column("confirmation_token_hash", sa.String(length=64)),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint(
            "workspace_id",
            "requested_by_user_id",
            "idempotency_key_hash",
            name="uq_mcp_add_sessions_owner_idempotency",
        ),
    )
    op.create_index("ix_mcp_add_sessions_expiry", "mcp_add_sessions", ["status", "expires_at"])


def downgrade() -> None:
    op.drop_index("ix_mcp_add_sessions_expiry", table_name="mcp_add_sessions")
    op.drop_table("mcp_add_sessions")
