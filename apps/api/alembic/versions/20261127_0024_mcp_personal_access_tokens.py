"""Add hash-only MCP personal access tokens.

Revision ID: 20261127_0024
Revises: 20261127_0023
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261127_0024"
down_revision: str | Sequence[str] | None = "20261127_0023"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "mcp_personal_access_tokens",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("workspace_id", sa.String(length=36), nullable=False),
        sa.Column("requested_by_user_id", sa.String(length=36), nullable=False),
        sa.Column("label", sa.String(length=100), nullable=False),
        sa.Column("token_prefix", sa.String(length=16), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("scopes", sa.String(length=255), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True)),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.Column("last_used_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["requested_by_user_id"], ["users.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("token_prefix", name="uq_mcp_personal_access_tokens_prefix"),
    )
    op.create_index(
        "ix_mcp_personal_access_tokens_owner",
        "mcp_personal_access_tokens",
        ["workspace_id", "requested_by_user_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_mcp_personal_access_tokens_owner", table_name="mcp_personal_access_tokens")
    op.drop_table("mcp_personal_access_tokens")
