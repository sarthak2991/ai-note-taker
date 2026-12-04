"""Add server-side grounded-answer markers.

Revision ID: 20261204_0035
Revises: 20261204_0034
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261204_0035"
down_revision: str | Sequence[str] | None = "20261204_0034"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "mcp_knowledge_answer_markers",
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
        sa.Column("answer_id", sa.String(length=36), nullable=False),
        sa.Column("question_digest", sa.String(length=64), nullable=False),
        sa.Column("answer_digest", sa.String(length=64), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False, unique=True),
        sa.Column("status", sa.String(length=20), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("consumed_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint("answer_id", name="uq_mcp_knowledge_answer_markers_answer"),
    )
    op.create_index(
        "ix_mcp_knowledge_answer_markers_expiry",
        "mcp_knowledge_answer_markers",
        ["status", "expires_at"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_mcp_knowledge_answer_markers_expiry", table_name="mcp_knowledge_answer_markers"
    )
    op.drop_table("mcp_knowledge_answer_markers")
