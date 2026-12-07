"""Remove transcript content storage from PostgreSQL.

Revision ID: 20261207_0038
Revises: 20261206_0037
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261207_0038"
down_revision: str | Sequence[str] | None = "20261206_0037"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_table("ai_messages")
    op.drop_column("ai_conversations", "title")


def downgrade() -> None:
    # Recreate an empty legacy table; transcript data is intentionally not restored.
    op.add_column("ai_conversations", sa.Column("title", sa.String(255), nullable=True))
    op.create_table(
        "ai_messages",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "conversation_id",
            sa.String(36),
            sa.ForeignKey("ai_conversations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_ai_messages_conversation_id", "ai_messages", ["conversation_id"])
