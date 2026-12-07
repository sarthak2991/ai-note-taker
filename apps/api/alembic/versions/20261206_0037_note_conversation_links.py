"""Persist approved assistant conversations on notes.

Revision ID: 20261206_0037
Revises: 20261204_0036
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261206_0037"
down_revision: str | Sequence[str] | None = "20261204_0036"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "note_conversation_links",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("note_id", sa.String(length=36), nullable=False),
        sa.Column("conversation_id", sa.String(length=36), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["conversation_id"], ["ai_conversations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["note_id"], ["notes.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("note_id", "conversation_id", name="uq_note_conversation_links_edge"),
    )
    op.create_index(
        "ix_note_conversation_links_conversation",
        "note_conversation_links",
        ["conversation_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_note_conversation_links_conversation",
        table_name="note_conversation_links",
    )
    op.drop_table("note_conversation_links")
