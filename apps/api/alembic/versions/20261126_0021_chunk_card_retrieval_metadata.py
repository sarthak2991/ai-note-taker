"""Add strict create-note retrieval metadata to chunk cards.

Revision ID: 20261126_0021
Revises: 20261125_0020
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261126_0021"
down_revision: str | Sequence[str] | None = "20261125_0020"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "chunk_cards", sa.Column("document_title", sa.String(400), nullable=False, server_default="")
    )
    op.add_column(
        "chunk_cards", sa.Column("section_topic", sa.String(400), nullable=False, server_default="")
    )
    op.add_column(
        "chunk_cards", sa.Column("has_equation", sa.Boolean(), nullable=False, server_default=sa.false())
    )
    op.add_column(
        "chunk_cards", sa.Column("has_table", sa.Boolean(), nullable=False, server_default=sa.false())
    )


def downgrade() -> None:
    op.drop_column("chunk_cards", "has_table")
    op.drop_column("chunk_cards", "has_equation")
    op.drop_column("chunk_cards", "section_topic")
    op.drop_column("chunk_cards", "document_title")
