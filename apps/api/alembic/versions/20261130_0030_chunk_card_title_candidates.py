"""Add separate document-title candidates to chunk cards.

Revision ID: 20261130_0030
Revises: 20261130_0029
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261130_0030"
down_revision: str | Sequence[str] | None = "20261130_0029"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "chunk_cards",
        sa.Column("document_title_candidates", sa.JSON(), nullable=False, server_default="[]"),
    )


def downgrade() -> None:
    op.drop_column("chunk_cards", "document_title_candidates")
