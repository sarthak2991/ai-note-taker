"""Add generated retrieval topics to chunk cards.

Revision ID: 20261130_0029
Revises: 20261129_0028
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261130_0029"
down_revision: str | Sequence[str] | None = "20261129_0028"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "chunk_cards", sa.Column("topics", sa.JSON(), nullable=False, server_default="[]")
    )


def downgrade() -> None:
    op.drop_column("chunk_cards", "topics")
