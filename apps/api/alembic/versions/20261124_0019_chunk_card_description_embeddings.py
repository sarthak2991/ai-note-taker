"""Persist semantic embeddings for chunk-card descriptions.

Revision ID: 20261124_0019
Revises: 20261121_0018
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261124_0019"
down_revision: str | Sequence[str] | None = "20261121_0018"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("chunk_cards", sa.Column("description_embedding_model_name", sa.String(120)))
    op.add_column("chunk_cards", sa.Column("description_embedding_model_revision", sa.String(120)))
    op.add_column("chunk_cards", sa.Column("description_embedding_input_checksum", sa.String(128)))
    op.add_column("chunk_cards", sa.Column("description_vector_data", sa.JSON()))


def downgrade() -> None:
    op.drop_column("chunk_cards", "description_vector_data")
    op.drop_column("chunk_cards", "description_embedding_input_checksum")
    op.drop_column("chunk_cards", "description_embedding_model_revision")
    op.drop_column("chunk_cards", "description_embedding_model_name")
