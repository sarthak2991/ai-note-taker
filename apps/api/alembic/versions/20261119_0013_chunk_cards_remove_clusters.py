"""Add heading-aware chunk cards and remove automatic topic clusters.

Revision ID: 20261119_0013
Revises: 20261104_0012
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision = "20261119_0013"
down_revision: str | Sequence[str] | None = "20261104_0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "chunk_cards",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("workspace_id", sa.String(length=36), nullable=False),
        sa.Column("content_chunk_id", sa.String(length=36), nullable=False),
        sa.Column("model_name", sa.String(length=120), nullable=False),
        sa.Column("model_revision", sa.String(length=120), nullable=False),
        sa.Column("input_checksum", sa.String(length=128), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("importance", sa.String(length=20), nullable=False),
        sa.Column("coverage_roles", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["content_chunk_id"], ["content_chunks.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "content_chunk_id",
            "model_name",
            "model_revision",
            "input_checksum",
            name="uq_chunk_cards_active_input",
        ),
    )
    op.create_index("ix_chunk_cards_workspace_id", "chunk_cards", ["workspace_id"])
    op.create_index("ix_chunk_cards_content_chunk_id", "chunk_cards", ["content_chunk_id"])
    op.create_index(
        "ix_chunk_cards_workspace_importance", "chunk_cards", ["workspace_id", "importance"]
    )
    op.drop_table("topic_cluster_members")
    op.drop_table("topic_clusters")


def downgrade() -> None:
    op.create_table(
        "topic_clusters",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("workspace_id", sa.String(length=36), nullable=False),
        sa.Column("model_name", sa.String(length=120), nullable=False),
        sa.Column("model_revision", sa.String(length=120), nullable=False),
        sa.Column("centroid_vector", sa.JSON(), nullable=False),
        sa.Column("label", sa.String(length=255), nullable=False),
        sa.Column("member_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "topic_cluster_members",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("topic_cluster_id", sa.String(length=36), nullable=False),
        sa.Column("content_chunk_id", sa.String(length=36), nullable=False),
        sa.Column("similarity", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.drop_table("chunk_cards")
