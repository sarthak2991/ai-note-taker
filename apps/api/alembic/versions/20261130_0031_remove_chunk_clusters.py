"""Remove obsolete chunk-cluster persistence.

Revision ID: 20261130_0031
Revises: 20261130_0030
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261130_0031"
down_revision: str | Sequence[str] | None = "20261130_0030"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_table("chunk_cluster_members")
    op.drop_index("ix_chunk_clusters_extraction", table_name="chunk_clusters")
    op.drop_table("chunk_clusters")


def downgrade() -> None:
    op.create_table(
        "chunk_clusters",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "workspace_id",
            sa.String(36),
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "content_extraction_id",
            sa.String(36),
            sa.ForeignKey("content_extractions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("centroid_vector", sa.JSON(), nullable=False),
        sa.Column(
            "representative_chunk_id",
            sa.String(36),
            sa.ForeignKey("content_chunks.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("label", sa.Text(), nullable=False),
        sa.Column("member_count", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_chunk_clusters_extraction", "chunk_clusters", ["content_extraction_id"])
    op.create_table(
        "chunk_cluster_members",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "chunk_cluster_id",
            sa.String(36),
            sa.ForeignKey("chunk_clusters.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "content_chunk_id",
            sa.String(36),
            sa.ForeignKey("content_chunks.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("similarity", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("chunk_cluster_id", "content_chunk_id", name="uq_chunk_cluster_member"),
    )
