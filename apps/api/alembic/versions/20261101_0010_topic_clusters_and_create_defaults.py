"""Add topic clusters and workspace create defaults.

Revision ID: 20261101_0010
Revises: 20261026_0009
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision = "20261101_0010"
down_revision: str | Sequence[str] | None = "20261026_0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("workspaces") as batch:
        batch.add_column(sa.Column("default_create_instruction", sa.Text(), nullable=True))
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
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_topic_clusters_workspace_model", "topic_clusters",
        ["workspace_id", "model_name", "model_revision"],
    )
    op.create_index("ix_topic_clusters_workspace_id", "topic_clusters", ["workspace_id"])
    op.create_table(
        "topic_cluster_members",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("topic_cluster_id", sa.String(length=36), nullable=False),
        sa.Column("content_chunk_id", sa.String(length=36), nullable=False),
        sa.Column("similarity", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["topic_cluster_id"], ["topic_clusters.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["content_chunk_id"], ["content_chunks.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("topic_cluster_id", "content_chunk_id", name="uq_topic_cluster_member"),
    )
    op.create_index("ix_topic_cluster_members_chunk", "topic_cluster_members", ["content_chunk_id"])
    op.create_index("ix_topic_cluster_members_topic_cluster_id", "topic_cluster_members", ["topic_cluster_id"])


def downgrade() -> None:
    op.drop_index("ix_topic_cluster_members_topic_cluster_id", table_name="topic_cluster_members")
    op.drop_index("ix_topic_cluster_members_chunk", table_name="topic_cluster_members")
    op.drop_table("topic_cluster_members")
    op.drop_index("ix_topic_clusters_workspace_id", table_name="topic_clusters")
    op.drop_index("ix_topic_clusters_workspace_model", table_name="topic_clusters")
    op.drop_table("topic_clusters")
    with op.batch_alter_table("workspaces") as batch:
        batch.drop_column("default_create_instruction")
