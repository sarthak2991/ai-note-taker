"""Add ingestion jobs, citation chunks, and embedding state.

Revision ID: 20261023_0005
Revises: 20261023_0004
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision = "20261023_0005"
down_revision: str | None = "20261023_0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "extraction_jobs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("workspace_id", sa.String(36), nullable=False),
        sa.Column("note_version_id", sa.String(36)),
        sa.Column("attachment_id", sa.String(36)),
        sa.Column("source_key", sa.String(80), nullable=False),
        sa.Column("source_revision_id", sa.String(255), nullable=False),
        sa.Column("mime_type", sa.String(255), nullable=False),
        sa.Column("extractor_version", sa.String(80), nullable=False),
        sa.Column("status", sa.String(30), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("error_code", sa.String(80)),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("claimed_at", sa.DateTime(timezone=True)),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "(note_version_id IS NOT NULL AND attachment_id IS NULL) OR "
            "(note_version_id IS NULL AND attachment_id IS NOT NULL)",
            name="ck_extraction_jobs_one_source",
        ),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["note_version_id"], ["note_versions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["attachment_id"], ["attachments.id"], ondelete="CASCADE"),
        sa.UniqueConstraint(
            "workspace_id",
            "source_key",
            "source_revision_id",
            "extractor_version",
            name="uq_extraction_jobs_source_revision_extractor",
        ),
    )
    op.create_index("ix_extraction_jobs_workspace_id", "extraction_jobs", ["workspace_id"])
    op.create_index("ix_extraction_jobs_status", "extraction_jobs", ["status"])
    op.create_table(
        "content_chunks",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("workspace_id", sa.String(36), nullable=False),
        sa.Column("content_extraction_id", sa.String(36), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("section_path", sa.JSON()),
        sa.Column("page_start", sa.Integer()),
        sa.Column("page_end", sa.Integer()),
        sa.Column("line_start", sa.Integer()),
        sa.Column("line_end", sa.Integer()),
        sa.Column("character_start", sa.Integer(), nullable=False),
        sa.Column("character_end", sa.Integer(), nullable=False),
        sa.Column("content_checksum", sa.String(128), nullable=False),
        sa.Column("search_text", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["content_extraction_id"], ["content_extractions.id"], ondelete="CASCADE"
        ),
        sa.UniqueConstraint(
            "content_extraction_id",
            "ordinal",
            "content_checksum",
            name="uq_content_chunks_ordinal_checksum",
        ),
    )
    op.create_index("ix_content_chunks_workspace_id", "content_chunks", ["workspace_id"])
    op.create_index(
        "ix_content_chunks_content_extraction_id", "content_chunks", ["content_extraction_id"]
    )
    op.create_table(
        "content_embeddings",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("workspace_id", sa.String(36), nullable=False),
        sa.Column("content_chunk_id", sa.String(36), nullable=False),
        sa.Column("model_name", sa.String(120), nullable=False),
        sa.Column("model_revision", sa.String(120), nullable=False),
        sa.Column("input_checksum", sa.String(128), nullable=False),
        sa.Column("vector_data", sa.JSON()),
        sa.Column("status", sa.String(30), nullable=False),
        sa.Column("error_code", sa.String(80)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["content_chunk_id"], ["content_chunks.id"], ondelete="CASCADE"),
        sa.UniqueConstraint(
            "content_chunk_id",
            "model_name",
            "model_revision",
            "input_checksum",
            name="uq_content_embeddings_active_input",
        ),
    )
    op.create_index("ix_content_embeddings_workspace_id", "content_embeddings", ["workspace_id"])
    op.create_index(
        "ix_content_embeddings_content_chunk_id", "content_embeddings", ["content_chunk_id"]
    )


def downgrade() -> None:
    op.drop_table("content_embeddings")
    op.drop_table("content_chunks")
    op.drop_table("extraction_jobs")
