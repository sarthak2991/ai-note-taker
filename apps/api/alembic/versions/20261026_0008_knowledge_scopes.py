"""Add personal, folder, and global knowledge scopes.

Revision ID: 20261026_0008
Revises: 20261025_0007
Create Date: 2026-10-26
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "20261026_0008"
down_revision: str | None = "20261025_0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "knowledge_scope_folders",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("workspace_id", sa.String(length=36), nullable=False),
        sa.Column("scope_key", sa.String(length=255), nullable=False),
        sa.Column("scope_type", sa.String(length=20), nullable=False),
        sa.Column("drive_folder_id", sa.String(length=255), nullable=False),
        sa.Column("owner_user_id", sa.String(length=36), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "scope_type IN ('personal', 'folder', 'global')", name="ck_scope_folders_type"
        ),
        sa.ForeignKeyConstraint(["owner_user_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "workspace_id", "drive_folder_id", name="uq_scope_folders_workspace_drive"
        ),
        sa.UniqueConstraint("workspace_id", "scope_key", name="uq_scope_folders_workspace_key"),
    )
    op.create_index(
        "ix_knowledge_scope_folders_workspace_id",
        "knowledge_scope_folders",
        ["workspace_id"],
    )
    op.create_index(
        "ix_knowledge_scope_folders_owner_user_id",
        "knowledge_scope_folders",
        ["owner_user_id"],
    )
    with op.batch_alter_table("notes") as batch:
        batch.add_column(
            sa.Column(
                "knowledge_scope",
                sa.String(length=20),
                nullable=False,
                server_default="personal",
            )
        )
        batch.add_column(sa.Column("scope_folder_id", sa.String(length=255), nullable=True))
        batch.create_index("ix_notes_knowledge_scope", ["knowledge_scope"])
        batch.create_index("ix_notes_scope_folder_id", ["scope_folder_id"])
        batch.create_check_constraint(
            "ck_notes_knowledge_scope",
            "knowledge_scope IN ('personal', 'folder', 'global')",
        )
    with op.batch_alter_table("attachments") as batch:
        batch.add_column(
            sa.Column(
                "knowledge_scope",
                sa.String(length=20),
                nullable=False,
                server_default="personal",
            )
        )
        batch.add_column(sa.Column("scope_folder_id", sa.String(length=255), nullable=True))
        batch.create_index("ix_attachments_knowledge_scope", ["knowledge_scope"])
        batch.create_index("ix_attachments_scope_folder_id", ["scope_folder_id"])
        batch.create_check_constraint(
            "ck_attachments_knowledge_scope",
            "knowledge_scope IN ('personal', 'folder', 'global')",
        )


def downgrade() -> None:
    with op.batch_alter_table("attachments") as batch:
        batch.drop_constraint("ck_attachments_knowledge_scope", type_="check")
        batch.drop_index("ix_attachments_scope_folder_id")
        batch.drop_index("ix_attachments_knowledge_scope")
        batch.drop_column("scope_folder_id")
        batch.drop_column("knowledge_scope")
    with op.batch_alter_table("notes") as batch:
        batch.drop_constraint("ck_notes_knowledge_scope", type_="check")
        batch.drop_index("ix_notes_scope_folder_id")
        batch.drop_index("ix_notes_knowledge_scope")
        batch.drop_column("scope_folder_id")
        batch.drop_column("knowledge_scope")
    op.drop_index(
        "ix_knowledge_scope_folders_owner_user_id", table_name="knowledge_scope_folders"
    )
    op.drop_index(
        "ix_knowledge_scope_folders_workspace_id", table_name="knowledge_scope_folders"
    )
    op.drop_table("knowledge_scope_folders")
