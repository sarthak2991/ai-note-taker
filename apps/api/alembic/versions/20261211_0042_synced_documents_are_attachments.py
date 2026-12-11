"""Move previously synced user documents from notes into attachments.

Revision ID: 20261211_0042
Revises: 20261210_0041
"""

from collections.abc import Sequence
import json

import sqlalchemy as sa
from alembic import op

revision: str = "20261211_0042"
down_revision: str | Sequence[str] | None = "20261210_0041"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    connection = op.get_bind()

    with op.batch_alter_table("note_versions") as batch:
        batch.alter_column("note_id", existing_type=sa.String(length=36), nullable=True)
        batch.add_column(sa.Column("attachment_id", sa.String(length=36), nullable=True))
        batch.create_foreign_key(
            "fk_note_versions_attachment_id_attachments",
            "attachments",
            ["attachment_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch.create_check_constraint(
            "ck_note_versions_one_source",
            "(note_id IS NOT NULL AND attachment_id IS NULL) OR "
            "(note_id IS NULL AND attachment_id IS NOT NULL)",
        )
        batch.create_index("ix_note_versions_attachment_id", ["attachment_id"])
        batch.create_index(
            "ix_note_versions_attachment_created", ["attachment_id", "created_at"]
        )

    op.create_table(
        "workspace_item_links",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("workspace_id", sa.String(length=36), nullable=False),
        sa.Column("source_note_id", sa.String(length=36), nullable=True),
        sa.Column("source_attachment_id", sa.String(length=36), nullable=True),
        sa.Column("target_note_id", sa.String(length=36), nullable=True),
        sa.Column("target_attachment_id", sa.String(length=36), nullable=True),
        sa.Column("link_type", sa.String(length=30), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "(source_note_id IS NOT NULL AND source_attachment_id IS NULL) OR "
            "(source_note_id IS NULL AND source_attachment_id IS NOT NULL)",
            name="ck_workspace_item_links_source",
        ),
        sa.CheckConstraint(
            "(target_note_id IS NOT NULL AND target_attachment_id IS NULL) OR "
            "(target_note_id IS NULL AND target_attachment_id IS NOT NULL)",
            name="ck_workspace_item_links_target",
        ),
        sa.CheckConstraint(
            "COALESCE(source_note_id, source_attachment_id) <> "
            "COALESCE(target_note_id, target_attachment_id)",
            name="ck_workspace_item_links_not_self",
        ),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_note_id"], ["notes.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["source_attachment_id"], ["attachments.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["target_note_id"], ["notes.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["target_attachment_id"], ["attachments.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    for name, column in (
        ("ix_workspace_item_links_source_note", "source_note_id"),
        ("ix_workspace_item_links_source_attachment", "source_attachment_id"),
        ("ix_workspace_item_links_target_note", "target_note_id"),
        ("ix_workspace_item_links_target_attachment", "target_attachment_id"),
    ):
        op.create_index(name, "workspace_item_links", [column])

    op.create_table(
        "workspace_item_conversation_links",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("note_id", sa.String(length=36), nullable=True),
        sa.Column("attachment_id", sa.String(length=36), nullable=True),
        sa.Column("conversation_id", sa.String(length=36), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "(note_id IS NOT NULL AND attachment_id IS NULL) OR "
            "(note_id IS NULL AND attachment_id IS NOT NULL)",
            name="ck_workspace_item_conversation_links_source",
        ),
        sa.ForeignKeyConstraint(["note_id"], ["notes.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["attachment_id"], ["attachments.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["conversation_id"], ["ai_conversations.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "note_id", "attachment_id", "conversation_id",
            name="uq_workspace_item_conversation_links_edge",
        ),
    )
    op.create_index(
        "ix_workspace_item_conversation_links_conversation",
        "workspace_item_conversation_links",
        ["conversation_id"],
    )
    op.create_table(
        "legacy_note_attachment_references",
        sa.Column("legacy_note_id", sa.String(length=36), nullable=False),
        sa.Column("workspace_id", sa.String(length=36), nullable=False),
        sa.Column("attachment_id", sa.String(length=36), nullable=False),
        sa.Column("attachment_created", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.ForeignKeyConstraint(["workspace_id"], ["workspaces.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["attachment_id"], ["attachments.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("legacy_note_id"),
    )

    legacy_notes = connection.execute(
        sa.text(
            "SELECT id, workspace_id, drive_file_id, created_by_user_id, knowledge_scope, "
            "scope_folder_id, drive_name, drive_mime_type, drive_parent_ids, drive_trashed, "
            "drive_modified_at, drive_revision_id, created_at, deleted_at "
            "FROM notes WHERE is_app_created IS FALSE"
        )
    ).mappings().all()
    legacy_ids: set[str] = set()
    attachment_by_note: dict[str, str] = {}
    for note in legacy_notes:
        note = dict(note)
        if isinstance(note["drive_parent_ids"], str):
            note["drive_parent_ids"] = json.loads(note["drive_parent_ids"])
        legacy_ids.add(note["id"])
        existing_id = connection.execute(
            sa.text(
                "SELECT id FROM attachments WHERE workspace_id = :workspace_id "
                "AND drive_file_id = :drive_file_id"
            ),
            {"workspace_id": note["workspace_id"], "drive_file_id": note["drive_file_id"]},
        ).scalar_one_or_none()
        attachment_id = existing_id or note["id"]
        attachment_by_note[note["id"]] = attachment_id
        if existing_id is None:
            connection.execute(
                sa.text(
                    "INSERT INTO attachments (id, workspace_id, note_id, drive_file_id, "
                    "created_by_user_id, knowledge_scope, scope_folder_id, drive_name, "
                    "drive_mime_type, drive_parent_ids, drive_trashed, drive_modified_at, "
                    "drive_revision_id, created_at, deleted_at) VALUES "
                    "(:id, :workspace_id, NULL, :drive_file_id, :created_by_user_id, "
                    ":knowledge_scope, :scope_folder_id, :drive_name, :drive_mime_type, "
                    ":drive_parent_ids, :drive_trashed, :drive_modified_at, :drive_revision_id, "
                    ":created_at, :deleted_at)"
                ).bindparams(sa.bindparam("drive_parent_ids", type_=sa.JSON())),
                {**dict(note), "id": attachment_id},
            )
        else:
            connection.execute(
                sa.text(
                    "UPDATE attachments SET drive_name = COALESCE(drive_name, :drive_name), "
                    "drive_mime_type = COALESCE(drive_mime_type, :drive_mime_type), "
                    "drive_parent_ids = :drive_parent_ids, drive_trashed = :drive_trashed, "
                    "drive_modified_at = COALESCE(drive_modified_at, :drive_modified_at), "
                    "drive_revision_id = COALESCE(drive_revision_id, :drive_revision_id) "
                    "WHERE id = :attachment_id"
                ).bindparams(sa.bindparam("drive_parent_ids", type_=sa.JSON())),
                {**dict(note), "attachment_id": attachment_id},
            )
        connection.execute(
            sa.text(
                "INSERT INTO legacy_note_attachment_references "
                "(legacy_note_id, workspace_id, attachment_id, attachment_created) "
                "VALUES (:legacy_note_id, :workspace_id, :attachment_id, :attachment_created)"
            ),
            {
                "legacy_note_id": note["id"],
                "workspace_id": note["workspace_id"],
                "attachment_id": attachment_id,
                "attachment_created": existing_id is None,
            },
        )

    for note_id, attachment_id in attachment_by_note.items():
        connection.execute(
            sa.text(
                "UPDATE note_versions SET note_id = NULL, attachment_id = :attachment_id "
                "WHERE note_id = :note_id"
            ),
            {"note_id": note_id, "attachment_id": attachment_id},
        )
        connection.execute(
            sa.text(
                "UPDATE content_extractions SET note_version_id = NULL, attachment_id = :attachment_id "
                "WHERE note_version_id IN (SELECT id FROM note_versions WHERE attachment_id = :attachment_id)"
            ),
            {"attachment_id": attachment_id},
        )
        connection.execute(
            sa.text(
                "UPDATE extraction_jobs SET note_version_id = NULL, attachment_id = :attachment_id "
                "WHERE note_version_id IN (SELECT id FROM note_versions WHERE attachment_id = :attachment_id)"
            ),
            {"attachment_id": attachment_id},
        )

    links = connection.execute(
        sa.text("SELECT * FROM note_links")
    ).mappings().all()
    moved_link_ids: list[str] = []
    for link in links:
        source_is_legacy = link["source_note_id"] in attachment_by_note
        target_is_legacy = link["target_note_id"] in attachment_by_note
        if not (source_is_legacy or target_is_legacy):
            continue
        connection.execute(
            sa.text(
                "INSERT INTO workspace_item_links (id, workspace_id, source_note_id, "
                "source_attachment_id, target_note_id, target_attachment_id, link_type, created_at) "
                "VALUES (:id, :workspace_id, :source_note_id, :source_attachment_id, "
                ":target_note_id, :target_attachment_id, :link_type, :created_at)"
            ),
            {
                "id": link["id"],
                "workspace_id": link["workspace_id"],
                "source_note_id": None if source_is_legacy else link["source_note_id"],
                "source_attachment_id": attachment_by_note.get(link["source_note_id"]),
                "target_note_id": None if target_is_legacy else link["target_note_id"],
                "target_attachment_id": attachment_by_note.get(link["target_note_id"]),
                "link_type": link["link_type"],
                "created_at": link["created_at"],
            },
        )
        moved_link_ids.append(link["id"])
    for link_id in moved_link_ids:
        connection.execute(sa.text("DELETE FROM note_links WHERE id = :id"), {"id": link_id})

    conversation_links = connection.execute(
        sa.text("SELECT * FROM note_conversation_links")
    ).mappings().all()
    moved_conversation_ids: list[str] = []
    for link in conversation_links:
        attachment_id = attachment_by_note.get(link["note_id"])
        if attachment_id is None:
            continue
        connection.execute(
            sa.text(
                "INSERT INTO workspace_item_conversation_links "
                "(id, note_id, attachment_id, conversation_id, created_at) "
                "VALUES (:id, NULL, :attachment_id, :conversation_id, :created_at)"
            ),
            {
                "id": link["id"],
                "attachment_id": attachment_id,
                "conversation_id": link["conversation_id"],
                "created_at": link["created_at"],
            },
        )
        moved_conversation_ids.append(link["id"])
    for link_id in moved_conversation_ids:
        connection.execute(
            sa.text("DELETE FROM note_conversation_links WHERE id = :id"), {"id": link_id}
        )

    # Pending edits against imported documents are no longer valid note writes. Keep
    # their proposal data, but make them terminal and visible as a migration conflict.
    for note_id in legacy_ids:
        connection.execute(
            sa.text(
                "UPDATE approval_requests SET status = 'conflict', "
                "error_code = 'target_migrated_to_attachment', "
                "error_message = 'Target is now a synced attachment; create a new proposal.' "
                "WHERE target_type = 'note' AND target_id = :note_id AND status = 'pending' "
                "AND operation = 'update_note'"
            ),
            {"note_id": note_id},
        )

    if legacy_ids:
        ids = tuple(legacy_ids)
        connection.execute(
            sa.text("DELETE FROM notes WHERE id IN :ids").bindparams(sa.bindparam("ids", expanding=True)),
            {"ids": ids},
        )



def downgrade() -> None:
    # Data moved from notes to attachments cannot be downgraded without restoring
    # user-origin note records, so the migration intentionally has no destructive reverse.
    raise RuntimeError("Revision 20261211_0042 is not reversible after attachment promotion.")
