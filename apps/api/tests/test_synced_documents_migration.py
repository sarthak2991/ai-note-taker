import logging
import json
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from ai_notes.core.config import get_settings
from ai_notes.db.models import (
    Base,
    WorkspaceItemConversationLink,
    WorkspaceItemLink,
)


def _alembic_config() -> Config:
    return Config(str(Path(__file__).parents[1] / "alembic.ini"))


def test_imported_note_migration_preserves_index_and_moves_links(tmp_path, monkeypatch) -> None:
    database_path = tmp_path / "synced-documents.sqlite"
    sync_url = f"sqlite:///{database_path}"
    async_url = f"sqlite+aiosqlite:///{database_path}"
    engine = create_engine(sync_url)
    removed_tables = {
        "note_versions",
        "legacy_note_attachment_references",
        WorkspaceItemLink.__tablename__,
        WorkspaceItemConversationLink.__tablename__,
    }
    previous_tables = [table for table in Base.metadata.sorted_tables if table.name not in removed_tables]
    Base.metadata.create_all(engine, tables=previous_tables)
    with engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE note_versions ("
                "id VARCHAR(36) PRIMARY KEY NOT NULL, "
                "note_id VARCHAR(36) NOT NULL REFERENCES notes(id) ON DELETE CASCADE, "
                "drive_revision_id VARCHAR(255) NOT NULL, "
                "content_checksum VARCHAR(128), section_sources JSON, "
                "extraction_status VARCHAR(30) NOT NULL, "
                "created_at DATETIME NOT NULL, "
                "CONSTRAINT uq_note_versions_revision UNIQUE (note_id, drive_revision_id))"
            )
        )
        connection.execute(text("CREATE INDEX ix_note_versions_note_id ON note_versions (note_id)"))
        connection.execute(
            text("CREATE INDEX ix_note_versions_note_created ON note_versions (note_id, created_at)")
        )
        connection.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
        connection.execute(
            text("INSERT INTO alembic_version (version_num) VALUES ('20261210_0041')")
        )

        connection.execute(
            text(
                "INSERT INTO users (id, google_subject, email, ai_preferences, session_version, "
                "created_at, updated_at) VALUES ('user-1', 'subject-1', 'user@example.com', '{}', 1, "
                "CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )
        )
        connection.execute(
            text("INSERT INTO workspaces (id, name, created_at) VALUES ('workspace-1', 'Notes', CURRENT_TIMESTAMP)")
        )
        connection.execute(
            text(
                "INSERT INTO notes (id, workspace_id, drive_file_id, created_by_user_id, "
                "is_app_created, knowledge_scope, drive_name, drive_mime_type, drive_parent_ids, "
                "drive_trashed, created_at, updated_at) VALUES "
                "('imported-note', 'workspace-1', 'drive-imported', 'user-1', 0, 'global', "
                "'Imported.md', 'text/markdown', '[]', 0, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP), "
                "('app-note', 'workspace-1', 'drive-app-note', 'user-1', 1, 'personal', "
                "'App.md', 'application/vnd.google-apps.document', '[]', 0, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO note_versions (id, note_id, drive_revision_id, content_checksum, "
                "section_sources, extraction_status, created_at) VALUES "
                "('version-1', 'imported-note', 'revision-1', 'source-checksum', '{\"intro\":[\"chunk-1\"]}', "
                "'complete', CURRENT_TIMESTAMP)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO ai_conversations (id, workspace_id, created_by_user_id, created_at, updated_at) "
                "VALUES ('conversation-1', 'workspace-1', 'user-1', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO note_links (id, workspace_id, source_note_id, target_note_id, link_type, created_at) "
                "VALUES ('link-1', 'workspace-1', 'imported-note', 'app-note', 'related', CURRENT_TIMESTAMP)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO note_conversation_links (id, note_id, conversation_id, created_at) "
                "VALUES ('conversation-link-1', 'imported-note', 'conversation-1', CURRENT_TIMESTAMP)"
            )
        )
    engine.dispose()

    engine = create_engine(sync_url)
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO content_extractions (id, note_version_id, source_revision_id, "
                    "status, extracted_text, content_checksum, extractor_version, created_at, updated_at) "
                    "VALUES ('extraction-1', 'version-1', 'revision-1', 'complete', 'Imported text', "
                    "'source-checksum', 'native-v1', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
                )
            )
            connection.execute(
                text(
                    "INSERT INTO extraction_jobs (id, workspace_id, note_version_id, source_key, "
                    "source_revision_id, mime_type, extractor_version, status, attempt_count, "
                    "available_at, created_at, updated_at) VALUES ('job-1', 'workspace-1', 'version-1', "
                    "'note:imported-note', 'revision-1', 'text/markdown', 'native-v1', 'complete', 1, "
                    "CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
                )
            )
            connection.execute(
                text(
                    "INSERT INTO content_chunks (id, workspace_id, content_extraction_id, ordinal, text, "
                    "section_path, character_start, character_end, content_checksum, search_text, created_at, updated_at) "
                    "VALUES ('chunk-1', 'workspace-1', 'extraction-1', 0, 'Imported text', '[\"Intro\"]', "
                    "0, 13, 'chunk-checksum', 'Imported text', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
                )
            )
            connection.execute(
                text(
                    "INSERT INTO content_embeddings (id, workspace_id, content_chunk_id, model_name, "
                    "model_revision, input_checksum, vector_data, status, created_at, updated_at) "
                    "VALUES ('embedding-1', 'workspace-1', 'chunk-1', 'test-model', 'test-v1', "
                    "'chunk-checksum', '[0.1,0.2]', 'complete', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"
                )
            )
    finally:
        engine.dispose()

    monkeypatch.setenv("AI_NOTES_DATABASE_URL", async_url)
    get_settings.cache_clear()
    logger_states = {
        name: value.disabled
        for name, value in logging.Logger.manager.loggerDict.items()
        if isinstance(value, logging.Logger)
    }
    try:
        command.upgrade(_alembic_config(), "20261211_0042")

        upgraded = create_engine(sync_url)
        try:
            with upgraded.connect() as connection:
                tables = set(inspect(connection).get_table_names())
                item_link_foreign_keys = {
                    foreign_key["constrained_columns"][0]: foreign_key["referred_table"]
                    for foreign_key in inspect(connection).get_foreign_keys("workspace_item_links")
                }
                assert item_link_foreign_keys == {
                    "workspace_id": "workspaces",
                    "source_note_id": "notes",
                    "source_attachment_id": "attachments",
                    "target_note_id": "notes",
                    "target_attachment_id": "attachments",
                }
                conversation_link_foreign_keys = {
                    foreign_key["constrained_columns"][0]: foreign_key["referred_table"]
                    for foreign_key in inspect(connection).get_foreign_keys(
                        "workspace_item_conversation_links"
                    )
                }
                assert conversation_link_foreign_keys == {
                    "note_id": "notes",
                    "attachment_id": "attachments",
                    "conversation_id": "ai_conversations",
                }
                note_version_foreign_keys = {
                    foreign_key["constrained_columns"][0]: foreign_key["referred_table"]
                    for foreign_key in inspect(connection).get_foreign_keys("note_versions")
                }
                assert note_version_foreign_keys["attachment_id"] == "attachments"
                assert connection.execute(
                    text(
                        "SELECT legacy_note_id, workspace_id, attachment_id, attachment_created "
                        "FROM legacy_note_attachment_references"
                    )
                ).one() == ("imported-note", "workspace-1", "imported-note", True)
                assert "imported-note" not in {
                    row[0] for row in connection.execute(text("SELECT id FROM notes"))
                }
                assert {"app-note"} == {
                    row[0] for row in connection.execute(text("SELECT id FROM notes"))
                }
                attachment = connection.execute(
                    text("SELECT id, drive_file_id, drive_parent_ids FROM attachments WHERE id = 'imported-note'")
                ).one()
                assert attachment[:2] == ("imported-note", "drive-imported")
                assert json.loads(attachment[2]) == []
                assert connection.execute(
                    text("SELECT note_id, attachment_id FROM note_versions WHERE id = 'version-1'")
                ).one() == (None, "imported-note")
                assert connection.execute(
                    text("SELECT note_version_id, attachment_id FROM content_extractions WHERE id = 'extraction-1'")
                ).one() == (None, "imported-note")
                assert connection.execute(
                    text("SELECT note_version_id, attachment_id FROM extraction_jobs WHERE id = 'job-1'")
                ).one() == (None, "imported-note")
                assert connection.execute(
                    text("SELECT id, content_extraction_id, text FROM content_chunks WHERE id = 'chunk-1'")
                ).one() == ("chunk-1", "extraction-1", "Imported text")
                assert connection.execute(
                    text("SELECT id, content_chunk_id FROM content_embeddings WHERE id = 'embedding-1'")
                ).one() == ("embedding-1", "chunk-1")
                assert connection.execute(
                    text("SELECT id, source_attachment_id, target_note_id FROM workspace_item_links")
                ).one() == ("link-1", "imported-note", "app-note")
                assert connection.execute(
                    text("SELECT id, note_id, attachment_id FROM workspace_item_conversation_links")
                ).one() == ("conversation-link-1", None, "imported-note")
                assert "note_links" in tables
                assert connection.execute(text("SELECT COUNT(*) FROM note_links")).scalar_one() == 0
                assert connection.execute(
                    text("SELECT COUNT(*) FROM note_conversation_links")
                ).scalar_one() == 0
        finally:
            upgraded.dispose()
    finally:
        for name, disabled in logger_states.items():
            logging.getLogger(name).disabled = disabled
        get_settings.cache_clear()
