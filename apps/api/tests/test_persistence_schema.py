from collections.abc import AsyncIterator

import pytest
from sqlalchemy import inspect, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.db.models import (
    Base,
    ContentExtraction,
    KnowledgeScopeFolder,
    Note,
    NoteTag,
    NoteTopic,
    NoteVersion,
    Rule,
    Tag,
    Topic,
    User,
    Workspace,
)


@pytest.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


def test_schema_contains_app_records_without_drive_mirror_tables() -> None:
    table_names = set(Base.metadata.tables)

    assert {
        "notes",
        "note_versions",
        "attachments",
        "content_extractions",
        "knowledge_scope_folders",
        "topics",
        "note_topics",
        "tags",
        "note_tags",
        "note_links",
        "rules",
        "ai_conversations",
        "ai_messages",
        "ai_runs",
        "approval_requests",
    } <= table_names
    assert {"drive_files", "folders", "drive_sync_checkpoints"}.isdisjoint(table_names)
    assert "ai_preferences" in {column.name for column in User.__table__.columns}


def test_knowledge_scope_schema_keeps_only_policy_metadata() -> None:
    assert {column.name for column in KnowledgeScopeFolder.__table__.columns} == {
        "id",
        "workspace_id",
        "scope_key",
        "scope_type",
        "drive_folder_id",
        "owner_user_id",
        "created_at",
    }
    assert {"knowledge_scope", "scope_folder_id"} <= {
        column.name for column in Note.__table__.columns
    }


@pytest.mark.anyio
async def test_note_organization_and_extraction_state_round_trip(
    db_session: AsyncSession,
) -> None:
    user = User(
        google_subject="schema-user",
        email="schema@example.com",
        display_name="Schema User",
    )
    workspace = Workspace(name="Schema User's Notes")
    db_session.add_all([user, workspace])
    await db_session.flush()

    note = Note(
        workspace_id=workspace.id,
        drive_file_id="drive-note-1",
        created_by_user_id=user.id,
    )
    topic = Topic(
        workspace_id=workspace.id,
        name="Research",
        normalized_name="research",
    )
    tag = Tag(workspace_id=workspace.id, name="Important", normalized_name="important")
    db_session.add_all([note, topic, tag])
    await db_session.flush()

    version = NoteVersion(
        note_id=note.id,
        drive_revision_id="revision-1",
        content_checksum="sha256:example",
    )
    db_session.add(version)
    await db_session.flush()

    extraction = ContentExtraction(
        note_version_id=version.id,
        status="complete",
        extracted_text="Derived searchable text",
        section_map=[{"section": "intro", "start": 0, "end": 23}],
    )
    rule = Rule(
        workspace_id=workspace.id,
        scope_type="global",
        scope_id=None,
        operation="summarize",
        effect="instruction",
        instruction="Prefer concise summaries.",
        created_by_user_id=user.id,
    )
    db_session.add_all(
        [
            extraction,
            NoteTopic(note_id=note.id, topic_id=topic.id),
            NoteTag(note_id=note.id, tag_id=tag.id),
            rule,
        ]
    )
    await db_session.commit()

    stored_note = await db_session.scalar(select(Note).where(Note.id == note.id))
    stored_extraction = await db_session.scalar(
        select(ContentExtraction).where(ContentExtraction.note_version_id == version.id)
    )

    assert stored_note is not None
    assert stored_note.drive_file_id == "drive-note-1"
    assert stored_extraction is not None
    assert stored_extraction.section_map == [{"section": "intro", "start": 0, "end": 23}]
    assert rule.enabled is True
    assert rule.version == 1


@pytest.mark.anyio
async def test_created_schema_matches_declared_metadata(db_session: AsyncSession) -> None:
    connection = await db_session.connection()
    database_tables = set(await connection.run_sync(lambda sync: inspect(sync).get_table_names()))

    assert database_tables == set(Base.metadata.tables)
