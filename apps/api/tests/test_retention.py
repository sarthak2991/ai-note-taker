from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.db.models import (
    ApprovalRequest,
    Attachment,
    Base,
    ContentExtraction,
    Note,
    NoteVersion,
    OperationalEvent,
    User,
    Workspace,
)
from ai_notes.retention_worker import RetentionWorker
from ai_notes.services.retention import RetentionService


def test_postgres_retention_locks_only_extractions() -> None:
    statement = RetentionService._locked_candidates(
        cutoff=datetime.now(UTC) - timedelta(hours=24), batch_size=100
    )
    sql = str(statement.compile(dialect=postgresql.dialect()))
    assert "FOR UPDATE OF content_extractions SKIP LOCKED" in sql


@pytest.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session
    await engine.dispose()


async def _indexed_versions(
    session: AsyncSession,
    *,
    now: datetime,
) -> tuple[ContentExtraction, ContentExtraction]:
    user = User(google_subject="retention-user", email="retention@example.com")
    workspace = Workspace(name="Retention")
    session.add_all((user, workspace))
    await session.flush()
    note = Note(
        workspace_id=workspace.id,
        drive_file_id="retention-drive-file",
        created_by_user_id=user.id,
    )
    session.add(note)
    await session.flush()
    old_version = NoteVersion(
        note_id=note.id,
        drive_revision_id="revision-old",
        created_at=now - timedelta(days=3),
    )
    current_version = NoteVersion(
        note_id=note.id,
        drive_revision_id="revision-current",
        created_at=now - timedelta(days=2),
    )
    session.add_all((old_version, current_version))
    await session.flush()
    old_extraction = ContentExtraction(
        note_version_id=old_version.id,
        source_revision_id=old_version.drive_revision_id,
        status="indexed",
        extracted_text="Old derived text",
        completed_at=now - timedelta(days=3),
    )
    current_extraction = ContentExtraction(
        note_version_id=current_version.id,
        source_revision_id=current_version.drive_revision_id,
        status="indexed",
        extracted_text="Current derived text",
        completed_at=now - timedelta(hours=25),
    )
    session.add_all((old_extraction, current_extraction))
    await session.commit()
    return old_extraction, current_extraction


@pytest.mark.anyio
async def test_retention_deletes_old_derived_data_after_grace_period(
    db_session: AsyncSession,
) -> None:
    now = datetime.now(UTC)
    old_extraction, current_extraction = await _indexed_versions(db_session, now=now)

    result = await RetentionService().cleanup(
        db_session, grace_hours=24, batch_size=100, log_days=7, now=now
    )
    await db_session.commit()

    assert result.candidate_count == 1
    assert result.deleted_extraction_count == 1
    assert await db_session.get(ContentExtraction, old_extraction.id) is None
    assert await db_session.get(ContentExtraction, current_extraction.id) is not None


@pytest.mark.anyio
async def test_retention_keeps_old_data_until_newer_index_grace_period_ends(
    db_session: AsyncSession,
) -> None:
    now = datetime.now(UTC)
    old_extraction, current_extraction = await _indexed_versions(db_session, now=now)
    current_extraction.completed_at = now - timedelta(hours=23)
    await db_session.commit()

    result = await RetentionService().cleanup(
        db_session, grace_hours=24, batch_size=100, log_days=7, now=now
    )
    await db_session.commit()

    assert result.deleted_extraction_count == 0
    assert await db_session.get(ContentExtraction, old_extraction.id) is not None


@pytest.mark.anyio
async def test_retention_preserves_revision_referenced_by_pending_approval(
    db_session: AsyncSession,
) -> None:
    now = datetime.now(UTC)
    old_extraction, _ = await _indexed_versions(db_session, now=now)
    old_version = await db_session.get(NoteVersion, old_extraction.note_version_id)
    assert old_version is not None
    workspace_id = await db_session.scalar(
        select(Note.workspace_id).join(NoteVersion).where(NoteVersion.id == old_version.id)
    )
    user_id = await db_session.scalar(
        select(Note.created_by_user_id).where(Note.id == old_version.note_id)
    )
    assert workspace_id is not None and user_id is not None
    db_session.add(
        ApprovalRequest(
            workspace_id=workspace_id,
            requested_by_user_id=user_id,
            operation="update_note",
            target_type="note",
            target_id=old_version.note_id,
            expected_drive_revision_id=old_version.drive_revision_id,
            proposal={},
        )
    )
    await db_session.commit()

    result = await RetentionService().cleanup(
        db_session, grace_hours=24, batch_size=100, log_days=7, now=now
    )
    await db_session.commit()

    assert result.deleted_extraction_count == 0
    assert await db_session.get(ContentExtraction, old_extraction.id) is not None


@pytest.mark.anyio
async def test_retention_deletes_old_attachment_derived_data_after_new_revision_is_healthy(
    db_session: AsyncSession,
) -> None:
    now = datetime.now(UTC)
    user = User(
        google_subject="attachment-retention-user",
        email="attachment-retention@example.com",
    )
    workspace = Workspace(name="Attachment Retention")
    db_session.add_all((user, workspace))
    await db_session.flush()
    attachment = Attachment(
        workspace_id=workspace.id,
        drive_file_id="retention-attachment",
        created_by_user_id=user.id,
    )
    db_session.add(attachment)
    await db_session.flush()
    old_extraction = ContentExtraction(
        attachment_id=attachment.id,
        source_revision_id="attachment-old",
        status="indexed",
        extracted_text="Old attachment text",
        completed_at=now - timedelta(days=3),
    )
    current_extraction = ContentExtraction(
        attachment_id=attachment.id,
        source_revision_id="attachment-current",
        status="indexed",
        extracted_text="Current attachment text",
        completed_at=now - timedelta(hours=25),
    )
    db_session.add_all((old_extraction, current_extraction))
    await db_session.commit()

    result = await RetentionService().cleanup(
        db_session, grace_hours=24, batch_size=100, log_days=7, now=now
    )
    await db_session.commit()

    assert result.deleted_extraction_count == 1
    assert await db_session.get(ContentExtraction, old_extraction.id) is None
    assert await db_session.get(ContentExtraction, current_extraction.id) is not None


@pytest.mark.anyio
async def test_retention_prunes_only_its_expired_activity_events(db_session: AsyncSession) -> None:
    now = datetime.now(UTC)
    db_session.add_all(
        (
            OperationalEvent(
                service="retention",
                level="INFO",
                message="Expired retention activity",
                api_path="/internal/retention",
                method="SYSTEM",
                status_code=200,
                duration_ms=1,
                request_id="expired-retention",
                created_at=now - timedelta(days=8),
            ),
            OperationalEvent(
                service="api",
                level="INFO",
                message="Expired API activity",
                api_path="/api/v1/health",
                method="GET",
                status_code=200,
                duration_ms=1,
                request_id="expired-api",
                created_at=now - timedelta(days=8),
            ),
        )
    )
    await db_session.commit()

    result = await RetentionService().cleanup(
        db_session, grace_hours=24, batch_size=100, log_days=7, now=now
    )
    await db_session.commit()

    assert result.pruned_event_count == 1
    assert (
        await db_session.scalar(
            select(OperationalEvent).where(OperationalEvent.request_id == "expired-retention")
        )
        is None
    )
    assert (
        await db_session.scalar(
            select(OperationalEvent).where(OperationalEvent.request_id == "expired-api")
        )
        is not None
    )


@pytest.mark.anyio
async def test_retention_worker_records_privacy_safe_activity(db_session: AsyncSession) -> None:
    worker = RetentionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        retention=RetentionService(),
        interval_seconds=21_600,
        grace_hours=24,
        batch_size=100,
        log_days=7,
    )

    result = await worker.run_once()

    assert result is not None
    event = await db_session.scalar(
        select(OperationalEvent).where(OperationalEvent.service == "retention")
    )
    assert event is not None
    assert event.actor_email is None
    assert event.message.startswith("Retention cleanup completed")
