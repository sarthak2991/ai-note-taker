from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from ai_kit.documents import checksum
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.api.dependencies import AuthContext, get_auth_context, get_workspace_service
from ai_notes.db.models import (
    AiConversation,
    AiRun,
    ApprovalRequest,
    Attachment,
    Base,
    ContentChunk,
    ContentExtraction,
    DriveChangeSubscription,
    DriveRoot,
    ExtractionJob,
    KnowledgeScopeFolder,
    Note,
    NoteConversationLink,
    NoteVersion,
    User,
    Workspace,
    WorkspaceMember,
)
from ai_notes.db.session import get_session
from ai_notes.drive_sync_scheduler import DriveSyncScheduler
from ai_notes.integrations.google_drive import (
    FOLDER_MIME_TYPE,
    GOOGLE_DOCUMENT_MIME_TYPE,
    DriveItem,
    GoogleDriveError,
)
from ai_notes.main import create_app
from ai_notes.services.conversation_store import (
    CONVERSATION_FILE_MARKER,
    decode_conversations,
)
from ai_notes.services.ingestion import IngestionService
from ai_notes.services.retrieval import RetrievalService
from ai_notes.services.workspace import (
    WorkspaceConflictError,
    WorkspaceContentError,
    WorkspaceItemNotFoundError,
    WorkspaceService,
)


class FakeOnboarding:
    def __init__(self, drive: "FakeDrive") -> None:
        self.drive_gateway = drive
        self.settings = SimpleNamespace(drive_notification_callback_url=None)
        self.provision_calls = 0

    async def get_drive_access_token(self, *_: object, **__: object) -> str:
        return "drive-token"

    async def provision_drive_root(
        self, session: AsyncSession, *, user: User, workspace: Workspace
    ) -> SimpleNamespace:
        self.provision_calls += 1
        root_id = "root"
        if self.drive_gateway.items.get(root_id) and self.drive_gateway.items[root_id].trashed:
            root_id = "provisioned-root"
            self.drive_gateway.items[root_id] = self.drive_gateway._item(
                root_id, "AI Notes", FOLDER_MIME_TYPE, ()
            )
        session.add(DriveRoot(workspace_id=workspace.id, drive_file_id=root_id, name="AI Notes"))
        await session.commit()
        return SimpleNamespace(drive_file_id=root_id, name="AI Notes", status="created")


class FakeDrive:
    def __init__(self) -> None:
        self.counter = 0
        self.get_item_calls = 0
        self.list_children_calls = 0
        self.denied_file_ids: set[str] = set()
        self.items: dict[str, DriveItem] = {
            "root": self._item("root", "AI Notes", FOLDER_MIME_TYPE, ()),
        }
        self.content: dict[str, bytes] = {}
        self.revisions: dict[str, list[tuple[str, bytes, datetime]]] = {}

    def _record_content_revision(self, item: DriveItem, content: bytes) -> None:
        revision = (item.revision_id or "unknown", content, item.modified_at or datetime.now(UTC))
        self.revisions.setdefault(item.id, []).insert(0, revision)

    def _item(
        self,
        item_id: str,
        name: str,
        mime_type: str,
        parents: tuple[str, ...],
        *,
        trashed: bool = False,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem:
        return DriveItem(
            id=item_id,
            name=name,
            mime_type=mime_type,
            parent_ids=parents,
            trashed=trashed,
            modified_at=datetime.now(UTC),
            revision_id=f"revision-{self.counter}",
            app_properties=app_properties or {},
        )

    async def create_file(
        self,
        _: str,
        *,
        parent_id: str,
        name: str,
        mime_type: str,
        content: bytes,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem:
        self.counter += 1
        item = self._item(
            f"file-{self.counter}", name, mime_type, (parent_id,), app_properties=app_properties
        )
        self.items[item.id] = item
        self.content[item.id] = content
        self._record_content_revision(item, content)
        return item

    async def create_folder(self, _: str, *, parent_id: str, name: str) -> DriveItem:
        self.counter += 1
        item = self._item(f"folder-{self.counter}", name, FOLDER_MIME_TYPE, (parent_id,))
        self.items[item.id] = item
        return item

    async def create_google_document(
        self, _: str, *, parent_id: str, name: str, content: str, operation_id: str | None = None
    ) -> DriveItem:
        self.counter += 1
        item = self._item(
            f"file-{self.counter}", name, GOOGLE_DOCUMENT_MIME_TYPE, (parent_id,),
            app_properties={"ai_notes_operation_id": operation_id} if operation_id else None,
        )
        self.items[item.id] = item
        self.content[item.id] = content.encode("utf-8")
        self._record_content_revision(item, self.content[item.id])
        return item

    async def get_google_document_markdown(self, _: str, file_id: str) -> str:
        return self.content[file_id].decode("utf-8")

    async def update_google_document(
        self, _: str, file_id: str, *, content: str, operation_id: str | None = None
    ) -> DriveItem:
        self.counter += 1
        current = self.items[file_id]
        item = self._item(
            file_id,
            current.name,
            GOOGLE_DOCUMENT_MIME_TYPE,
            current.parent_ids,
            app_properties={
                **(current.app_properties or {}),
                **({"ai_notes_operation_id": operation_id} if operation_id else {}),
            },
        )
        self.items[file_id] = item
        self.content[file_id] = content.encode("utf-8")
        self._record_content_revision(item, self.content[file_id])
        return item

    async def get_item(self, _: str, file_id: str) -> DriveItem:
        self.get_item_calls += 1
        if file_id in self.denied_file_ids:
            raise GoogleDriveError("not shared")
        try:
            return self.items[file_id]
        except KeyError as error:
            raise GoogleDriveError("Google Drive operation failed (404).") from error

    async def find_operation_item(self, _: str, operation_id: str) -> DriveItem | None:
        return next(
            (
                item
                for item in self.items.values()
                if (item.app_properties or {}).get("ai_notes_operation_id") == operation_id
            ),
            None,
        )

    async def download(self, _: str, file_id: str) -> bytes:
        return self.content[file_id]

    async def list_children(
        self, _: str, parent_id: str, *, include_trashed: bool = False
    ) -> list[DriveItem]:
        self.list_children_calls += 1
        return [
            item
            for item in self.items.values()
            if parent_id in item.parent_ids and (include_trashed or not item.trashed)
        ]

    async def update_content(
        self, _: str, file_id: str, *, content: bytes, mime_type: str
    ) -> DriveItem:
        self.counter += 1
        current = self.items[file_id]
        item = self._item(
            file_id,
            current.name,
            mime_type,
            current.parent_ids,
            app_properties=current.app_properties,
        )
        self.items[file_id] = item
        self.content[file_id] = content
        self._record_content_revision(item, content)
        return item

    async def update_metadata(
        self,
        _: str,
        file_id: str,
        *,
        name: str | None = None,
        parent_id: str | None = None,
        previous_parent_ids: tuple[str, ...] = (),
        trashed: bool | None = None,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem:
        self.counter += 1
        current = self.items[file_id]
        item = self._item(
            file_id,
            name or current.name,
            current.mime_type,
            (parent_id,) if parent_id else current.parent_ids,
            trashed=current.trashed if trashed is None else trashed,
            app_properties=current.app_properties if app_properties is None else app_properties,
        )
        self.items[file_id] = item
        return item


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


async def workspace_context(session: AsyncSession) -> tuple[User, Workspace]:
    user = User(
        google_subject="workspace-user",
        email="Person@Example.com",
        display_name="Example Person",
    )
    workspace = Workspace(name="Example Notes")
    session.add_all([user, workspace])
    await session.flush()
    session.add(DriveRoot(workspace_id=workspace.id, drive_file_id="root", name="AI Notes"))
    await session.commit()
    return user, workspace


@pytest.mark.anyio
async def test_note_lifecycle_uses_drive_and_records_versions(db_session: AsyncSession) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    created = await service.create_note(
        db_session,
        user=user,
        workspace=workspace,
        name="Plan.md",
        content="# First",
    )
    created_record = await db_session.get(Note, created.id)
    assert created_record is not None
    assert created_record.is_app_created is True
    loaded = await service.get_note(
        db_session, user=user, workspace=workspace, note_id=created.id
    )
    updated = await service.update_note(
        db_session,
        user=user,
        workspace=workspace,
        note_id=created.id,
        name="Roadmap.md",
        content="# Updated",
    )
    trashed = await service.set_note_trashed(
        db_session,
        user=user,
        workspace=workspace,
        note_id=created.id,
    )
    uploaded = await service.upload_file(
        db_session,
        user=user,
        workspace=workspace,
        name="Source.pdf",
        mime_type="application/pdf",
        content=b"PDF",
    )

    versions = list(
        await db_session.scalars(select(NoteVersion).where(NoteVersion.note_id == created.id))
    )
    assert loaded.content == "# First"
    assert created.mime_type == GOOGLE_DOCUMENT_MIME_TYPE
    assert created.name == "Plan"
    assert updated.name == "Roadmap.md"
    assert trashed.trashed is True
    assert len(versions) == 2
    note_jobs = list(
        await db_session.scalars(
            select(ExtractionJob).where(ExtractionJob.note_version_id.is_not(None))
        )
    )
    assert len(note_jobs) == 2
    assert {job.status for job in note_jobs} == {"pending"}
    assert await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == uploaded.id)
    )


@pytest.mark.anyio
async def test_note_read_requeues_current_revision_when_index_is_stale_idempotently(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Reindex.md", content="# Current"
    )
    version = await db_session.scalar(
        select(NoteVersion).where(NoteVersion.note_id == note.id)
    )
    assert version is not None
    await db_session.execute(
        ExtractionJob.__table__.delete().where(ExtractionJob.note_version_id == version.id)
    )
    db_session.add(
        ContentExtraction(
            note_version_id=version.id,
            source_revision_id="older-revision",
            status="indexed",
            extracted_text="# Older",
        )
    )
    await db_session.commit()

    await service.get_note(db_session, user=user, workspace=workspace, note_id=note.id)
    await service.get_note(db_session, user=user, workspace=workspace, note_id=note.id)

    jobs = list(
        await db_session.scalars(
            select(ExtractionJob).where(ExtractionJob.note_version_id == version.id)
        )
    )
    assert len(jobs) == 1
    assert jobs[0].source_revision_id == version.drive_revision_id
    assert jobs[0].status == "pending"


@pytest.mark.anyio
async def test_update_preflight_does_not_requeue_current_indexed_revision(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Indexed.md", content="# Current"
    )
    version = await db_session.scalar(
        select(NoteVersion).where(NoteVersion.note_id == note.id)
    )
    assert version is not None
    await db_session.execute(
        ExtractionJob.__table__.delete().where(ExtractionJob.note_version_id == version.id)
    )
    extraction = ContentExtraction(
        note_version_id=version.id,
        source_revision_id=version.drive_revision_id,
        source_checksum=checksum(b"# Current"),
        source_mime_type=GOOGLE_DOCUMENT_MIME_TYPE,
        extractor_version=IngestionService.extractor_version_for(GOOGLE_DOCUMENT_MIME_TYPE),
        status="indexed",
        extracted_text="# Current",
    )
    db_session.add(extraction)
    await db_session.flush()
    db_session.add(ContentChunk(
        workspace_id=workspace.id, content_extraction_id=extraction.id, ordinal=0,
        text="# Current", section_path=[], character_start=0, character_end=9,
        content_checksum=checksum("# Current"), search_text="# Current",
    ))
    await db_session.commit()

    ensured = await service.ensure_note_ingestion(
        db_session, user=user, workspace=workspace, note_id=note.id
    )

    assert ensured.extraction_status == "indexed"
    assert await db_session.scalar(
        select(ExtractionJob).where(ExtractionJob.note_version_id == version.id)
    ) is None


@pytest.mark.anyio
async def test_update_grounding_uses_live_raw_markdown_instead_of_collapsed_extraction(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    raw_markdown = "# Plan\n\n## Status\nOwner: Dev\nStatus: Pending\n"
    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Plan.md", content=raw_markdown
    )
    version = await db_session.scalar(
        select(NoteVersion).where(NoteVersion.note_id == note.id)
    )
    assert version is not None
    extraction = ContentExtraction(
        note_version_id=version.id,
        source_revision_id=version.drive_revision_id,
        source_checksum=checksum(raw_markdown.encode("utf-8")),
        source_mime_type="text/markdown",
        extractor_version="test",
        status="indexed",
        extracted_text="# Plan ## Status Owner: Dev Status: Pending",
    )
    db_session.add(extraction)
    await db_session.flush()
    version.content_extraction_id = extraction.id
    await db_session.commit()

    grounded = await service.get_note_update_grounding(
        db_session, user=user, workspace=workspace, note_id=note.id
    )

    assert grounded.revision_id == version.drive_revision_id
    assert grounded.content == raw_markdown
    assert "## Status\nOwner: Dev\nStatus: Pending" in (grounded.content or "")


@pytest.mark.anyio
async def test_update_grounding_rejects_live_revision_newer_than_indexed_revision(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session,
        user=user,
        workspace=workspace,
        name="Stale.md",
        content="# Indexed revision\n",
    )
    version = await db_session.scalar(
        select(NoteVersion).where(NoteVersion.note_id == note.id)
    )
    assert version is not None
    extraction = ContentExtraction(
        note_version_id=version.id,
        source_revision_id=version.drive_revision_id,
        source_checksum=checksum(b"# Indexed revision\n"),
        source_mime_type="text/markdown",
        extractor_version="test",
        status="indexed",
        extracted_text="# Indexed revision",
    )
    db_session.add(extraction)
    await db_session.flush()
    version.content_extraction_id = extraction.id
    await db_session.commit()
    live = await drive.update_content(
        "drive-token",
        note.drive_file_id,
        content=b"# New live revision\n",
        mime_type="text/markdown",
    )
    assert live.revision_id != version.drive_revision_id

    with pytest.raises(WorkspaceConflictError):
        await service.get_note_update_grounding(
            db_session, user=user, workspace=workspace, note_id=note.id
        )


@pytest.mark.anyio
async def test_note_read_reactivates_failed_current_revision_job_without_duplicate(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Retry.md", content="# Current"
    )
    job = await db_session.scalar(
        select(ExtractionJob).where(ExtractionJob.note_version_id.is_not(None))
    )
    assert job is not None
    job.status = "failed_retryable"
    job.error_code = "temporary_failure"
    await db_session.commit()

    await service.get_note(db_session, user=user, workspace=workspace, note_id=note.id)
    await service.get_note(db_session, user=user, workspace=workspace, note_id=note.id)

    jobs = list(
        await db_session.scalars(
            select(ExtractionJob).where(ExtractionJob.note_version_id == job.note_version_id)
        )
    )
    assert len(jobs) == 1
    assert jobs[0].id == job.id
    assert jobs[0].status == "pending"


@pytest.mark.anyio
async def test_update_note_rejects_freshly_trashed_drive_item_without_writes(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    created = await service.create_note(
        db_session,
        user=user,
        workspace=workspace,
        name="Plan.md",
        content="# Original",
    )
    original_item = drive.items[created.drive_file_id]
    drive.items[created.drive_file_id] = drive._item(
        original_item.id,
        original_item.name,
        original_item.mime_type,
        original_item.parent_ids,
        trashed=True,
        app_properties=original_item.app_properties,
    )
    write_count = drive.counter
    original_content = drive.content[created.drive_file_id]
    version_count = len(
        list(
            await db_session.scalars(
                select(NoteVersion.id).where(NoteVersion.note_id == created.id)
            )
        )
    )

    with pytest.raises(WorkspaceItemNotFoundError, match="Note not found"):
        await service.update_note(
            db_session,
            user=user,
            workspace=workspace,
            note_id=created.id,
            name="Renamed.md",
            content="# Changed",
        )

    assert drive.counter == write_count
    assert drive.items[created.drive_file_id].name == "Plan"
    assert drive.content[created.drive_file_id] == original_content
    assert len(drive.revisions[created.drive_file_id]) == 1
    assert len(
        list(
            await db_session.scalars(
                select(NoteVersion.id).where(NoteVersion.note_id == created.id)
            )
        )
    ) == version_count


@pytest.mark.anyio
async def test_update_note_rejects_stale_drive_revision_before_write(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    created = await service.create_note(
        db_session,
        user=user,
        workspace=workspace,
        name="Plan.md",
        content="# Original",
    )
    expected_revision = created.revision_id
    await drive.update_google_document(
        "drive-token", created.drive_file_id, content="# External edit"
    )
    current_content = drive.content[created.drive_file_id]
    write_count = drive.counter

    with pytest.raises(WorkspaceConflictError, match="note changed"):
        await service.update_note(
            db_session,
            user=user,
            workspace=workspace,
            note_id=created.id,
            content="# Stale overwrite",
            expected_revision_id=expected_revision,
        )

    assert drive.counter == write_count
    assert drive.content[created.drive_file_id] == current_content
    assert len(
        list(
            await db_session.scalars(
                select(NoteVersion.id).where(NoteVersion.note_id == created.id)
            )
        )
    ) == 1
    assert len(
        list(
            await db_session.scalars(
                select(ExtractionJob).where(ExtractionJob.note_version_id.is_not(None))
            )
        )
    ) == 1


@pytest.mark.anyio
async def test_app_created_google_notes_strip_source_ids_but_keep_provenance(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    created = await service.create_note(
        db_session,
        user=user,
        workspace=workspace,
        name="ResNet.md",
        content=(
            "# Summary\n"
            "Residual learning improves optimization. Sources: "
            "chunk-source-1, chunk-source-2\n"
        ),
        section_sources={"__all__": ["chunk-source-1", "chunk-source-2"]},
    )

    assert created.content == "# Summary\nResidual learning improves optimization.\n"
    assert drive.content[created.drive_file_id].decode("utf-8") == created.content
    version = await db_session.scalar(
        select(NoteVersion).where(NoteVersion.note_id == created.id)
    )
    assert version is not None
    assert version.section_sources == {"__all__": ["chunk-source-1", "chunk-source-2"]}

    updated = await service.update_note(
        db_session,
        user=user,
        workspace=workspace,
        note_id=created.id,
        content="# Summary\nUpdated evidence. Sources: chunk-source-3\n",
        section_sources={"__all__": ["chunk-source-3"]},
    )

    assert updated.content == "# Summary\nUpdated evidence.\n"
    assert drive.content[created.drive_file_id].decode("utf-8") == updated.content


@pytest.mark.anyio
async def test_selected_drive_file_is_registered_and_queued_for_ingestion(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    drive.items['picked-pdf'] = drive._item(
        'picked-pdf', 'Shared brief.pdf', 'application/pdf', ('outside-folder',)
    )
    drive.content['picked-pdf'] = b'PDF'
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    imported = await service.import_drive_file(
        db_session,
        user=user,
        workspace=workspace,
        drive_file_id='picked-pdf',
        knowledge_scope='personal',
    )

    assert imported.drive_file_id == 'picked-pdf'
    assert imported.extraction_status == 'pending'
    job = await db_session.scalar(
        select(ExtractionJob).where(ExtractionJob.attachment_id == imported.id)
    )
    assert job is not None
    assert job.mime_type == 'application/pdf'
    assert job.source_checksum == checksum(b'PDF')


@pytest.mark.anyio
async def test_direct_import_reuses_content_after_metadata_revision(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    item = await drive.create_file(
        "token", parent_id="root", name="Stable.md", mime_type="text/markdown",
        content=b"# Stable\n\nThe evidence remains available.",
    )
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    first = await service.import_drive_file(
        db_session, user=user, workspace=workspace, drive_file_id=item.id,
    )
    job = await db_session.scalar(
        select(ExtractionJob).where(ExtractionJob.attachment_id == first.id)
    )
    assert job is not None
    extraction = await IngestionService().index_native_job(
        db_session, job=job, raw=drive.content[item.id]
    )
    await db_session.commit()
    await drive.update_metadata("token", item.id, name="Renamed.md")

    second = await service.import_drive_file(
        db_session, user=user, workspace=workspace, drive_file_id=item.id,
    )
    jobs = list(await db_session.scalars(
        select(ExtractionJob).where(ExtractionJob.attachment_id == first.id)
    ))
    attachment = await db_session.get(Attachment, first.id)

    assert second.extraction_status == "indexed"
    assert len(jobs) == 1
    assert attachment is not None and attachment.content_extraction_id == extraction.id


@pytest.mark.anyio
async def test_rules_file_uses_direct_folder_or_workspace_root_without_inheritance(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    folder_a = await drive.create_folder("token", parent_id="root", name="Folder A")
    folder_b = await drive.create_folder("token", parent_id="root", name="Folder B")
    await drive.create_file(
        "token",
        parent_id="root",
        name="RULES.md",
        mime_type="text/markdown",
        content=b"Workspace rules",
    )
    await drive.create_file(
        "token",
        parent_id=folder_a.id,
        name="RULES.md",
        mime_type="text/markdown",
        content=b"Folder A rules",
    )
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    assert await service.get_rules_file(
        db_session,
        user=user,
        workspace=workspace,
        source_parent_ids=[(folder_a.id,)],
    ) == "Folder A rules"
    assert await service.get_rules_file(
        db_session,
        user=user,
        workspace=workspace,
        source_parent_ids=[(folder_a.id,), (folder_b.id,)],
    ) == "Workspace rules"


@pytest.mark.anyio
async def test_image_upload_is_rejected_before_creating_a_drive_file(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    with pytest.raises(WorkspaceContentError, match="does not support extraction"):
        await service.upload_file(
            db_session,
            user=user,
            workspace=workspace,
            name="scan.png",
            mime_type="image/png",
            content=b"image",
        )

    assert set(drive.items) == {"root"}


@pytest.mark.anyio
async def test_default_content_is_personal_and_hidden_from_other_members(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    other = User(google_subject="other-user", email="other@example.com")
    db_session.add(other)
    await db_session.flush()
    db_session.add(
        WorkspaceMember(workspace_id=workspace.id, user_id=other.id, role="editor")
    )
    await db_session.commit()
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Private.md", content="Private"
    )
    await service.upload_file(
        db_session,
        user=user,
        workspace=workspace,
        name="Private.txt",
        mime_type="text/plain",
        content=b"Private",
    )

    stored_note = await db_session.get(Note, note.id)
    scope_folder = await db_session.scalar(
        select(KnowledgeScopeFolder).where(
            KnowledgeScopeFolder.workspace_id == workspace.id,
            KnowledgeScopeFolder.scope_key == f"personal:{user.id}",
        )
    )

    assert stored_note is not None and stored_note.knowledge_scope == "personal"
    assert scope_folder is not None
    assert note.parent_ids == (scope_folder.drive_folder_id,)
    assert await service.list_notes(db_session, user=other, workspace=workspace) == []
    assert await service.list_attachments(db_session, user=other, workspace=workspace) == []
    with pytest.raises(WorkspaceItemNotFoundError):
        await service.get_note(
            db_session, user=other, workspace=workspace, note_id=note.id
        )


@pytest.mark.anyio
async def test_note_creation_uses_drive_root_when_cached_scope_folder_is_trashed(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    drive.items["old-scope-folder"] = drive._item(
        "old-scope-folder", "My Notes", FOLDER_MIME_TYPE, ("root",), trashed=True
    )
    cached_scope = KnowledgeScopeFolder(
        workspace_id=workspace.id,
        scope_key=f"personal:{user.id}",
        scope_type="personal",
        drive_folder_id="old-scope-folder",
        owner_user_id=user.id,
    )
    db_session.add(cached_scope)
    await db_session.commit()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Root fallback.md", content="Body"
    )

    stored_note = await db_session.get(Note, note.id)
    assert stored_note is not None
    assert note.parent_ids == ("root",)
    assert stored_note.scope_folder_id == "root"
    assert stored_note.knowledge_scope == "personal"
    assert cached_scope.drive_folder_id == "old-scope-folder"
    assert await db_session.get(KnowledgeScopeFolder, cached_scope.id) is not None


@pytest.mark.anyio
async def test_note_creation_provisions_missing_drive_root(db_session: AsyncSession) -> None:
    user, workspace = await workspace_context(db_session)
    root = await db_session.scalar(select(DriveRoot).where(DriveRoot.workspace_id == workspace.id))
    assert root is not None
    await db_session.delete(root)
    await db_session.commit()
    drive = FakeDrive()
    onboarding = FakeOnboarding(drive)
    service = WorkspaceService(
        onboarding=onboarding,  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Provisioned.md", content="Body"
    )

    root = await db_session.scalar(select(DriveRoot).where(DriveRoot.workspace_id == workspace.id))
    assert onboarding.provision_calls == 1
    assert root is not None and root.drive_file_id == "root"
    assert note.parent_ids


@pytest.mark.anyio
async def test_note_creation_replaces_drive_root_row_for_deleted_drive_folder(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    root = await db_session.scalar(select(DriveRoot).where(DriveRoot.workspace_id == workspace.id))
    assert root is not None
    root.drive_file_id = "deleted-root"
    await db_session.commit()
    drive = FakeDrive()
    onboarding = FakeOnboarding(drive)
    service = WorkspaceService(
        onboarding=onboarding,  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Recovered root.md", content="Body"
    )

    root = await db_session.scalar(select(DriveRoot).where(DriveRoot.workspace_id == workspace.id))
    assert onboarding.provision_calls == 1
    assert root is not None and root.drive_file_id == "root"
    assert note.parent_ids


@pytest.mark.anyio
async def test_note_creation_replaces_trashed_drive_root_folder(db_session: AsyncSession) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    drive.items["root"] = drive._item(
        "root", "AI Notes", FOLDER_MIME_TYPE, (), trashed=True
    )
    onboarding = FakeOnboarding(drive)
    service = WorkspaceService(
        onboarding=onboarding,  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="New root.md", content="Body"
    )

    root = await db_session.scalar(select(DriveRoot).where(DriveRoot.workspace_id == workspace.id))
    assert onboarding.provision_calls == 1
    assert root is not None and root.drive_file_id == "provisioned-root"
    assert note.parent_ids


@pytest.mark.anyio
async def test_list_workspace_items_uses_cached_drive_metadata(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Cached.md", content="Cached"
    )
    attachment = await service.upload_file(
        db_session,
        user=user,
        workspace=workspace,
        name="Cached.pdf",
        mime_type="application/pdf",
        content=b"cached attachment",
    )
    drive.get_item_calls = 0

    notes = await service.list_notes(db_session, user=user, workspace=workspace)
    attachments = await service.list_attachments(
        db_session, user=user, workspace=workspace
    )

    assert drive.get_item_calls == 0
    assert [(item.id, item.name, item.mime_type) for item in notes] == [
        (note.id, "Cached", "application/vnd.google-apps.document")
    ]
    assert len(attachments) == 1
    assert attachments[0].drive_file_id == attachment.id
    assert (attachments[0].name, attachments[0].mime_type) == (
        "Cached.pdf",
        "application/pdf",
    )


@pytest.mark.anyio
async def test_sync_reconciles_known_trashed_items_without_reindexing(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    db_session.add(WorkspaceMember(workspace_id=workspace.id, user_id=user.id, role="owner"))
    await db_session.commit()

    note = await service.create_note(
        db_session,
        user=user,
        workspace=workspace,
        name="Deleted.md",
        content="Deleted",
        knowledge_scope="global",
    )
    attachment = await service.upload_file(
        db_session,
        user=user,
        workspace=workspace,
        name="Deleted.pdf",
        mime_type="application/pdf",
        content=b"deleted attachment",
        knowledge_scope="global",
    )
    initial_versions = len(list(await db_session.scalars(select(NoteVersion))))
    initial_jobs = len(list(await db_session.scalars(select(ExtractionJob))))

    await drive.update_metadata("drive-token", note.drive_file_id, trashed=True)
    await drive.update_metadata("drive-token", attachment.id, trashed=True)

    result = await service.sync(db_session, user=user, workspace=workspace)

    stored_note = await db_session.get(Note, note.id)
    stored_attachment = await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == attachment.id)
    )
    assert stored_note is not None and stored_note.drive_trashed is True
    assert stored_note.deleted_at is not None
    assert stored_attachment is not None and stored_attachment.drive_trashed is True
    assert stored_attachment.deleted_at is not None
    # The managed Global Knowledge folder is active; only the trashed files are excluded.
    assert result.items_seen == 1
    assert result.notes_added == 0
    assert result.attachments_added == 0
    assert result.notes_updated == 0
    assert result.attachments_updated == 0
    assert len(await service.list_notes(db_session, user=user, workspace=workspace)) == 0
    assert len(await service.list_attachments(db_session, user=user, workspace=workspace)) == 0
    assert len(
        await service.list_notes(
            db_session, user=user, workspace=workspace, include_trashed=True
        )
    ) == 1
    assert len(
        await service.list_attachments(
            db_session, user=user, workspace=workspace, include_trashed=True
        )
    ) == 1
    assert len(list(await db_session.scalars(select(NoteVersion)))) == initial_versions
    assert len(list(await db_session.scalars(select(ExtractionJob)))) == initial_jobs


@pytest.mark.anyio
async def test_note_reads_reject_live_and_cached_drive_trash(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Gone.md", content="secret text"
    )
    await drive.update_metadata("drive-token", note.drive_file_id, trashed=True)

    with pytest.raises(WorkspaceItemNotFoundError):
        await service.get_note(db_session, user=user, workspace=workspace, note_id=note.id)
    with pytest.raises(WorkspaceItemNotFoundError):
        await service.get_note_update_grounding(
            db_session, user=user, workspace=workspace, note_id=note.id
        )


@pytest.mark.anyio
async def test_sync_ignores_unknown_trashed_items_but_imports_active_items(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    trashed_note = await drive.create_file(
        "drive-token",
        parent_id="root",
        name="Deleted.md",
        mime_type="text/markdown",
        content=b"deleted",
    )
    await drive.update_metadata("drive-token", trashed_note.id, trashed=True)
    trashed_attachment = await drive.create_file(
        "drive-token",
        parent_id="root",
        name="Deleted.pdf",
        mime_type="application/pdf",
        content=b"deleted attachment",
    )
    await drive.update_metadata("drive-token", trashed_attachment.id, trashed=True)
    active_note = await drive.create_file(
        "drive-token",
        parent_id="root",
        name="Active.md",
        mime_type="text/markdown",
        content=b"active",
    )
    active_attachment = await drive.create_file(
        "drive-token",
        parent_id="root",
        name="Active.pdf",
        mime_type="application/pdf",
        content=b"active attachment",
    )

    result = await service.sync(db_session, user=user, workspace=workspace)

    assert result.items_seen == 2
    assert result.notes_added == 0
    assert result.attachments_added == 2
    assert result.notes_updated == 0
    assert result.attachments_updated == 0
    assert await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == active_note.id)
    ) is not None
    assert await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == active_attachment.id)
    ) is not None
    assert await db_session.scalar(
        select(Note).where(Note.drive_file_id == trashed_note.id)
    ) is None
    assert await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == trashed_attachment.id)
    ) is None


@pytest.mark.anyio
async def test_sync_reconciles_nested_contents_of_trashed_and_restored_folders(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    outer = await drive.create_folder("drive-token", parent_id="root", name="Outer")
    inner = await drive.create_folder("drive-token", parent_id=outer.id, name="Inner")
    known_note = await drive.create_file(
        "drive-token",
        parent_id=inner.id,
        name="Known.md",
        mime_type="text/markdown",
        content=b"known",
    )
    known_attachment = await drive.create_file(
        "drive-token",
        parent_id=inner.id,
        name="Known.pdf",
        mime_type="application/pdf",
        content=b"pdf",
    )

    initial = await service.sync(db_session, user=user, workspace=workspace)
    assert initial.notes_added == 0
    assert initial.attachments_added == 2
    cached_note = await db_session.scalar(select(Attachment).where(Attachment.drive_file_id == known_note.id))
    cached_attachment = await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == known_attachment.id)
    )
    assert cached_note is not None and cached_attachment is not None

    late_note = await drive.create_file(
        "drive-token",
        parent_id=inner.id,
        name="Late.md",
        mime_type="text/markdown",
        content=b"late",
    )
    late_attachment = await drive.create_file(
        "drive-token",
        parent_id=inner.id,
        name="Late.pdf",
        mime_type="application/pdf",
        content=b"late pdf",
    )
    await drive.update_metadata("drive-token", outer.id, trashed=True)

    trashed = await service.sync(db_session, user=user, workspace=workspace)
    await db_session.refresh(cached_note)
    await db_session.refresh(cached_attachment)
    assert cached_note.drive_trashed is True and cached_note.deleted_at is not None
    assert cached_attachment.drive_trashed is True and cached_attachment.deleted_at is not None
    assert trashed.notes_added == trashed.attachments_added == 0
    assert await db_session.scalar(select(Note).where(Note.drive_file_id == late_note.id)) is None
    assert await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == late_attachment.id)
    ) is None

    await drive.update_metadata("drive-token", outer.id, trashed=False)
    restored = await service.sync(db_session, user=user, workspace=workspace)
    await db_session.refresh(cached_note)
    await db_session.refresh(cached_attachment)
    assert cached_note.drive_trashed is False and cached_note.deleted_at is None
    assert cached_attachment.drive_trashed is False and cached_attachment.deleted_at is None
    assert restored.notes_added == 0
    assert restored.attachments_added == 2
    assert await db_session.scalar(select(Attachment).where(Attachment.drive_file_id == late_note.id)) is not None
    assert await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == late_attachment.id)
    ) is not None


@pytest.mark.anyio
async def test_attachment_viewer_returns_authorized_current_extracted_content(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    uploaded = await service.upload_file(
        db_session,
        user=user,
        workspace=workspace,
        name="Viewer.pdf",
        mime_type="application/pdf",
        content=b"source bytes are not returned",
    )
    attachment = await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == uploaded.id)
    )
    assert attachment is not None
    current_revision = drive.items[attachment.drive_file_id].revision_id
    extraction = ContentExtraction(
        attachment_id=attachment.id,
        source_revision_id=current_revision,
        source_checksum=checksum(b"source bytes are not returned"),
        source_mime_type="application/pdf",
        extractor_version=IngestionService.extractor_version_for("application/pdf"),
        status="indexed",
        extracted_text="# Current source\n\nRendered as Markdown.",
    )
    db_session.add(extraction)
    await db_session.flush()
    body = "# Current source\n\nRendered as Markdown."
    db_session.add(ContentChunk(
        workspace_id=workspace.id, content_extraction_id=extraction.id, ordinal=0,
        text=body, section_path=[], character_start=0, character_end=len(body),
        content_checksum=checksum(body), search_text=body,
    ))
    db_session.add(
        ExtractionJob(
            workspace_id=workspace.id,
            note_version_id=None,
            attachment_id=attachment.id,
            source_key=f"attachment:{attachment.id}",
            source_revision_id=current_revision,
            mime_type="application/pdf",
            extractor_version="test",
            status="indexed",
        )
    )
    await db_session.commit()

    app = create_app()

    async def override_session():
        yield db_session

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_auth_context] = lambda: AuthContext(
        user=user, workspace=workspace
    )
    app.dependency_overrides[get_workspace_service] = lambda: service
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get(f"/api/v1/notes/attachments/{attachment.id}")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    payload = response.json()
    assert {
        key: payload[key]
        for key in (
            "id",
            "drive_file_id",
            "name",
            "mime_type",
            "trashed",
            "revision_id",
            "knowledge_scope",
            "scope_folder_id",
            "extraction_status",
            "extraction_error_code",
            "content",
        )
    } == {
        "id": attachment.id,
        "drive_file_id": attachment.drive_file_id,
        "name": "Viewer.pdf",
        "mime_type": "application/pdf",
        "trashed": False,
        "revision_id": current_revision,
        "knowledge_scope": "personal",
        "scope_folder_id": attachment.scope_folder_id,
        "extraction_status": "indexed",
        "extraction_error_code": None,
        "content": "# Current source\n\nRendered as Markdown.",
    }
    assert payload["modified_at"] is not None
    assert b"source bytes are not returned" not in response.content


@pytest.mark.anyio
async def test_attachment_viewer_hides_extraction_from_an_old_drive_revision(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    uploaded = await service.upload_file(
        db_session,
        user=user,
        workspace=workspace,
        name="Changing.pdf",
        mime_type="application/pdf",
        content=b"revision one",
    )
    attachment = await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == uploaded.id)
    )
    assert attachment is not None
    old_revision = drive.items[attachment.drive_file_id].revision_id
    db_session.add(
        ContentExtraction(
            attachment_id=attachment.id,
            source_revision_id=old_revision,
            status="indexed",
            extracted_text="Stale extracted content",
        )
    )
    await db_session.commit()
    current_item = await drive.update_content(
        "drive-token",
        attachment.drive_file_id,
        content=b"revision two",
        mime_type="application/pdf",
    )

    app = create_app()

    async def override_session():
        yield db_session

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_auth_context] = lambda: AuthContext(
        user=user, workspace=workspace
    )
    app.dependency_overrides[get_workspace_service] = lambda: service
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get(f"/api/v1/notes/attachments/{attachment.id}")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["revision_id"] == current_item.revision_id
    assert response.json()["content"] is None
    assert response.json()["extraction_status"] == "pending"


@pytest.mark.anyio
async def test_attachment_viewer_does_not_disclose_another_users_personal_attachment(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    other = User(google_subject="viewer-other", email="other@example.com")
    db_session.add(other)
    await db_session.commit()
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    uploaded = await service.upload_file(
        db_session,
        user=user,
        workspace=workspace,
        name="Private.pdf",
        mime_type="application/pdf",
        content=b"private content",
    )
    attachment = await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == uploaded.id)
    )
    assert attachment is not None

    app = create_app()

    async def override_session():
        yield db_session

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_auth_context] = lambda: AuthContext(
        user=other, workspace=workspace
    )
    app.dependency_overrides[get_workspace_service] = lambda: service
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get(f"/api/v1/notes/attachments/{attachment.id}")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 404


@pytest.mark.anyio
async def test_default_personal_scope_reuses_existing_my_notes_folder(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    existing_folder = await drive.create_folder("drive-token", parent_id="root", name="My Notes")
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Recovered.md", content="Recovered"
    )

    assert note.parent_ids == (existing_folder.id,)
    assert len(
        [
            item
            for item in drive.items.values()
            if item.parent_ids == ("root",) and item.name == "My Notes" and item.is_folder
        ]
    ) == 1


@pytest.mark.anyio
async def test_manual_sync_registers_user_documents_only_as_attachments(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    folder = await drive.create_folder("drive-token", parent_id="root", name="Research")
    await drive.create_file(
        "drive-token",
        parent_id=folder.id,
        name="Imported.md",
        mime_type="text/markdown",
        content=b"Imported",
    )
    await drive.create_google_document(
        "drive-token",
        parent_id="root",
        name="Imported Google Doc",
        content="# Google source\n\nImported source text.",
    )
    await drive.create_file(
        "drive-token",
        parent_id="root",
        name="Imported.txt",
        mime_type="text/plain",
        content=b"Plain text source",
    )
    await drive.create_file(
        "drive-token",
        parent_id="root",
        name="Source.pdf",
        mime_type="application/pdf",
        content=b"PDF",
    )
    await drive.create_file(
        "drive-token",
        parent_id="root",
        name="looks-like-a-document.md",
        mime_type="text/markdown",
        content=b'{"schema_version":"1","conversations":[]}',
        app_properties={"ai_notes_type": CONVERSATION_FILE_MARKER, "note_id": "note-1"},
    )
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    result = await service.sync(db_session, user=user, workspace=workspace)

    assert result.notes_added == 0
    assert result.attachments_added == 4
    assert result.items_seen == 6
    assert await db_session.scalar(
        select(Note).where(Note.is_app_created.is_(False))
    ) is None

    imported_ids = {
        item.id
        for item in drive.items.values()
        if (
            item.mime_type
            in {
                GOOGLE_DOCUMENT_MIME_TYPE,
                "text/markdown",
                "text/plain",
                "application/pdf",
            }
            and item.name != "looks-like-a-document.md"
        )
    }
    attachments = list(
        await db_session.scalars(
            select(Attachment).where(Attachment.drive_file_id.in_(imported_ids))
        )
    )
    assert {attachment.drive_file_id for attachment in attachments} == imported_ids
    jobs = list(
        await db_session.scalars(
            select(ExtractionJob).where(
                ExtractionJob.attachment_id.in_([attachment.id for attachment in attachments])
            )
        )
    )
    assert len(jobs) == 4
    assert {job.mime_type for job in jobs} == {
        GOOGLE_DOCUMENT_MIME_TYPE,
        "text/markdown",
        "text/plain",
        "application/pdf",
    }


@pytest.mark.anyio
async def test_manual_sync_reindexes_changed_known_drive_items(db_session: AsyncSession) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Fresh.md", content="Original"
    )
    attachment = await service.upload_file(
        db_session,
        user=user,
        workspace=workspace,
        name="Source.txt",
        mime_type="text/plain",
        content=b"Original attachment",
    )

    await drive.update_google_document("drive-token", note.drive_file_id, content="Updated")
    await drive.update_content(
        "drive-token",
        attachment.id,
        content=b"Updated attachment",
        mime_type="text/plain",
    )
    result = await service.sync(db_session, user=user, workspace=workspace)

    versions = list(
        await db_session.scalars(select(NoteVersion).where(NoteVersion.note_id == note.id))
    )
    attachment_record = await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == attachment.id)
    )
    assert result.notes_updated == 1
    assert result.attachments_updated == 1
    assert len(versions) == 2
    assert attachment_record is not None
    attachment_jobs = list(
        await db_session.scalars(
            select(ExtractionJob).where(ExtractionJob.attachment_id == attachment_record.id)
        )
    )
    assert len(attachment_jobs) == 2
    assert {job.status for job in attachment_jobs} == {"pending"}


@pytest.mark.anyio
async def test_manual_sync_preserves_index_when_drive_revision_has_same_content(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Stable.md", content="Same content"
    )
    attachment = await service.upload_file(
        db_session,
        user=user,
        workspace=workspace,
        name="Stable.txt",
        mime_type="text/plain",
        content=b"Same attachment content",
    )
    original_note_revision = note.revision_id
    original_attachment_revision = drive.items[attachment.id].revision_id
    note_version = await db_session.scalar(
        select(NoteVersion).where(NoteVersion.note_id == note.id)
    )
    attachment_record = await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == attachment.id)
    )
    assert note_version is not None
    assert attachment_record is not None
    note_version.content_checksum = checksum(b"Same content")
    attachment_record.content_checksum = checksum(b"Same attachment content")
    note_job = await db_session.scalar(
        select(ExtractionJob).where(ExtractionJob.note_version_id == note_version.id)
    )
    attachment_job = await db_session.scalar(
        select(ExtractionJob).where(ExtractionJob.attachment_id == attachment_record.id)
    )
    assert note_job is not None
    assert attachment_job is not None
    note_job.status = attachment_job.status = "indexed"
    indexed_note = ContentExtraction(
        note_version_id=note_version.id,
        source_revision_id=note_version.drive_revision_id,
        source_checksum=checksum(b"Same content"),
        extractor_version="test",
        status="indexed",
        extracted_text="Same content",
        content_checksum=checksum("Same content"),
    )
    indexed_attachment = ContentExtraction(
        attachment_id=attachment_record.id,
        source_revision_id=original_attachment_revision,
        source_checksum=checksum(b"Same attachment content"),
        extractor_version="test",
        status="indexed",
        extracted_text="Same attachment content",
        content_checksum=checksum("Same attachment content"),
    )
    db_session.add_all((indexed_note, indexed_attachment))
    await db_session.flush()
    note_version.content_extraction_id = indexed_note.id
    attachment_record.content_extraction_id = indexed_attachment.id
    indexed_chunks = [
        ContentChunk(
            workspace_id=workspace.id,
            content_extraction_id=extraction.id,
            ordinal=0,
            text=body,
            section_path=[],
            character_start=0,
            character_end=len(body),
            content_checksum=checksum(body),
            search_text=body,
        )
        for extraction, body in (
            (indexed_note, "Same content"),
            (indexed_attachment, "Same attachment content"),
        )
    ]
    db_session.add_all(indexed_chunks)
    await db_session.commit()

    # Drive metadata edits advance revision IDs without changing the source bytes.
    await drive.update_metadata("drive-token", note.drive_file_id, name="Renamed.md")
    await drive.update_metadata("drive-token", attachment.id, name="Renamed.txt")
    current_note_revision = drive.items[note.drive_file_id].revision_id
    current_attachment_revision = drive.items[attachment.id].revision_id
    result = await service.sync(db_session, user=user, workspace=workspace)

    note_versions = list(
        await db_session.scalars(select(NoteVersion).where(NoteVersion.note_id == note.id))
    )
    note_jobs = list(
        await db_session.scalars(
            select(ExtractionJob).where(
                ExtractionJob.note_version_id.in_([v.id for v in note_versions])
            )
        )
    )
    await db_session.refresh(indexed_note)
    await db_session.refresh(indexed_attachment)
    remaining_indexed_chunks = list(
        await db_session.scalars(
            select(ContentChunk).where(
                ContentChunk.content_extraction_id.in_((indexed_note.id, indexed_attachment.id))
            )
        )
    )
    attachment_jobs = list(
        await db_session.scalars(
            select(ExtractionJob).where(ExtractionJob.attachment_id == attachment_record.id)
        )
    )

    current_version = next(v for v in note_versions if v.drive_revision_id == current_note_revision)
    current_note_job = next(
        job for job in note_jobs if job.source_revision_id == current_note_revision
    )
    current_attachment_job = next(
        job for job in attachment_jobs if job.source_revision_id == current_attachment_revision
    )
    ingestion = IngestionService()
    current_note_extraction = await ingestion.index_job(
        db_session, job=current_note_job, raw=b"Same content", filename="Renamed.md"
    )
    current_attachment_extraction = await ingestion.index_job(
        db_session,
        job=current_attachment_job,
        raw=b"Same attachment content",
        filename="Renamed.txt",
    )
    await db_session.refresh(current_version)
    await db_session.refresh(attachment_record)

    assert original_note_revision != drive.items[note.drive_file_id].revision_id
    assert original_attachment_revision != drive.items[attachment.id].revision_id
    assert result.notes_updated == 0
    assert result.attachments_updated == 0
    assert len(note_versions) == 2
    assert len(note_jobs) == 2
    assert len(attachment_jobs) == 2
    assert current_version.content_checksum == checksum(b"Same content")
    assert current_version.content_extraction_id == current_note_extraction.id
    assert attachment_record.content_checksum == checksum(b"Same attachment content")
    assert attachment_record.content_extraction_id == current_attachment_extraction.id
    assert indexed_note.status == indexed_attachment.status == "indexed"
    assert indexed_note.content_checksum == checksum("Same content")
    assert indexed_attachment.content_checksum == checksum("Same attachment content")
    assert {chunk.id for chunk in remaining_indexed_chunks} == {
        chunk.id for chunk in indexed_chunks
    }

    class TestEncoder:
        def encode(self, text: str) -> tuple[float, ...]:
            return (1.0, float(len(text)))

    retrieval = RetrievalService(encoder=TestEncoder(), model_name="test", model_revision="v1")
    results = await retrieval.retrieve(
        db_session,
        workspace_id=workspace.id,
        prompt="Same content",
        revisions_by_note_id={note.id: current_note_revision},
        revisions_by_attachment_id={attachment_record.id: current_attachment_revision},
    )
    assert {result.text for result in results} == {
        "Same content",
        "Same attachment content",
    }


@pytest.mark.anyio
async def test_reindex_controls_replace_current_derived_output(db_session: AsyncSession) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Refresh.md", content="First"
    )
    attachment = await service.upload_file(
        db_session,
        user=user,
        workspace=workspace,
        name="Refresh.txt",
        mime_type="text/plain",
        content=b"First attachment",
    )

    existing_jobs = list(await db_session.scalars(select(ExtractionJob)))
    assert len(existing_jobs) == 2
    for job in existing_jobs:
        job.status = "failed_permanent"
        job.attempt_count = 3
        job.error_code = "retry_exhausted"
    await db_session.commit()

    refreshed_note = await service.reindex_note(
        db_session, user=user, workspace=workspace, note_id=note.id
    )
    attachment_record = await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == attachment.id)
    )
    assert attachment_record is not None
    refreshed_attachment = await service.reindex_attachment(
        db_session,
        user=user,
        workspace=workspace,
        attachment_id=attachment_record.id,
    )

    jobs = list(await db_session.scalars(select(ExtractionJob)))
    assert refreshed_note.extraction_status == "pending"
    assert refreshed_attachment.extraction_status == "pending"
    assert len(jobs) == 2
    assert {job.attempt_count for job in jobs} == {0}
    jobs[0].status = "failed_retryable"
    jobs[0].error_code = "converter_unavailable"
    await db_session.commit()

    metrics = await service.operation_metrics(db_session, user=user, workspace=workspace)

    assert metrics.total_jobs == 2
    assert metrics.indexed_jobs == 0
    assert metrics.pending_jobs == 1
    assert metrics.retryable_failures == 1
    assert metrics.total_attempts == 0


@pytest.mark.anyio
async def test_drive_notification_records_pending_work_without_syncing(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    subscription = DriveChangeSubscription(
        workspace_id=workspace.id,
        user_id=user.id,
        channel_id="channel-1",
        resource_id="resource-1",
        channel_token="notification-token",
    )
    db_session.add(subscription)
    await db_session.commit()

    assert await service.handle_drive_change_notification(
        db_session,
        channel_id="channel-1",
        channel_token="notification-token",
        resource_id="resource-1",
        message_number="2",
    )
    assert subscription.last_message_number == 2
    assert subscription.processed_message_number == 0
    scheduled_at = subscription.next_sync_at
    assert scheduled_at is not None
    assert drive.list_children_calls == 0
    assert await service.handle_drive_change_notification(
        db_session,
        channel_id="channel-1",
        channel_token="notification-token",
        resource_id="resource-1",
        message_number="2",
    )
    assert subscription.next_sync_at == scheduled_at
    assert drive.list_children_calls == 0
    assert await service.handle_drive_change_notification(
        db_session,
        channel_id="channel-1",
        channel_token="notification-token",
        resource_id="resource-1",
        message_number="3",
    )
    assert subscription.last_message_number == 3
    assert subscription.processed_message_number == 0
    assert subscription.next_sync_at == scheduled_at
    assert drive.list_children_calls == 0

    await service.sync(db_session, user=user, workspace=workspace)
    assert drive.list_children_calls > 0


class RecordingSyncOperations:
    def __init__(self, on_sync=None, *, fail: bool = False) -> None:
        self.calls = 0
        self.on_sync = on_sync
        self.fail = fail

    async def sync(self, session: AsyncSession, *, user: User, workspace: Workspace) -> None:
        self.calls += 1
        if self.on_sync is not None:
            await self.on_sync(session)
        if self.fail:
            raise RuntimeError("sync failed")


@pytest.mark.anyio
async def test_drive_sync_scheduler_preserves_arrivals_during_scan_and_coalesces(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    now = datetime.now(UTC)
    subscription = DriveChangeSubscription(
        workspace_id=workspace.id,
        user_id=user.id,
        channel_id="channel-scheduled",
        resource_id="resource-scheduled",
        channel_token="notification-token",
        last_message_number=2,
        processed_message_number=0,
        next_sync_at=now - timedelta(seconds=1),
    )
    db_session.add(subscription)
    await db_session.commit()

    clock_now = now

    def clock() -> datetime:
        return clock_now

    injected_arrival = False

    async def renew_and_receive_during_scan(session: AsyncSession) -> None:
        nonlocal injected_arrival
        if injected_arrival:
            return
        in_flight = await session.get(DriveChangeSubscription, subscription.id)
        assert in_flight is not None
        # Renewal gives the subscription a new channel with its own message sequence.
        in_flight.channel_id = "channel-scheduled-renewed"
        in_flight.resource_id = "resource-scheduled-renewed"
        in_flight.channel_token = "renewed-token"
        in_flight.last_message_number = 1
        in_flight.processed_message_number = 0
        in_flight.next_sync_at = clock_now + timedelta(seconds=300)
        injected_arrival = True

    operations = RecordingSyncOperations(renew_and_receive_during_scan)
    scheduler = DriveSyncScheduler(
        sessions=async_sessionmaker(
            db_session.bind, expire_on_commit=False  # type: ignore[arg-type]
        ),
        operations=operations,  # type: ignore[arg-type]
        coalesce_seconds=300,
        clock=clock,
    )

    assert await scheduler.run_once()
    await db_session.refresh(subscription)
    assert operations.calls == 1
    assert subscription.channel_id == "channel-scheduled-renewed"
    assert subscription.last_message_number == 1
    assert subscription.processed_message_number == 0
    assert subscription.last_sync_at.replace(tzinfo=UTC) == now
    assert subscription.next_sync_at.replace(tzinfo=UTC) == now + timedelta(seconds=300)
    assert subscription.sync_lease_until is None

    clock_now = now + timedelta(seconds=299)
    assert not await scheduler.run_once()
    assert operations.calls == 1

    clock_now = now + timedelta(seconds=301)
    assert await scheduler.run_once()
    await db_session.refresh(subscription)
    assert operations.calls == 2
    assert subscription.processed_message_number == 1
    assert subscription.next_sync_at is None


@pytest.mark.anyio
async def test_drive_sync_scheduler_leaves_failed_work_retryable_and_respects_lease(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    now = datetime.now(UTC)
    subscription = DriveChangeSubscription(
        workspace_id=workspace.id,
        user_id=user.id,
        channel_id="channel-retry",
        resource_id="resource-retry",
        channel_token="notification-token",
        last_message_number=4,
        processed_message_number=2,
        next_sync_at=now - timedelta(seconds=1),
        sync_lease_until=now + timedelta(seconds=10),
    )
    db_session.add(subscription)
    await db_session.commit()

    clock_now = now

    def clock() -> datetime:
        return clock_now

    operations = RecordingSyncOperations(fail=True)
    scheduler = DriveSyncScheduler(
        sessions=async_sessionmaker(
            db_session.bind, expire_on_commit=False  # type: ignore[arg-type]
        ),
        operations=operations,  # type: ignore[arg-type]
        retry_base_seconds=30,
        clock=clock,
    )

    assert not await scheduler.run_once()
    assert operations.calls == 0
    subscription.sync_lease_until = None
    await db_session.commit()

    assert await scheduler.run_once()
    await db_session.refresh(subscription)
    assert operations.calls == 1
    assert subscription.last_message_number == 4
    assert subscription.processed_message_number == 2
    assert subscription.next_sync_at.replace(tzinfo=UTC) == now + timedelta(seconds=30)
    assert subscription.sync_lease_until is None


@pytest.mark.anyio
async def test_drive_watch_renewal_reschedules_pending_sync(db_session: AsyncSession) -> None:
    class RenewingDrive(FakeDrive):
        async def get_start_change_token(self, _: str) -> str:
            return "start-token"

        async def watch_changes(self, _: str, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                channel_id=kwargs["channel_id"],
                resource_id="resource-renewed",
                expiration_at=kwargs["expiration_at"],
            )

    user, workspace = await workspace_context(db_session)
    drive = RenewingDrive()
    onboarding = FakeOnboarding(drive)
    onboarding.settings.drive_notification_callback_url = "https://example.test/drive-events"
    onboarding.settings.drive_notification_renewal_seconds = 86_400
    service = WorkspaceService(
        onboarding=onboarding,  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    subscription = DriveChangeSubscription(
        workspace_id=workspace.id,
        user_id=user.id,
        channel_id="channel-expired",
        resource_id="resource-expired",
        channel_token="old-token",
        expiration_at=datetime.now(UTC) - timedelta(seconds=1),
        last_message_number=7,
        processed_message_number=5,
        next_sync_at=datetime.now(UTC) + timedelta(minutes=1),
    )
    db_session.add(subscription)
    await db_session.commit()

    assert await service.ensure_drive_change_subscription(
        db_session, user=user, workspace=workspace
    )
    # Google restarts message numbering for a newly-created watch channel.
    assert subscription.last_message_number == 0
    assert subscription.processed_message_number == 0
    assert subscription.next_sync_at is not None


@pytest.mark.anyio
async def test_renewed_drive_channel_accepts_fresh_message_number_after_completed_sync(
    db_session: AsyncSession,
) -> None:
    class RenewingDrive(FakeDrive):
        async def get_start_change_token(self, _: str) -> str:
            return "start-token"

        async def watch_changes(self, _: str, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                channel_id=kwargs["channel_id"],
                resource_id="resource-renewed",
                expiration_at=kwargs["expiration_at"],
            )

    user, workspace = await workspace_context(db_session)
    drive = RenewingDrive()
    onboarding = FakeOnboarding(drive)
    onboarding.settings.drive_notification_callback_url = "https://example.test/drive-events"
    onboarding.settings.drive_notification_renewal_seconds = 86_400
    service = WorkspaceService(
        onboarding=onboarding,  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    subscription = DriveChangeSubscription(
        workspace_id=workspace.id,
        user_id=user.id,
        channel_id="channel-old-complete",
        resource_id="resource-old-complete",
        channel_token="old-token",
        expiration_at=datetime.now(UTC) - timedelta(seconds=1),
        last_message_number=7,
        processed_message_number=7,
    )
    db_session.add(subscription)
    await db_session.commit()

    assert await service.ensure_drive_change_subscription(
        db_session, user=user, workspace=workspace
    )
    assert await service.handle_drive_change_notification(
        db_session,
        channel_id=subscription.channel_id,
        channel_token=subscription.channel_token,
        resource_id=subscription.resource_id,
        message_number="1",
    )
    assert subscription.last_message_number == 1
    assert subscription.processed_message_number == 0
    assert subscription.next_sync_at is not None


@pytest.mark.anyio
async def test_existing_drive_subscription_accepts_naive_sqlite_expiration(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    onboarding = FakeOnboarding(drive)
    onboarding.settings.drive_notification_callback_url = "https://example.test/drive-events"
    service = WorkspaceService(
        onboarding=onboarding,  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    db_session.add(
        DriveChangeSubscription(
            workspace_id=workspace.id,
            user_id=user.id,
            channel_id="channel-naive",
            resource_id="resource-naive",
            channel_token="notification-token",
            expiration_at=datetime.now() + timedelta(hours=2),
        )
    )
    await db_session.commit()

    assert await service.ensure_drive_change_subscription(
        db_session, user=user, workspace=workspace
    )


@pytest.mark.anyio
async def test_links_include_forward_links_and_backlinks(db_session: AsyncSession) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    first = await service.create_note(
        db_session, user=user, workspace=workspace, name="First.md", content="First"
    )
    second = await service.create_note(
        db_session, user=user, workspace=workspace, name="Second.md", content="Second"
    )

    link = await service.create_link(
        db_session,
        user=user,
        workspace=workspace,
        source_note_id=first.id,
        target_note_id=second.id,
    )

    assert [value.id for value in await service.list_links(
        db_session, workspace=workspace, note_id=first.id
    )] == [link.id]
    assert [value.id for value in await service.list_links(
        db_session, workspace=workspace, note_id=second.id
    )] == [link.id]
    assert await db_session.scalar(select(Note).where(Note.id == first.id)) is not None


@pytest.mark.anyio
async def test_note_conversation_view_returns_only_approved_linked_conversations(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Plan.md", content="# Plan"
    )
    conversation = AiConversation(workspace_id=workspace.id, created_by_user_id=user.id)
    db_session.add(conversation)
    await db_session.flush()
    db_session.add(NoteConversationLink(note_id=note.id, conversation_id=conversation.id))
    baseline_list_calls = drive.list_children_calls
    await service.record_conversation_message(
        db_session,
        user=user,
        workspace=workspace,
        conversation_id=conversation.id,
        role="user",
        content="Update launch plan.",
    )
    assert drive.list_children_calls == baseline_list_calls + 1
    await service.record_conversation_message(
        db_session,
        user=user,
        workspace=workspace,
        conversation_id=conversation.id,
        role="assistant",
        content="Add the launch date.",
    )
    assert drive.list_children_calls == baseline_list_calls + 2
    await db_session.commit()

    viewer = User(
        google_subject="shared-viewer",
        email="viewer@example.com",
        display_name="Shared Viewer",
    )
    db_session.add(viewer)
    await db_session.commit()

    values = await service.list_note_conversations(
        db_session, user=viewer, workspace=workspace, note_id=note.id
    )

    assert len(values) == 1
    assert values[0].title == "Update launch plan."
    assert [message.content for message in values[0].messages] == [
        "Update launch plan.",
        "Add the launch date.",
    ]


@pytest.mark.anyio
async def test_approved_pending_transcript_moves_only_settled_entries_to_note_drive_file(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Plan.md", content="# Plan"
    )
    conversation = AiConversation(
        workspace_id=workspace.id,
        created_by_user_id=user.id,
        pending_transcript={
            "approval-approved": [
                {"id": "user-1", "role": "user", "content": "Update this note"},
                {"id": "assistant-1", "role": "assistant", "content": "Add the launch date."},
            ],
            "approval-rejected": [
                {"id": "user-2", "role": "user", "content": "Update other content"},
                {"id": "assistant-2", "role": "assistant", "content": "Rejected proposal preview."},
            ],
            "approval-pending": [
                {"id": "user-3", "role": "user", "content": "Still pending"},
                {"id": "assistant-3", "role": "assistant", "content": "Pending proposal preview."},
            ],
        },
    )
    db_session.add(conversation)
    await db_session.flush()
    conversation_id = conversation.id
    workspace_id = workspace.id
    note_id = note.id
    user_id = user.id
    run = AiRun(
        workspace_id=workspace.id,
        conversation_id=conversation.id,
        requested_by_user_id=user.id,
        operation="update_note",
        status="completed",
    )
    db_session.add(run)
    await db_session.flush()
    for approval_id, status in (
        ("approval-approved", "executed"),
        ("approval-rejected", "rejected"),
        ("approval-pending", "pending"),
    ):
        db_session.add(
            ApprovalRequest(
                id=approval_id,
                workspace_id=workspace.id,
                ai_run_id=run.id,
                requested_by_user_id=user.id,
                status=status,
                operation="update_note",
                target_type="note",
                target_id=note.id,
                proposal={"operation": "update_note"},
            )
        )
    await db_session.commit()
    baseline_creates = drive.counter

    await service.link_conversation_to_note(
        db_session,
        user=user,
        workspace=workspace,
        note_id=note.id,
        conversation_id=conversation_id,
        approval_id="approval-approved",
    )
    await db_session.rollback()
    workspace = await db_session.get(Workspace, workspace_id)
    user = await db_session.get(User, user_id)
    conversation = await db_session.get(AiConversation, conversation_id)
    assert workspace is not None and user is not None and conversation is not None
    await service.link_conversation_to_note(
        db_session,
        user=user,
        workspace=workspace,
        note_id=note_id,
        conversation_id=conversation_id,
        approval_id="approval-approved",
    )

    assert conversation.pending_transcript == {
        "approval-pending": [
            {"id": "user-3", "role": "user", "content": "Still pending"},
            {"id": "assistant-3", "role": "assistant", "content": "Pending proposal preview."},
        ]
    }
    assert drive.counter >= baseline_creates + 1
    note_conversation_file = next(
        item
        for item in drive.items.values()
        if (item.app_properties or {}).get("ai_notes_type") == CONVERSATION_FILE_MARKER
        and (item.app_properties or {}).get("note_id") == note.id
    )
    stored = decode_conversations(drive.content[note_conversation_file.id])
    assert len(stored) == 1
    assert [message["content"] for message in stored[0]["messages"]] == [
        "Update this note",
        "Add the launch date.",
    ]
    assert all(message.get("id") and message.get("created_at") for message in stored[0]["messages"])
    assert stored[0]["title"] == "Update this note"
    assert await db_session.scalar(
        select(NoteConversationLink).where(
            NoteConversationLink.note_id == note.id,
            NoteConversationLink.conversation_id == conversation.id,
        )
    ) is not None


@pytest.mark.anyio
async def test_pending_transcript_remains_assistant_context_without_note_viewer_link(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Plan.md", content="# Plan"
    )
    conversation = AiConversation(
        workspace_id=workspace.id,
        created_by_user_id=user.id,
        pending_transcript={
            "approval-1": [
                {
                    "id": "message-1",
                    "role": "user",
                    "content": "Update this note",
                    "created_at": "2026-12-23T12:00:00+00:00",
                },
                {
                    "id": "message-2",
                    "role": "assistant",
                    "content": "Add the launch date.",
                    "created_at": "2026-12-23T12:00:01+00:00",
                },
            ]
        },
    )
    db_session.add(conversation)
    await db_session.flush()

    context = await service.read_conversation_context(
        db_session,
        user=user,
        workspace=workspace,
        conversation_id=conversation.id,
        message_limit=10,
    )
    visible = await service.list_note_conversations(
        db_session, user=user, workspace=workspace, note_id=note.id
    )

    assert context == [
        "user: Update this note",
        "assistant: Add the launch date.",
    ]
    assert visible == []


@pytest.mark.anyio
async def test_directly_shared_personal_note_viewer_can_read_owner_conversation(
    db_session: AsyncSession,
) -> None:
    owner, workspace = await workspace_context(db_session)
    viewer = User(
        google_subject="direct-viewer",
        email="direct-viewer@example.com",
        display_name="Direct Viewer",
    )
    db_session.add(viewer)
    await db_session.commit()
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=owner, workspace=workspace, name="Private.md", content="Private"
    )
    conversation = AiConversation(workspace_id=workspace.id, created_by_user_id=owner.id)
    db_session.add(conversation)
    await db_session.flush()
    db_session.add(NoteConversationLink(note_id=note.id, conversation_id=conversation.id))
    await service.record_conversation_message(
        db_session,
        user=owner,
        workspace=workspace,
        conversation_id=conversation.id,
        role="assistant",
        content="Shared answer.",
    )
    await db_session.commit()

    values = await service.list_note_conversations(
        db_session, user=viewer, workspace=workspace, note_id=note.id
    )

    assert values[0].messages[0].content == "Shared answer."


@pytest.mark.anyio
async def test_unauthorized_personal_note_is_rejected_before_conversation_fetch(
    db_session: AsyncSession,
) -> None:
    owner, workspace = await workspace_context(db_session)
    viewer = User(
        google_subject="unauthorized-viewer",
        email="unauthorized@example.com",
        display_name="Unauthorized Viewer",
    )
    db_session.add(viewer)
    await db_session.commit()
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=owner, workspace=workspace, name="Private.md", content="Private"
    )
    before = drive.get_item_calls
    before_children = drive.list_children_calls
    drive.denied_file_ids.add(note.drive_file_id)

    with pytest.raises(WorkspaceItemNotFoundError):
        await service.list_note_conversations(
            db_session, user=viewer, workspace=workspace, note_id=note.id
        )

    assert drive.get_item_calls == before + 1
    assert drive.list_children_calls == before_children
