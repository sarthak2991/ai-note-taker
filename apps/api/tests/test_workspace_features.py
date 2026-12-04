from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.db.models import (
    Attachment,
    Base,
    DriveChangeSubscription,
    DriveRoot,
    ExtractionJob,
    KnowledgeScopeFolder,
    Note,
    NoteVersion,
    User,
    Workspace,
    WorkspaceMember,
)
from ai_notes.integrations.google_drive import (
    FOLDER_MIME_TYPE,
    GOOGLE_DOCUMENT_MIME_TYPE,
    DriveItem,
    DriveRevision,
)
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

    async def get_drive_access_token(self, *_: object, **__: object) -> str:
        return "drive-token"


class FakeDrive:
    def __init__(self) -> None:
        self.counter = 0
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
    ) -> DriveItem:
        return DriveItem(
            id=item_id,
            name=name,
            mime_type=mime_type,
            parent_ids=parents,
            trashed=trashed,
            modified_at=datetime.now(UTC),
            revision_id=f"revision-{self.counter}",
        )

    async def create_file(
        self,
        _: str,
        *,
        parent_id: str,
        name: str,
        mime_type: str,
        content: bytes,
    ) -> DriveItem:
        self.counter += 1
        item = self._item(f"file-{self.counter}", name, mime_type, (parent_id,))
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
        self, _: str, *, parent_id: str, name: str, content: str
    ) -> DriveItem:
        self.counter += 1
        item = self._item(f"file-{self.counter}", name, GOOGLE_DOCUMENT_MIME_TYPE, (parent_id,))
        self.items[item.id] = item
        self.content[item.id] = content.encode("utf-8")
        self._record_content_revision(item, self.content[item.id])
        return item

    async def get_google_document_markdown(self, _: str, file_id: str) -> str:
        return self.content[file_id].decode("utf-8")

    async def update_google_document(self, _: str, file_id: str, *, content: str) -> DriveItem:
        self.counter += 1
        current = self.items[file_id]
        item = self._item(file_id, current.name, GOOGLE_DOCUMENT_MIME_TYPE, current.parent_ids)
        self.items[file_id] = item
        self.content[file_id] = content.encode("utf-8")
        self._record_content_revision(item, self.content[file_id])
        return item

    async def get_item(self, _: str, file_id: str) -> DriveItem:
        return self.items[file_id]

    async def download(self, _: str, file_id: str) -> bytes:
        return self.content[file_id]

    async def list_revisions(self, _: str, file_id: str) -> list[DriveRevision]:
        return [
            DriveRevision(id=revision_id, modified_at=modified_at)
            for revision_id, _, modified_at in self.revisions[file_id]
        ]

    async def download_revision(
        self, _: str, file_id: str, revision_id: str, *, mime_type: str
    ) -> bytes:
        for candidate_id, content, _ in self.revisions[file_id]:
            if candidate_id == revision_id:
                return content
        raise AssertionError("missing fake Drive revision")

    async def list_children(
        self, _: str, parent_id: str, *, include_trashed: bool = False
    ) -> list[DriveItem]:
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
        item = self._item(file_id, current.name, mime_type, current.parent_ids)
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
    ) -> DriveItem:
        self.counter += 1
        current = self.items[file_id]
        item = self._item(
            file_id,
            name or current.name,
            current.mime_type,
            (parent_id,) if parent_id else current.parent_ids,
            trashed=current.trashed if trashed is None else trashed,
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
        trashed=True,
    )
    restored = await service.set_note_trashed(
        db_session,
        user=user,
        workspace=workspace,
        note_id=created.id,
        trashed=False,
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
    assert restored.trashed is False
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
async def test_note_content_can_be_restored_from_a_previous_drive_revision(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Plan.md", content="# Original"
    )
    await service.update_note(
        db_session, user=user, workspace=workspace, note_id=note.id, content="# Changed"
    )

    revisions = await service.list_note_revisions(
        db_session, user=user, workspace=workspace, note_id=note.id
    )

    assert len(revisions) == 1
    restored = await service.revert_note_revision(
        db_session,
        user=user,
        workspace=workspace,
        note_id=note.id,
        revision_id=revisions[0].id,
        expected_revision_id=revisions[0].expected_revision_id or "",
    )

    assert restored.content == "# Original"
    assert drive.content[note.drive_file_id] == b"# Original"


@pytest.mark.anyio
async def test_note_revert_rejects_a_stale_drive_version(db_session: AsyncSession) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Plan.md", content="# Original"
    )
    await service.update_note(
        db_session, user=user, workspace=workspace, note_id=note.id, content="# Changed"
    )
    revisions = await service.list_note_revisions(
        db_session, user=user, workspace=workspace, note_id=note.id
    )
    await service.update_note(
        db_session, user=user, workspace=workspace, note_id=note.id, content="# Newer"
    )

    with pytest.raises(WorkspaceConflictError):
        await service.revert_note_revision(
            db_session,
            user=user,
            workspace=workspace,
            note_id=note.id,
            revision_id=revisions[0].id,
            expected_revision_id=revisions[0].expected_revision_id or "",
        )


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
async def test_folder_and_global_notes_record_their_update_scope(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    db_session.add(
        WorkspaceMember(workspace_id=workspace.id, user_id=user.id, role="editor")
    )
    await db_session.commit()
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    folder = await service.create_folder(
        db_session, user=user, workspace=workspace, name="Project"
    )
    folder_note = await service.create_note(
        db_session,
        user=user,
        workspace=workspace,
        name="Project.md",
        content="Folder knowledge",
        parent_id=folder.id,
    )
    global_note = await service.create_note(
        db_session,
        user=user,
        workspace=workspace,
        name="Standards.md",
        content="Global knowledge",
        knowledge_scope="global",
    )

    assert folder_note.knowledge_scope == "folder"
    assert folder_note.scope_folder_id == folder.id
    assert global_note.knowledge_scope == "global"
    assert global_note.scope_folder_id != folder.id
    moved = await service.update_note(
        db_session,
        user=user,
        workspace=workspace,
        note_id=folder_note.id,
        parent_id=global_note.scope_folder_id,
    )
    assert moved.knowledge_scope == "global"
    assert moved.scope_folder_id == global_note.scope_folder_id


@pytest.mark.anyio
async def test_manual_sync_registers_drive_content(db_session: AsyncSession) -> None:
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
    await drive.create_file(
        "drive-token",
        parent_id="root",
        name="Source.pdf",
        mime_type="application/pdf",
        content=b"PDF",
    )
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )

    result = await service.sync(db_session, user=user, workspace=workspace)

    assert result.notes_added == 1
    assert result.attachments_added == 1
    assert result.items_seen == 3
    imported_note = await db_session.scalar(
        select(Note).where(Note.drive_file_id != "root")
    )
    assert imported_note is not None
    assert imported_note.is_app_created is False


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
async def test_drive_notification_triggers_reconciliation_once(db_session: AsyncSession) -> None:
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
    assert await service.handle_drive_change_notification(
        db_session,
        channel_id="channel-1",
        channel_token="notification-token",
        resource_id="resource-1",
        message_number="2",
    )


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
