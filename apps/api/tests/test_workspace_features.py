from collections.abc import AsyncIterator
from datetime import UTC, datetime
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
    Note,
    NoteTag,
    NoteTopic,
    NoteVersion,
    User,
    Workspace,
)
from ai_notes.integrations.google_drive import (
    FOLDER_MIME_TYPE,
    GOOGLE_DOCUMENT_MIME_TYPE,
    DriveItem,
)
from ai_notes.services.workspace import WorkspaceService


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
        return item

    async def get_google_document_markdown(self, _: str, file_id: str) -> str:
        return self.content[file_id].decode("utf-8")

    async def update_google_document(self, _: str, file_id: str, *, content: str) -> DriveItem:
        self.counter += 1
        current = self.items[file_id]
        item = self._item(file_id, current.name, GOOGLE_DOCUMENT_MIME_TYPE, current.parent_ids)
        self.items[file_id] = item
        self.content[file_id] = content.encode("utf-8")
        return item

    async def get_item(self, _: str, file_id: str) -> DriveItem:
        return self.items[file_id]

    async def download(self, _: str, file_id: str) -> bytes:
        return self.content[file_id]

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
    assert {job.status for job in note_jobs} == {"indexed"}
    assert await db_session.scalar(
        select(Attachment).where(Attachment.drive_file_id == uploaded.id)
    )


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
    assert {job.status for job in attachment_jobs} == {"indexed"}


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
    assert refreshed_note.extraction_status == "indexed"
    assert refreshed_attachment.extraction_status == "indexed"
    assert len(jobs) == 2
    assert {job.attempt_count for job in jobs} == {2}
    jobs[0].status = "failed_retryable"
    jobs[0].error_code = "converter_unavailable"
    await db_session.commit()

    metrics = await service.operation_metrics(db_session, user=user, workspace=workspace)

    assert metrics.total_jobs == 2
    assert metrics.indexed_jobs == 1
    assert metrics.retryable_failures == 1
    assert metrics.total_attempts == 4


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
async def test_organization_and_rule_resolution_are_workspace_scoped(
    db_session: AsyncSession,
) -> None:
    user, workspace = await workspace_context(db_session)
    drive = FakeDrive()
    service = WorkspaceService(
        onboarding=FakeOnboarding(drive),  # type: ignore[arg-type]
        drive_gateway=drive,  # type: ignore[arg-type]
    )
    note = await service.create_note(
        db_session, user=user, workspace=workspace, name="Rules.md", content="Rules"
    )
    parent = await service.create_topic(
        db_session, user=user, workspace=workspace, name="Work"
    )
    child = await service.create_topic(
        db_session,
        user=user,
        workspace=workspace,
        name="Planning",
        parent_topic_id=parent.id,
    )
    tag = await service.create_tag(
        db_session, user=user, workspace=workspace, name="Important"
    )
    await service.set_note_topics(
        db_session,
        user=user,
        workspace=workspace,
        note_id=note.id,
        topic_ids=[child.id],
    )
    await service.set_note_tags(
        db_session,
        user=user,
        workspace=workspace,
        note_id=note.id,
        tag_ids=[tag.id],
    )
    global_rule = await service.create_rule(
        db_session,
        user=user,
        workspace=workspace,
        scope_type="global",
        scope_id=None,
        operation="summarize",
        effect="instruction",
        instruction="Be concise.",
    )
    await service.create_rule(
        db_session,
        user=user,
        workspace=workspace,
        scope_type="topic",
        scope_id=parent.id,
        operation="summarize",
        effect="instruction",
        instruction="Mention deadlines.",
    )
    deny = await service.create_rule(
        db_session,
        user=user,
        workspace=workspace,
        scope_type="note",
        scope_id=note.id,
        operation="summarize",
        effect="deny",
        instruction="Do not summarize.",
    )

    resolved = await service.resolve_rules(
        db_session, workspace=workspace, note_id=note.id, operation="summarize"
    )
    note_topics = list(await db_session.scalars(select(NoteTopic)))
    note_tags = list(await db_session.scalars(select(NoteTag)))

    assert resolved[0].id == deny.id
    assert global_rule.id in [rule.id for rule in resolved]
    assert len(note_topics) == 1
    assert len(note_tags) == 1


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
