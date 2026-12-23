from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.db.models import (
    AiConversation,
    AiRun,
    ApprovalRequest,
    Attachment,
    Base,
    DriveRoot,
    Note,
    NoteConversationLink,
    User,
    Workspace,
    WorkspaceItemConversationLink,
    WorkspaceMember,
)
from ai_notes.services.conversation_store import TRANSIENT_FILE_MARKER
from ai_notes.conversation_cleanup_worker import ConversationCleanupWorker


@pytest.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine(
        "sqlite+aiosqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


async def _candidate(
    session: AsyncSession,
    *,
    approval_status: str | None = None,
    pending_transcript: list[dict[str, str]] | None = None,
):
    user = User(google_subject="cleanup-user", email=" Person@Example.test ")
    workspace = Workspace(name="Cleanup workspace")
    session.add_all([user, workspace])
    await session.flush()
    session.add_all([
        WorkspaceMember(workspace_id=workspace.id, user_id=user.id, role="owner"),
        DriveRoot(workspace_id=workspace.id, drive_file_id="root"),
    ])
    conversation = AiConversation(
        workspace_id=workspace.id,
        created_by_user_id=user.id,
        updated_at=datetime.now(UTC) - timedelta(days=3),
        pending_transcript=pending_transcript,
    )
    session.add(conversation)
    await session.flush()
    if approval_status is not None:
        run = AiRun(
            workspace_id=workspace.id,
            conversation_id=conversation.id,
            requested_by_user_id=user.id,
            operation="create_note",
            status="completed",
        )
        session.add(run)
        await session.flush()
        session.add(ApprovalRequest(
            workspace_id=workspace.id,
            ai_run_id=run.id,
            requested_by_user_id=user.id,
            status=approval_status,
            operation="create_note",
            target_type="workspace",
            target_id=workspace.id,
            proposal={},
        ))
        await session.flush()
    await session.commit()
    return user, workspace, conversation


def _drive_item(conversation_id: str, *, marker: str = TRANSIENT_FILE_MARKER):
    return SimpleNamespace(
        id="transcript-file",
        app_properties={"ai_notes_type": marker, "conversation_id": conversation_id},
        trashed=False,
        modified_at=datetime.now(UTC) - timedelta(days=3),
    )


class _Gateway:
    def __init__(self, items):
        self.items = items
        self.trashed: list[tuple[str, bool]] = []

    async def list_children(self, *_args, **_kwargs):
        if isinstance(self.items, Exception):
            error, self.items = self.items, []
            raise error
        return self.items

    async def update_metadata(self, _token, file_id, *, trashed):
        self.trashed.append((file_id, trashed))


class _Onboarding:
    def __init__(self, gateway):
        self.drive_gateway = gateway

    async def get_drive_access_token(self, _session, *, user):
        return "test-token"


def _worker(db_session: AsyncSession, gateway: _Gateway) -> ConversationCleanupWorker:
    return ConversationCleanupWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=_Onboarding(gateway),  # type: ignore[arg-type]
        interval_seconds=60,
        grace_hours=24,
        batch_size=20,
    )


@pytest.mark.anyio
async def test_trashes_old_conversation_with_only_rejected_approval(db_session: AsyncSession) -> None:
    _, _, conversation = await _candidate(db_session, approval_status="rejected")
    gateway = _Gateway([_drive_item(conversation.id)])

    count = await _worker(db_session, gateway).run_once()

    assert count == 1
    assert gateway.trashed == [("transcript-file", True)]


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["pending", "recovery_required", "approved"])
async def test_preserves_conversation_with_unsettled_or_recoverable_approval(
    db_session: AsyncSession, status: str
) -> None:
    _, _, conversation = await _candidate(db_session, approval_status=status)
    gateway = _Gateway([_drive_item(conversation.id)])

    count = await _worker(db_session, gateway).run_once()

    assert count == 0
    assert gateway.trashed == []


@pytest.mark.anyio
@pytest.mark.parametrize("link_kind", ["note", "workspace_item"])
async def test_preserves_conversation_with_durable_link(
    db_session: AsyncSession, link_kind: str
) -> None:
    user, workspace, conversation = await _candidate(
        db_session,
        approval_status="rejected",
        pending_transcript=[{"role": "user", "content": "linked transcript"}],
    )
    if link_kind == "note":
        note = Note(workspace_id=workspace.id, drive_file_id="note", created_by_user_id=user.id)
        db_session.add(note)
        await db_session.flush()
        db_session.add(NoteConversationLink(note_id=note.id, conversation_id=conversation.id))
    else:
        attachment = Attachment(
            workspace_id=workspace.id, drive_file_id="attachment", created_by_user_id=user.id
        )
        db_session.add(attachment)
        await db_session.flush()
        db_session.add(WorkspaceItemConversationLink(
            id="link", attachment_id=attachment.id, conversation_id=conversation.id
        ))
    await db_session.flush()
    await db_session.commit()
    gateway = _Gateway([_drive_item(conversation.id)])

    assert await _worker(db_session, gateway).run_once() == 0
    await db_session.refresh(conversation)
    assert conversation.pending_transcript == [{"role": "user", "content": "linked transcript"}]
    assert gateway.trashed == []


@pytest.mark.anyio
async def test_preserves_ordinary_conversation_without_approval(db_session: AsyncSession) -> None:
    _, _, conversation = await _candidate(db_session)
    gateway = _Gateway([_drive_item(conversation.id)])

    assert await _worker(db_session, gateway).run_once() == 0
    assert gateway.trashed == []


@pytest.mark.anyio
async def test_preserves_conversation_while_another_run_is_active(
    db_session: AsyncSession,
) -> None:
    user, workspace, conversation = await _candidate(
        db_session,
        approval_status="rejected",
        pending_transcript=[{"role": "user", "content": "active run transcript"}],
    )
    db_session.add(AiRun(
        workspace_id=workspace.id, conversation_id=conversation.id,
        requested_by_user_id=user.id, operation="update_note", status="running",
    ))
    await db_session.commit()
    gateway = _Gateway([_drive_item(conversation.id)])

    assert await _worker(db_session, gateway).run_once() == 0
    await db_session.refresh(conversation)
    assert conversation.pending_transcript == [
        {"role": "user", "content": "active run transcript"}
    ]
    assert gateway.trashed == []


@pytest.mark.anyio
async def test_trashes_only_matching_untrashed_marked_file(db_session: AsyncSession) -> None:
    _, _, conversation = await _candidate(db_session, approval_status="rejected")
    gateway = _Gateway([
        _drive_item("another-conversation"),
        _drive_item(conversation.id, marker="ordinary-file"),
        SimpleNamespace(**{**_drive_item(conversation.id).__dict__, "trashed": True}),
        _drive_item(conversation.id),
    ])

    assert await _worker(db_session, gateway).run_once() == 1
    assert gateway.trashed == [("transcript-file", True)]


@pytest.mark.anyio
async def test_drive_failure_is_swallowed_and_next_run_retries(db_session: AsyncSession) -> None:
    _, _, conversation = await _candidate(db_session, approval_status="rejected")
    gateway = _Gateway(RuntimeError("temporary Drive outage"))
    worker = _worker(db_session, gateway)

    assert await worker.run_once() == 0
    gateway.items = [_drive_item(conversation.id)]
    assert await worker.run_once() == 1
    assert gateway.trashed == [("transcript-file", True)]


@pytest.mark.anyio
async def test_preserves_recent_drive_file_and_logs_reason(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    _, _, conversation = await _candidate(db_session, approval_status="rejected")
    item = SimpleNamespace(**{
        **_drive_item(conversation.id).__dict__,
        "modified_at": datetime.now(UTC),
    })
    gateway = _Gateway([item])

    assert await _worker(db_session, gateway).run_once() == 0
    assert gateway.trashed == []
    assert "reason=file_recent" in caplog.text


@pytest.mark.anyio
async def test_missing_drive_file_logs_reason(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    await _candidate(db_session, approval_status="rejected")
    gateway = _Gateway([])

    assert await _worker(db_session, gateway).run_once() == 0
    assert "reason=file_missing" in caplog.text


@pytest.mark.anyio
async def test_clears_and_retires_old_rejected_transcript_without_drive_file(
    db_session: AsyncSession,
) -> None:
    _, _, conversation = await _candidate(
        db_session,
        approval_status="rejected",
        pending_transcript=[{"role": "user", "content": "private transcript"}],
    )
    gateway = _Gateway([])

    count = await _worker(db_session, gateway).run_once()

    await db_session.refresh(conversation)
    assert count == 1
    assert conversation.pending_transcript is None
    assert conversation.deleted_at is not None
    assert gateway.trashed == []


@pytest.mark.anyio
async def test_clears_pending_transcript_and_preserves_legacy_drive_cleanup(
    db_session: AsyncSession,
) -> None:
    _, _, conversation = await _candidate(
        db_session,
        approval_status="rejected",
        pending_transcript=[{"role": "assistant", "content": "draft"}],
    )
    gateway = _Gateway([_drive_item(conversation.id)])

    count = await _worker(db_session, gateway).run_once()

    await db_session.refresh(conversation)
    assert count == 1
    assert conversation.pending_transcript is None
    assert conversation.deleted_at is not None
    assert gateway.trashed == [("transcript-file", True)]


@pytest.mark.anyio
async def test_drive_failure_after_db_cleanup_keeps_legacy_file_eligible_for_retry(
    db_session: AsyncSession,
) -> None:
    _, _, conversation = await _candidate(
        db_session,
        approval_status="rejected",
        pending_transcript=[{"role": "user", "content": "expired"}],
    )
    old_updated_at = conversation.updated_at
    gateway = _Gateway(RuntimeError("temporary Drive outage"))
    worker = _worker(db_session, gateway)

    assert await worker.run_once() == 1
    await db_session.refresh(conversation)
    assert conversation.pending_transcript is None
    refreshed_updated_at = conversation.updated_at
    if refreshed_updated_at.tzinfo is None:
        refreshed_updated_at = refreshed_updated_at.replace(tzinfo=UTC)
    assert refreshed_updated_at == old_updated_at

    gateway.items = [_drive_item(conversation.id)]
    assert await worker.run_once() == 1
    assert gateway.trashed == [("transcript-file", True)]


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["pending", "approved", "recovery_required"])
async def test_preserves_pending_transcript_for_unsettled_or_approved_work(
    db_session: AsyncSession, status: str
) -> None:
    _, _, conversation = await _candidate(
        db_session,
        approval_status=status,
        pending_transcript=[{"role": "user", "content": "keep"}],
    )
    gateway = _Gateway([])

    assert await _worker(db_session, gateway).run_once() == 0
    await db_session.refresh(conversation)
    assert conversation.pending_transcript == [{"role": "user", "content": "keep"}]


@pytest.mark.anyio
async def test_preserves_recent_pending_transcript(db_session: AsyncSession) -> None:
    _, _, conversation = await _candidate(
        db_session,
        approval_status="rejected",
        pending_transcript=[{"role": "user", "content": "recent"}],
    )
    conversation.updated_at = datetime.now(UTC)
    await db_session.commit()
    gateway = _Gateway([])

    assert await _worker(db_session, gateway).run_once() == 0
    await db_session.refresh(conversation)
    assert conversation.pending_transcript == [{"role": "user", "content": "recent"}]


@pytest.mark.anyio
async def test_processes_next_candidate_after_previous_candidate_rolls_back(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    user, workspace, first = await _candidate(db_session, approval_status="rejected")
    second = AiConversation(
        workspace_id=workspace.id,
        created_by_user_id=user.id,
        updated_at=datetime.now(UTC) - timedelta(days=2),
    )
    db_session.add(second)
    await db_session.flush()
    run = AiRun(
        workspace_id=workspace.id,
        conversation_id=second.id,
        requested_by_user_id=user.id,
        operation="create_note",
        status="completed",
    )
    db_session.add(run)
    await db_session.flush()
    db_session.add(ApprovalRequest(
        workspace_id=workspace.id,
        ai_run_id=run.id,
        requested_by_user_id=user.id,
        status="rejected",
        operation="create_note",
        target_type="workspace",
        target_id=workspace.id,
        proposal={},
    ))
    await db_session.commit()
    gateway = _Gateway([_drive_item(second.id)])

    assert await _worker(db_session, gateway).run_once() == 1
    assert gateway.trashed == [("transcript-file", True)]
    assert f"conversation_id={first.id} reason=file_missing" in caplog.text
