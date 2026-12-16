from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.core.security import TokenCipher
from ai_notes.db.models import ApprovalRequest, Base, McpAddSession, User, Workspace
from ai_notes.mcp_expiry_worker import McpExpiryWorker
from ai_notes.services.assistant import AssistantConflictError, AssistantService
from ai_notes.services.mcp_add_sessions import (
    McpAddSessionService,
    McpSessionExpiredError,
    SelectedContent,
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


async def _context(session: AsyncSession) -> tuple[User, Workspace]:
    user = User(google_subject="expiry-user", email="Person@Example.test")
    workspace = Workspace(name="Expiry Workspace")
    session.add_all([user, workspace])
    await session.flush()
    return user, workspace


def _expired_session(user: User, workspace: Workspace) -> McpAddSession:
    return McpAddSession(
        workspace_id=workspace.id,
        requested_by_user_id=user.id,
        status="active",
        encrypted_selected_content="encrypted-content",
        content_digest="digest",
        idempotency_key_hash="idempotency-hash",
        item_count=1,
        character_count=12,
        browser_state_hash="browser-state-hash",
        confirmation_token_hash="confirmation-hash",
        confirmation_request_hash="confirmation-request-hash",
        expires_at=datetime.now(UTC) - timedelta(seconds=1),
    )


def _pending_create(session_record: McpAddSession, user: User, workspace: Workspace) -> ApprovalRequest:
    return ApprovalRequest(
        workspace_id=workspace.id,
        requested_by_user_id=user.id,
        mcp_add_session_id=session_record.id,
        operation="create_note",
        target_type="workspace",
        target_id=workspace.id,
        proposal={
            "operation": "create_note",
            "target_id": None,
            "name": "Expired draft.md",
            "content": "Must not be written",
            "tag_ids": [],
            "preview": "",
            "reason": "",
            "source_refs": [],
        },
    )


@pytest.mark.anyio
async def test_listing_expired_mcp_draft_rejects_pending_approval_and_clears_session(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _context(db_session)
    mcp_session = _expired_session(user, workspace)
    db_session.add(mcp_session)
    await db_session.flush()
    approval = _pending_create(mcp_session, user, workspace)
    db_session.add(approval)
    await db_session.flush()
    service = AssistantService(workspace_service=SimpleNamespace(), provider=SimpleNamespace())  # type: ignore[arg-type]

    listed = await service.list_approvals(db_session, workspace=workspace, user=user)

    assert [value.id for value in listed] == [approval.id]
    assert listed[0].status == "rejected"
    assert mcp_session.status == "expired"
    assert mcp_session.encrypted_selected_content is None
    assert mcp_session.confirmation_token_hash is None


@pytest.mark.anyio
async def test_listing_approvals_excludes_only_executed_records(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _context(db_session)
    mcp_session = _expired_session(user, workspace)
    mcp_session.expires_at = datetime.now(UTC) + timedelta(minutes=5)
    db_session.add(mcp_session)
    await db_session.flush()
    statuses = ("pending", "rejected", "failed", "recovery_required", "executing", "executed")
    approvals = []
    for status in statuses:
        approval = _pending_create(mcp_session, user, workspace)
        approval.status = status
        db_session.add(approval)
        approvals.append(approval)
    await db_session.flush()
    service = AssistantService(workspace_service=SimpleNamespace(), provider=SimpleNamespace())  # type: ignore[arg-type]

    listed = await service.list_approvals(db_session, workspace=workspace, user=user)

    assert {value.status for value in listed} == {
        "pending",
        "rejected",
        "failed",
        "recovery_required",
        "executing",
    }
    assert {value.id for value in listed} == {
        approval.id for approval in approvals if approval.status != "executed"
    }


@pytest.mark.anyio
async def test_direct_group_decision_cannot_approve_expired_mcp_draft(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _context(db_session)
    mcp_session = _expired_session(user, workspace)
    db_session.add(mcp_session)
    await db_session.flush()
    approval = _pending_create(mcp_session, user, workspace)
    db_session.add(approval)
    await db_session.flush()
    workspace_service = SimpleNamespace(executed=[])
    service = AssistantService(
        workspace_service=workspace_service, provider=SimpleNamespace()  # type: ignore[arg-type]
    )

    with pytest.raises(AssistantConflictError):
        await service.decide_approval_group(
            db_session,
            user=user,
            workspace=workspace,
            reviewed_approval_ids=[approval.id],
            selected_approval_ids=[approval.id],
        )

    assert approval.status == "rejected"
    assert mcp_session.status == "expired"
    assert workspace_service.executed == []


@pytest.mark.anyio
async def test_mcp_session_is_expired_at_exact_deadline_and_confirmation_is_denied(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _context(db_session)
    lifetime = timedelta(minutes=30)
    now = datetime.now(UTC)
    service = McpAddSessionService(
        cipher=TokenCipher(Fernet.generate_key().decode()), lifetime=lifetime
    )
    created = await service.create(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=[
            # Keep the test at the owner/session boundary; no proposal generation is involved.
            SelectedContent("Draft", "Content", "user", "host_conversation")
        ],
        idempotency_key="deadline",
        now=now,
    )
    token = await service.mint_confirmation(
        db_session,
        workspace=workspace,
        user=user,
        session_id=created.session.id,
        approval_ids=["approval-1"],
    )
    assert token
    deadline = created.session.expires_at
    assert deadline == now + lifetime
    assert await service.expire_due(db_session, now=deadline) == 1

    with pytest.raises(McpSessionExpiredError, match="mcp_session_expired"):
        await service.review_record(
            db_session,
            workspace=workspace,
            user=user,
            browser_state=created.browser_state or "",
        )
    with pytest.raises(McpSessionExpiredError, match="mcp_session_expired"):
        await service.consume_confirmation(
            db_session,
            workspace=workspace,
            user=user,
            session_id=created.session.id,
            approval_ids=["approval-1"],
            token=token,
        )


@pytest.mark.anyio
async def test_expiry_worker_commits_rejection_and_session_cleanup(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _context(db_session)
    mcp_session = _expired_session(user, workspace)
    db_session.add(mcp_session)
    await db_session.flush()
    approval = _pending_create(mcp_session, user, workspace)
    db_session.add(approval)
    await db_session.commit()
    worker = McpExpiryWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        interval_seconds=60,
    )

    assert await worker.run_once() == 1

    await db_session.refresh(mcp_session)
    await db_session.refresh(approval)
    assert mcp_session.status == "expired"
    assert mcp_session.encrypted_selected_content is None
    assert mcp_session.confirmation_token_hash is None
    assert approval.status == "rejected"


@pytest.mark.anyio
async def test_expiry_worker_leaves_unexpired_session_and_approval_untouched(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _context(db_session)
    mcp_session = _expired_session(user, workspace)
    unexpired_session = McpAddSession(
        workspace_id=workspace.id,
        requested_by_user_id=user.id,
        status="active",
        encrypted_selected_content="still-encrypted",
        content_digest="future-digest",
        idempotency_key_hash="future-idempotency",
        item_count=1,
        character_count=12,
        browser_state_hash="future-browser-state",
        confirmation_token_hash="future-confirmation-token",
        confirmation_request_hash="future-confirmation-request",
        expires_at=datetime.now(UTC) + timedelta(hours=1),
    )
    db_session.add_all((mcp_session, unexpired_session))
    await db_session.flush()
    expired_approval = _pending_create(mcp_session, user, workspace)
    unexpired_approval = _pending_create(unexpired_session, user, workspace)
    db_session.add_all((expired_approval, unexpired_approval))
    await db_session.commit()
    worker = McpExpiryWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        interval_seconds=60,
    )

    assert await worker.run_once() == 1

    await db_session.refresh(unexpired_session)
    await db_session.refresh(unexpired_approval)
    assert unexpired_session.status == "active"
    assert unexpired_session.encrypted_selected_content == "still-encrypted"
    assert unexpired_session.confirmation_token_hash == "future-confirmation-token"
    assert unexpired_approval.status == "pending"
