import logging
from datetime import UTC, datetime, timedelta

import pytest
from cryptography.fernet import Fernet
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool
from starlette.requests import Request
from starlette.responses import Response

from ai_notes.core.security import TokenCipher
from ai_notes.db.models import Base, McpAddSession, User, Workspace
from ai_notes.services.mcp_add_sessions import (
    McpAddSessionService,
    McpSessionError,
    McpSessionExpiredError,
    McpSessionNotFoundError,
    SelectedContent,
)
from ai_notes.api.routes import mcp_review
from ai_notes.api.routes.mcp_review import (
    BrowserConfirmationRequest,
    confirm_browser_review,
    get_browser_review_page,
)


@pytest.fixture
async def db_session():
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


async def _owner(session: AsyncSession, suffix: str = "one") -> tuple[User, Workspace]:
    user = User(google_subject=f"subject-{suffix}", email=f"{suffix}@example.test")
    workspace = Workspace(name=f"Workspace {suffix}")
    session.add_all([user, workspace])
    await session.flush()
    return user, workspace


def _service() -> McpAddSessionService:
    return McpAddSessionService(cipher=TokenCipher(Fernet.generate_key().decode()))


def _content(*, origin: str = "host_conversation") -> list[SelectedContent]:
    return [SelectedContent("Suggestion", "Private host-selected content", "assistant", origin)]


@pytest.mark.anyio
async def test_session_encrypts_content_and_reuses_owner_idempotency_key(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _owner(db_session)
    service = _service()
    created = await service.create(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=_content(),
        idempotency_key="same-request",
    )
    await db_session.commit()

    assert created.browser_state
    assert created.browser_state not in created.session.encrypted_browser_state
    assert "Private host-selected content" not in created.session.encrypted_selected_content
    repeated = await service.create(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=_content(),
        idempotency_key="same-request",
    )
    assert repeated.reused is True
    assert repeated.session.id == created.session.id
    assert repeated.browser_state == created.browser_state
    assert await service.review_record(
        db_session,
        workspace=workspace,
        user=user,
        browser_state=repeated.browser_state or "",
    ) == created.session
    with pytest.raises(McpSessionNotFoundError):
        await service.browser_record(db_session, browser_state=created.session.id)
    with pytest.raises(McpSessionNotFoundError):
        await service.browser_record(db_session, browser_state="unrelated-browser-capability")
    assert await service.read_content(
        db_session, workspace=workspace, user=user, session_id=created.session.id
    ) == tuple(_content())


@pytest.mark.anyio
async def test_session_rejects_knowledge_origin_limits_and_cross_workspace_reads(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _owner(db_session)
    other_user, other_workspace = await _owner(db_session, "two")
    service = _service()
    with pytest.raises(McpSessionError, match="ask_knowledge_origin_rejected"):
        await service.create(
            db_session,
            workspace=workspace,
            user=user,
            selected_content=_content(origin="ai_notes.ask_knowledge"),
            idempotency_key="rejected",
        )
    with pytest.raises(McpSessionError, match="assistant_answer_origin_rejected"):
        await service.create(
            db_session,
            workspace=workspace,
            user=user,
            selected_content=[
                SelectedContent(
                    "Conversation answer",
                    "Private host-selected content",
                    "assistant",
                    "host_conversation",
                    "answer-1",
                )
            ],
            idempotency_key="answer-id-rejected",
        )
    with pytest.raises(McpSessionError, match="selected_content_item_limit"):
        await service.create(
            db_session,
            workspace=workspace,
            user=user,
            selected_content=_content() * 21,
            idempotency_key="too-many",
        )
    created = await service.create(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=_content(),
        idempotency_key="private",
    )
    with pytest.raises(McpSessionNotFoundError):
        await service.read_content(
            db_session,
            workspace=other_workspace,
            user=other_user,
            session_id=created.session.id,
        )


@pytest.mark.anyio
async def test_session_accepts_large_items_without_aggregate_content_cap(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _owner(db_session)
    service = _service()
    large_item = SelectedContent(
        "Long conversation", "x" * 25_001, "user", "host_conversation"
    )

    created = await service.create(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=[large_item],
        idempotency_key="large-single-item",
    )
    assert await service.read_content(
        db_session, workspace=workspace, user=user, session_id=created.session.id
    ) == (large_item,)

    twenty_items = [SelectedContent("Short", "x", "user", "host_conversation") for _ in range(20)]
    accepted_twenty = await service.create(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=twenty_items,
        idempotency_key="twenty-items",
    )
    assert len(
        await service.read_content(
            db_session,
            workspace=workspace,
            user=user,
            session_id=accepted_twenty.session.id,
        )
    ) == 20

    large_aggregate = [
        SelectedContent("First", "x" * 50_001, "user", "host_conversation"),
        SelectedContent("Second", "y" * 50_001, "assistant", "host_conversation"),
    ]
    accepted_large_aggregate = await service.create(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=large_aggregate,
        idempotency_key="over-aggregate-limit",
    )
    assert await service.read_content(
        db_session,
        workspace=workspace,
        user=user,
        session_id=accepted_large_aggregate.session.id,
    ) == tuple(large_aggregate)


@pytest.mark.anyio
async def test_review_state_is_owner_scoped_and_content_can_be_replaced(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _owner(db_session)
    other_user, other_workspace = await _owner(db_session, "two")
    service = _service()
    created = await service.create(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=_content(),
        idempotency_key="review-state",
    )

    record = await service.review_record(
        db_session,
        workspace=workspace,
        user=user,
        browser_state=created.browser_state or "",
    )
    assert record.id == created.session.id
    with pytest.raises(McpSessionNotFoundError):
        await service.review_record(
            db_session,
            workspace=other_workspace,
            user=other_user,
            browser_state=created.browser_state or "",
        )
    with pytest.raises(McpSessionNotFoundError):
        await service.browser_record(db_session, browser_state=created.session.id)
    replacement = [SelectedContent("Edited", "Reviewed content", "user", "browser_review")]
    await service.replace_content(
        db_session,
        workspace=workspace,
        user=user,
        session_id=record.id,
        selected_content=replacement,
    )
    assert await service.read_content(
        db_session, workspace=workspace, user=user, session_id=record.id
    ) == tuple(replacement)


@pytest.mark.anyio
async def test_confirmation_token_is_single_use_and_bound_to_exact_approvals(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _owner(db_session)
    service = _service()
    created = await service.create(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=_content(),
        idempotency_key="confirm",
    )
    token = await service.mint_confirmation(
        db_session,
        workspace=workspace,
        user=user,
        session_id=created.session.id,
        approval_ids=["b", "a"],
    )
    with pytest.raises(McpSessionError, match="mcp_confirmation_invalid"):
        await service.consume_confirmation(
            db_session, workspace=workspace, user=user, session_id=created.session.id,
            approval_ids=["a"], token=token
        )
    await service.consume_confirmation(
        db_session, workspace=workspace, user=user, session_id=created.session.id,
        approval_ids=["a", "b"], token=token
    )
    with pytest.raises(McpSessionError, match="mcp_confirmation_invalid"):
        await service.consume_confirmation(
            db_session, workspace=workspace, user=user, session_id=created.session.id,
            approval_ids=["a", "b"], token=token
        )


@pytest.mark.anyio
async def test_confirmation_token_binds_reviewed_and_selected_sets(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _owner(db_session)
    service = _service()
    created = await service.create(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=_content(),
        idempotency_key="confirm-group",
    )
    token = await service.mint_confirmation(
        db_session,
        workspace=workspace,
        user=user,
        session_id=created.session.id,
        reviewed_approval_ids=["a", "b"],
        selected_approval_ids=["a"],
    )
    with pytest.raises(McpSessionError, match="mcp_confirmation_invalid"):
        await service.consume_confirmation(
            db_session,
            workspace=workspace,
            user=user,
            session_id=created.session.id,
            reviewed_approval_ids=["a", "b"],
            selected_approval_ids=["b"],
            token=token,
        )
    assert await service.consume_confirmation(
        db_session,
        workspace=workspace,
        user=user,
        session_id=created.session.id,
        reviewed_approval_ids=["b", "a"],
        selected_approval_ids=["a"],
        token=token,
    ) is None


@pytest.mark.anyio
async def test_expiry_removes_encrypted_content_and_confirmation_primitive(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _owner(db_session)
    service = _service()
    now = datetime.now(UTC)
    created = await service.create(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=_content(),
        idempotency_key="expiring",
        now=now,
    )
    created.session.confirmation_token_hash = "not-an-executable-token"
    expired = await service.expire_due(db_session, now=now + timedelta(minutes=31))

    assert expired == 1
    assert created.session.status == "expired"
    assert created.session.encrypted_selected_content is None
    assert created.session.confirmation_token_hash is None
    with pytest.raises(McpSessionExpiredError):
        await service.read_content(
            db_session, workspace=workspace, user=user, session_id=created.session.id
        )
    with pytest.raises(McpSessionExpiredError):
        await service.browser_record(db_session, browser_state=created.browser_state or "")


@pytest.mark.anyio
async def test_browser_capability_serves_html_and_expires(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch,
) -> None:
    user, workspace = await _owner(db_session)
    service = _service()
    monkeypatch.setattr(mcp_review, "_sessions", lambda: service)
    created = await service.create(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=_content(),
        idempotency_key="browser-page",
    )
    request = Request({
        "type": "http",
        "method": "GET",
        "path": f"/api/v1/mcp/reviews/{created.browser_state}/page",
        "headers": [],
        "query_string": b"",
        "server": ("notes.example.test", 443),
        "scheme": "https",
    })

    response = await get_browser_review_page(created.browser_state or "", request, db_session)
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    page = response.body.decode()
    assert "Apply selected changes" in page
    assert "Current section" in page
    assert "Resulting section" in page
    assert "function bodyText(value)" in page
    assert "AINotesProposalMarkdown.renderDOM" in page
    assert "AINotesProposalPresentation.buildSectionComparison" in page
    assert "function buildSectionComparison" in page
    assert "document.createTextNode(node.value)" in page
    assert "innerHTML" not in page
    assert "script-src 'nonce-" in response.headers["content-security-policy"]
    assert ".comparison-label{display:block;margin-bottom:6px" in page
    assert ".comparison-body{font-size:12px;line-height:17px" in page
    assert "__NONCE__" not in page
    assert "__PROPOSAL_PRESENTATION_CORE__" not in page
    assert "script-src 'nonce-" in response.headers["content-security-policy"]
    assert response.headers["cache-control"] == "no-store, private"

    created.session.status = "expired"
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as error:
        await get_browser_review_page(created.browser_state or "", request, db_session)
    assert error.value.status_code == 404


@pytest.mark.anyio
async def test_browser_confirmation_requires_origin_and_csrf(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _owner(db_session)
    created = await _service().create(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=_content(),
        idempotency_key="browser-confirmation-security",
    )
    payload = BrowserConfirmationRequest(
        reviewed_approval_ids=["approval"], selected_approval_ids=["approval"]
    )
    response = Response()
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/mcp/reviews/page/confirm",
            "headers": [(b"origin", b"https://attacker.example")],
            "query_string": b"",
            "server": ("notes.example.test", 443),
            "scheme": "https",
        }
    )
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as origin_error:
        await confirm_browser_review(
            created.browser_state or "", payload, request, response, db_session, None
        )
    assert origin_error.value.status_code == 403

    canonical_request = Request(
        {
            **request.scope,
            "headers": [(b"origin", b"https://notes.example.test")],
        }
    )
    with pytest.raises(HTTPException) as csrf_error:
        await confirm_browser_review(
            created.browser_state or "", payload, canonical_request, response, db_session, None
        )
    assert csrf_error.value.status_code == 403


def test_session_record_has_no_plaintext_content_column() -> None:
    assert "content" not in McpAddSession.__table__.columns
    assert "encrypted_selected_content" in McpAddSession.__table__.columns
    assert "encrypted_browser_state" in McpAddSession.__table__.columns


@pytest.mark.anyio
async def test_session_logs_redact_selected_content_and_secrets(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    user, workspace = await _owner(db_session)
    service = _service()
    selected = [
        SelectedContent(
            "Private label", "Private host-selected content", "assistant", "host_conversation"
        )
    ]
    with caplog.at_level(logging.INFO, logger="ai_notes.services.mcp_add_sessions"):
        created = await service.create(
            db_session,
            workspace=workspace,
            user=user,
            selected_content=selected,
            idempotency_key="private-idempotency-key",
        )

    assert "MCP session storage created" in caplog.text
    assert "workspace_id=" in caplog.text
    assert "actor_email=one@example.test" in caplog.text
    assert "Private host-selected content" not in caplog.text
    assert "Private label" not in caplog.text
    assert "private-idempotency-key" not in caplog.text
    assert created.browser_state not in caplog.text
