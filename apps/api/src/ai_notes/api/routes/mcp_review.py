"""Authenticated, non-writing browser-review APIs for MCP Add-to-Notes proposals."""
# ruff: noqa: E501

from __future__ import annotations

import hashlib
import hmac
import logging
from datetime import datetime
from urllib.parse import urlsplit

from fastapi import APIRouter, Header, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from ai_notes.api.dependencies import CurrentAuth, DatabaseSession, get_assistant_service
from ai_notes.core.config import get_settings
from ai_notes.core.security import TokenCipher
from ai_notes.db.models import ApprovalRequest, McpAddSession
from ai_notes.services.add_to_notes import AddToNotesService
from ai_notes.services.mcp_add_sessions import (
    McpAddSessionService,
    McpSessionError,
    SelectedContent,
)

router = APIRouter(tags=["mcp-review"])
logger = logging.getLogger(__name__)


class ReviewContentItem(BaseModel):
    source_label: str = Field(max_length=255)
    content: str = Field(max_length=20_000)
    role: str = Field(max_length=100)
    origin: str = Field(max_length=255)
    question: str | None = Field(default=None, max_length=20_000)
    answer: str | None = Field(default=None, max_length=20_000)


class ReviewProposalRequest(BaseModel):
    instruction: str | None = Field(default=None, max_length=20_000)
    target_note_ids: list[str] = Field(default_factory=list, max_length=10)


class ReviewContentRequest(BaseModel):
    selected_content: list[ReviewContentItem] = Field(min_length=1, max_length=20)


class ConfirmationRequest(BaseModel):
    reviewed_approval_ids: list[str] | None = Field(default=None, min_length=1, max_length=100)
    selected_approval_ids: list[str] | None = Field(default=None, min_length=1, max_length=100)
    approval_ids: list[str] | None = Field(default=None, min_length=1, max_length=100)


class ProposalEditRequest(BaseModel):
    content: str | None = Field(default=None, max_length=100_000)
    name: str | None = Field(default=None, max_length=255)


class ReviewApproval(BaseModel):
    id: str
    status: str
    target_id: str
    expected_drive_revision_id: str | None
    proposal: dict[str, object]
    edited_proposal: dict[str, object] | None = None
    edited_at: datetime | None = None
    created_at: datetime
    error_code: str | None
    error_message: str | None


class ReviewResponse(BaseModel):
    session_id: str
    status: str
    expires_at: datetime
    selected_content: list[ReviewContentItem]
    approvals: list[ReviewApproval]
    csrf_token: str
    execution_available: bool = False


def _sessions() -> McpAddSessionService:
    key = get_settings().token_encryption_key
    return McpAddSessionService(cipher=TokenCipher(key.get_secret_value() if key else None))


def _csrf_token(browser_state: str, user_id: str) -> str:
    key = get_settings().session_signing_key
    secret = key.get_secret_value().encode() if key else b"mcp-review-unconfigured"
    return hmac.new(secret, f"{browser_state}:{user_id}".encode(), hashlib.sha256).hexdigest()


def _secure_response(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store, private"
    response.headers["Pragma"] = "no-cache"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    )
    response.headers["Referrer-Policy"] = "no-referrer"


def _require_trusted_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if not origin:
        return  # Native clients using an Authorization header do not send Origin.
    canonical = urlsplit(get_settings().mcp_canonical_url or "")
    expected = f"{canonical.scheme}://{canonical.netloc}"
    if origin != expected:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Review origin denied.")


def _require_csrf(browser_state: str, user_id: str, token: str | None) -> None:
    if token is None or not hmac.compare_digest(token, _csrf_token(browser_state, user_id)):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Review CSRF validation failed.")


async def _review(
    session: DatabaseSession, auth: CurrentAuth, browser_state: str
) -> tuple[McpAddSession, list[ApprovalRequest]]:
    try:
        record = await _sessions().review_record(
            session, workspace=auth.workspace, user=auth.user, browser_state=browser_state
        )
    except McpSessionError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Review is unavailable.") from error
    approvals = list(
        await session.scalars(
            select(ApprovalRequest)
            .where(
                ApprovalRequest.workspace_id == auth.workspace.id,
                ApprovalRequest.requested_by_user_id == auth.user.id,
                ApprovalRequest.mcp_add_session_id == record.id,
            )
            .order_by(ApprovalRequest.created_at.desc())
        )
    )
    return record, approvals


async def _response(
    session: DatabaseSession, auth: CurrentAuth, record: McpAddSession,
    approvals: list[ApprovalRequest], browser_state: str,
) -> ReviewResponse:
    selected_content = await _sessions().read_content(
        session, workspace=auth.workspace, user=auth.user, session_id=record.id
    )
    return ReviewResponse(
        session_id=record.id,
        status=record.status,
        expires_at=record.expires_at,
        selected_content=[ReviewContentItem.model_validate(value) for value in selected_content],
        approvals=[ReviewApproval.model_validate(value, from_attributes=True) for value in approvals],
        csrf_token=_csrf_token(browser_state, auth.user.id),
    )


@router.get("/reviews/{browser_state}", response_model=ReviewResponse)
async def get_review(browser_state: str, response: Response, auth: CurrentAuth, session: DatabaseSession) -> ReviewResponse:
    record, approvals = await _review(session, auth, browser_state)
    _secure_response(response)
    return await _response(session, auth, record, approvals, browser_state)


@router.put("/reviews/{browser_state}/content", response_model=ReviewResponse)
async def replace_review_content(
    browser_state: str, payload: ReviewContentRequest, request: Request, response: Response,
    auth: CurrentAuth, session: DatabaseSession, x_mcp_review_csrf: str | None = Header(default=None),
) -> ReviewResponse:
    _require_trusted_origin(request)
    _require_csrf(browser_state, auth.user.id, x_mcp_review_csrf)
    record, approvals = await _review(session, auth, browser_state)
    for approval in approvals:
        if approval.status == "pending":
            approval.status = "rejected"
    await _sessions().replace_content(
        session, workspace=auth.workspace, user=auth.user, session_id=record.id,
        selected_content=[SelectedContent(**item.model_dump()) for item in payload.selected_content],
    )
    await session.commit()
    logger.info("MCP review content replaced workspace_id=%s actor_email=%s", auth.workspace.id, auth.user.email.strip().casefold())
    record, approvals = await _review(session, auth, browser_state)
    _secure_response(response)
    return await _response(session, auth, record, approvals, browser_state)


@router.post("/reviews/{browser_state}/proposals", response_model=ReviewResponse)
async def generate_review_proposals(
    browser_state: str, payload: ReviewProposalRequest, request: Request, response: Response,
    auth: CurrentAuth, session: DatabaseSession, x_mcp_review_csrf: str | None = Header(default=None),
) -> ReviewResponse:
    _require_trusted_origin(request)
    _require_csrf(browser_state, auth.user.id, x_mcp_review_csrf)
    record, _ = await _review(session, auth, browser_state)
    try:
        await AddToNotesService(sessions=_sessions(), assistant=get_assistant_service()).propose(
            session, workspace=auth.workspace, user=auth.user, session_id=record.id,
            instruction=payload.instruction, target_note_ids=payload.target_note_ids,
        )
    except (McpSessionError, ValueError) as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    await session.commit()
    logger.info("MCP review proposals generated workspace_id=%s actor_email=%s", auth.workspace.id, auth.user.email.strip().casefold())
    record, approvals = await _review(session, auth, browser_state)
    _secure_response(response)
    return await _response(session, auth, record, approvals, browser_state)


@router.patch("/reviews/{browser_state}/approvals/{approval_id}/proposal", response_model=ReviewResponse)
async def edit_review_proposal(
    browser_state: str, approval_id: str, payload: ProposalEditRequest, request: Request,
    response: Response, auth: CurrentAuth, session: DatabaseSession,
    x_mcp_review_csrf: str | None = Header(default=None),
) -> ReviewResponse:
    _require_trusted_origin(request)
    _require_csrf(browser_state, auth.user.id, x_mcp_review_csrf)
    record, approvals = await _review(session, auth, browser_state)
    if approval_id not in {approval.id for approval in approvals}:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Approval is unavailable.")
    try:
        await get_assistant_service().edit_approval_proposal(
            session, user=auth.user, workspace=auth.workspace, approval_id=approval_id,
            content=payload.content, name=payload.name,
        )
    except Exception as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    record, approvals = await _review(session, auth, browser_state)
    _secure_response(response)
    return await _response(session, auth, record, approvals, browser_state)


@router.post("/reviews/{browser_state}/cancel", response_model=ReviewResponse)
async def cancel_review(
    browser_state: str, request: Request, response: Response, auth: CurrentAuth, session: DatabaseSession,
    x_mcp_review_csrf: str | None = Header(default=None),
) -> ReviewResponse:
    _require_trusted_origin(request)
    _require_csrf(browser_state, auth.user.id, x_mcp_review_csrf)
    record, approvals = await _review(session, auth, browser_state)
    for approval in approvals:
        if approval.status == "pending":
            approval.status = "rejected"
    record.status = "cancelled"
    record.encrypted_selected_content = None
    await session.commit()
    logger.info("MCP review cancelled workspace_id=%s actor_email=%s", auth.workspace.id, auth.user.email.strip().casefold())
    _secure_response(response)
    return ReviewResponse(
        session_id=record.id, status="cancelled", expires_at=record.expires_at,
        selected_content=[], approvals=[ReviewApproval.model_validate(value, from_attributes=True) for value in approvals],
        csrf_token=_csrf_token(browser_state, auth.user.id),
    )


@router.post("/reviews/{browser_state}/confirmation")
async def mint_confirmation(
    browser_state: str, payload: ConfirmationRequest, request: Request, auth: CurrentAuth,
    session: DatabaseSession, x_mcp_review_csrf: str | None = Header(default=None),
) -> dict[str, str]:
    _require_trusted_origin(request)
    _require_csrf(browser_state, auth.user.id, x_mcp_review_csrf)
    record, approvals = await _review(session, auth, browser_state)
    reviewed_ids = payload.reviewed_approval_ids or payload.approval_ids or []
    selected_ids = payload.selected_approval_ids or payload.approval_ids or []
    visible = {approval.id for approval in approvals if approval.status == "pending"}
    if set(reviewed_ids) != visible or set(selected_ids) - set(reviewed_ids):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Approval is unavailable.")
    try:
        token = await _sessions().mint_confirmation(
            session, workspace=auth.workspace, user=auth.user, session_id=record.id,
            reviewed_approval_ids=reviewed_ids,
            selected_approval_ids=selected_ids,
        )
    except McpSessionError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    await session.commit()
    return {"session_id": record.id, "confirmation_token": token}
