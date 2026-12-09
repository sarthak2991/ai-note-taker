"""Bearer APIs and capability-backed HTML review for MCP Add-to-Notes proposals."""
# ruff: noqa: E501

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
from datetime import datetime
from urllib.parse import urlsplit

from fastapi import APIRouter, Header, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from ai_notes.api.dependencies import CurrentAuth, DatabaseSession, get_assistant_service
from ai_notes.core.config import get_settings
from ai_notes.core.security import TokenCipher
from ai_notes.db.models import ApprovalRequest, McpAddSession, User, Workspace
from ai_notes.services.add_to_notes import AddToNotesService
from ai_notes.services.assistant import AssistantConflictError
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


class BrowserEdit(BaseModel):
    approval_id: str
    content: str | None = Field(default=None, max_length=100_000)
    name: str | None = Field(default=None, max_length=255)


class BrowserConfirmationRequest(BaseModel):
    reviewed_approval_ids: list[str] = Field(min_length=1, max_length=100)
    selected_approval_ids: list[str] = Field(min_length=1, max_length=100)
    edits: list[BrowserEdit] = Field(default_factory=list, max_length=100)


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


def _require_browser_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    canonical = urlsplit(get_settings().mcp_canonical_url or "")
    expected = f"{canonical.scheme}://{canonical.netloc}"
    if not origin or origin != expected:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Review origin denied.")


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


async def _browser_review(
    session: DatabaseSession, browser_state: str,
) -> tuple[McpAddSession, Workspace, User, list[ApprovalRequest]]:
    try:
        record, workspace, user = await _sessions().browser_record(
            session, browser_state=browser_state
        )
    except McpSessionError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Review is unavailable.") from error
    approvals = list(
        await session.scalars(
            select(ApprovalRequest)
            .where(
                ApprovalRequest.workspace_id == workspace.id,
                ApprovalRequest.requested_by_user_id == user.id,
                ApprovalRequest.mcp_add_session_id == record.id,
            )
            .order_by(ApprovalRequest.created_at.asc(), ApprovalRequest.id.asc())
        )
    )
    return record, workspace, user, approvals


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


@router.get("/reviews/{browser_state}/page", response_class=HTMLResponse)
async def get_browser_review_page(
    browser_state: str, request: Request, session: DatabaseSession,
) -> HTMLResponse:
    """Serve a functional review page authorized by the session's random capability."""
    _, _, _, _ = await _browser_review(session, browser_state)
    nonce = secrets.token_urlsafe(18)
    base_path = request.url.path.removesuffix("/page")
    base_json = json.dumps(base_path)
    body = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>AI Notes proposal review</title>
<style nonce="{nonce}">body{{font:15px system-ui;max-width:780px;margin:24px auto;padding:0 16px;color:#172033}}article{{border:1px solid #d8dee9;border-radius:10px;padding:14px;margin:12px 0}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f8fa;padding:10px;border-radius:6px}}label{{display:block;margin:8px 0}}textarea,input[type=text]{{box-sizing:border-box;width:100%;padding:8px;border:1px solid #b8c2d1;border-radius:6px}}textarea{{min-height:150px}}button{{padding:10px 14px;border:0;border-radius:6px;background:#172033;color:white;font-weight:700}}button:disabled{{opacity:.5}}#status{{white-space:pre-wrap}}</style>
<main><h1>Review note proposals</h1><p id="status" aria-live="polite">Loading proposals…</p><section id="proposals"></section><button id="confirm" disabled>Confirm selected</button></main>
<script nonce="{nonce}">
const base={base_json}, statusNode=document.querySelector('#status'), list=document.querySelector('#proposals'), button=document.querySelector('#confirm');
let csrf='';
function updateButton(){{button.disabled=!list.querySelector('input[type=checkbox]:checked');}}
function render(data){{csrf=data.csrf_token;const pending=data.approvals.filter(item=>item.status==='pending');list.replaceChildren(...pending.map(item=>{{const proposal=item.edited_proposal||item.proposal||{{}}, article=document.createElement('article'), label=document.createElement('label'), check=document.createElement('input'), title=document.createElement('strong'), name=document.createElement('input'), content=document.createElement('textarea'), preview=document.createElement('pre');check.type='checkbox';check.value=item.id;check.addEventListener('change',updateButton);title.textContent=' Select proposal';label.append(check,title);name.type='text';name.dataset.operation=proposal.operation||'';name.value=typeof proposal.name==='string'?proposal.name:'';name.setAttribute('aria-label','Proposed note name');content.value=typeof proposal.content==='string'?proposal.content:(proposal.patches&&proposal.patches[0]&&proposal.patches[0].content)||'';content.setAttribute('aria-label','Proposed content');preview.textContent=typeof proposal.preview==='string'?proposal.preview:'Review this proposal.';article.append(label,preview,name,content);return article;}}));statusNode.textContent=pending.length?'Select and review proposals. Unchecked proposals will be rejected when you confirm.':'There are no pending proposals to review.';updateButton();}}
async function load(){{try{{const response=await fetch(base+'/page-data',{{cache:'no-store'}});if(!response.ok)throw new Error(response.status===404?'This review link has expired or is unavailable.':'Could not load proposals.');render(await response.json());}}catch(error){{statusNode.textContent=error.message;}}}}
button.addEventListener('click',async()=>{{const cards=[...list.querySelectorAll('article')],reviewed=[...list.querySelectorAll('input[type=checkbox]')].map(node=>node.value),selected=[...list.querySelectorAll('input[type=checkbox]:checked')].map(node=>node.value),edits=[];for(const card of cards){{const check=card.querySelector('input[type=checkbox]'),name=card.querySelector('input[type=text]');if(check.checked)edits.push({{approval_id:check.value,name:name.dataset.operation==='create_note'?name.value:null,content:card.querySelector('textarea').value}});}}if(!selected.length||!confirm('Approve '+selected.length+' selected change(s)? '+(reviewed.length-selected.length)+' unchecked change(s) will be rejected. Continue?'))return;button.disabled=true;statusNode.textContent='Applying reviewed selection…';try{{const response=await fetch(base+'/page/confirm',{{method:'POST',headers:{{'Content-Type':'application/json','X-MCP-Review-CSRF':csrf}},body:JSON.stringify({{reviewed_approval_ids:reviewed,selected_approval_ids:selected,edits}})}});const result=await response.json();if(!response.ok)throw new Error(result.detail||'Review action failed.');statusNode.textContent=result.status==='completed'?'Decision completed.':(result.error||'Decision needs attention.');await load();}}catch(error){{statusNode.textContent=error.message;button.disabled=false;}}}});
load();
</script></main></html>'''
    response = HTMLResponse(body)
    _secure_response(response)
    response.headers["Content-Security-Policy"] = (
        f"default-src 'none'; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    )
    return response


@router.get("/reviews/{browser_state}/page-data")
async def get_browser_review_data(browser_state: str, response: Response, session: DatabaseSession) -> dict[str, object]:
    record, _, user, approvals = await _browser_review(session, browser_state)
    _secure_response(response)
    return {
        "session_id": record.id,
        "status": record.status,
        "expires_at": record.expires_at,
        "approvals": [ReviewApproval.model_validate(value, from_attributes=True).model_dump(mode="json") for value in approvals],
        "csrf_token": _csrf_token(browser_state, user.id),
        "execution_available": False,
    }


@router.post("/reviews/{browser_state}/page/confirm")
async def confirm_browser_review(
    browser_state: str, payload: BrowserConfirmationRequest, request: Request,
    response: Response, session: DatabaseSession,
    x_mcp_review_csrf: str | None = Header(default=None),
) -> JSONResponse:
    _require_browser_origin(request)
    record, workspace, user, approvals = await _browser_review(session, browser_state)
    _require_csrf(browser_state, user.id, x_mcp_review_csrf)
    visible = {approval.id for approval in approvals if approval.status == "pending"}
    reviewed = payload.reviewed_approval_ids
    selected = payload.selected_approval_ids
    if len(set(reviewed)) != len(reviewed) or set(reviewed) != visible or len(set(selected)) != len(selected) or not set(selected) <= visible:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Approval is unavailable.")
    edits_by_id = {edit.approval_id: edit for edit in payload.edits}
    if len(edits_by_id) != len(payload.edits) or set(edits_by_id) - set(selected):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Proposal edit is unavailable.")
    try:
        assistant = get_assistant_service()
        for approval_id, edit in edits_by_id.items():
            await assistant.edit_approval_proposal(
                session, user=user, workspace=workspace, approval_id=approval_id,
                content=edit.content, name=edit.name,
            )
        sessions = _sessions()
        token = await sessions.mint_confirmation(
            session, workspace=workspace, user=user, session_id=record.id,
            reviewed_approval_ids=reviewed, selected_approval_ids=selected,
        )
        replay = await sessions.consume_confirmation(
            session, workspace=workspace, user=user, session_id=record.id,
            reviewed_approval_ids=reviewed, selected_approval_ids=selected, token=token,
        )
        if replay is not None:
            result = replay
        else:
            values = await assistant.decide_approval_group(
                session, user=user, workspace=workspace,
                reviewed_approval_ids=reviewed, selected_approval_ids=selected,
            )
            result = {
                "status": "completed",
                "results": [{"approval_id": item.id, "status": item.status} for item in values],
            }
            await sessions.store_confirmation_result(
                session, workspace=workspace, user=user, session_id=record.id,
                reviewed_approval_ids=reviewed, selected_approval_ids=selected,
                token=token, result=result,
            )
        await session.commit()
    except (McpSessionError, ValueError, AssistantConflictError) as error:
        await session.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="The review could not be applied. Reload and review again.") from error
    logger.info(
        "MCP browser review confirmed household_id=%s actor_email=%s session_id=%s",
        workspace.id, user.email.strip().casefold(), record.id,
    )
    _secure_response(response)
    return JSONResponse(result)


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
