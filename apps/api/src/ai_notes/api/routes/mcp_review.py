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
    section: str | None = Field(default=None, max_length=500)


class BrowserEdit(BaseModel):
    approval_id: str
    content: str | None = Field(default=None, max_length=100_000)
    name: str | None = Field(default=None, max_length=255)
    section: str | None = Field(default=None, max_length=500)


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
    body = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="light"><title>AI Notes proposal review</title>
<style nonce="__NONCE__">
:root{--ink:#172033;--muted:#667085;--line:#d8dee9;--soft:#f6f8fa;--green:#18794e;--green-bg:#e8f5ee;--red:#b42318;--red-bg:#fef0ee;--orange:#a15c07;--orange-bg:#fff4df}
*{box-sizing:border-box}body{font:14px/1.45 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;max-width:780px;margin:28px auto;padding:0 18px;color:var(--ink);background:#fff}
h1{font-size:24px;line-height:1.2;margin:0 0 8px}#status{min-height:22px;color:var(--muted);margin:0 0 16px}#proposals{display:grid;gap:8px}
article{display:grid;grid-template-columns:28px minmax(0,1fr) auto;align-items:start;gap:8px 10px;border:1px solid var(--line);border-radius:10px;padding:10px 12px;background:#fff}
.select{display:flex;align-items:center;gap:7px;min-height:28px;margin:0;cursor:pointer;font-weight:700}.select input{width:17px;height:17px;margin:0;accent-color:var(--ink)}
.proposal{min-width:0}.heading{display:flex;align-items:center;gap:8px;flex-wrap:wrap;min-height:28px}.title{font-size:13px;font-weight:800;overflow-wrap:anywhere}
.pill{display:inline-flex;padding:2px 8px;border-radius:999px;font-size:10px;font-weight:800;text-transform:uppercase;letter-spacing:.04em}.pill.add{color:var(--green);background:var(--green-bg)}.pill.remove{color:var(--red);background:var(--red-bg)}.pill.replace{color:var(--orange);background:var(--orange-bg)}
.helper{color:var(--muted);margin:3px 0 6px;white-space:pre-wrap;overflow-wrap:anywhere}.comparison{display:grid;gap:5px}.change{min-width:0;padding:6px 8px;border-radius:7px;background:var(--soft)}.change.result{background:#f0f7f2}.comparison-label{display:block;margin-bottom:6px;color:var(--muted);font-size:10px;font-weight:800}.comparison-body{font-size:12px;line-height:17px;white-space:pre-wrap;overflow-wrap:anywhere}.comparison-body>*{margin:0 0 3px}.comparison-body ul{padding-left:18px}.comparison-body h1,.comparison-body h2,.comparison-body h3,.comparison-body h4,.comparison-body h5,.comparison-body h6{font-size:inherit;line-height:inherit;margin:0;font-weight:800}
button{border-radius:7px;cursor:pointer;font:inherit;font-weight:700}.edit{align-self:start;border:1px solid var(--line);background:#fff;color:var(--ink);padding:5px 10px;font-size:12px}.edit-panel{grid-column:2/4;display:none;gap:8px;padding-top:4px}.edit-panel.open{display:grid}.edit-panel label{font-size:11px;font-weight:700;color:var(--muted)}textarea,input[type=text]{display:block;width:100%;margin-top:3px;padding:8px;border:1px solid #b8c2d1;border-radius:6px;font:13px/1.4 system-ui,sans-serif;color:var(--ink)}textarea{min-height:110px;resize:vertical}.standalone{grid-column:2/4}
.actions{position:sticky;bottom:0;display:flex;justify-content:flex-end;margin-top:14px;padding:12px 0;background:linear-gradient(transparent,#fff 22%)}#confirm{padding:10px 16px;border:0;background:var(--ink);color:#fff}#confirm:disabled{opacity:.48;cursor:not-allowed}button:focus-visible,input:focus-visible,textarea:focus-visible{outline:3px solid #84adff;outline-offset:2px}
@media(max-width:520px){body{margin:20px auto;padding:0 12px}article{grid-template-columns:24px minmax(0,1fr);gap:6px 8px;padding:9px}.edit{grid-column:2;grid-row:2;justify-self:start}.edit-panel,.standalone{grid-column:2}}
</style>
<main><h1>Review note proposals</h1><p id="status" role="status" aria-live="polite">Loading proposals…</p><section id="proposals" aria-label="Note proposals"></section><div class="actions"><button id="confirm" disabled>Apply selected changes</button></div></main>
<script nonce="__NONCE__">
const base=__BASE__, statusNode=document.querySelector('#status'), list=document.querySelector('#proposals'), button=document.querySelector('#confirm');
let csrf='';
function updateButton(){button.disabled=!list.querySelector('input[type=checkbox]:checked');}
function text(value,fallback=''){return typeof value==='string'?value:fallback;}
function sectionHeadings(value){if(typeof value!=='string')return [];const seen=new Set();for(const match of value.matchAll(/^ {0,3}#[ \t]+(.+?)[ \t]*#*[ \t]*$/gm)){if(match[1].trim())seen.add(match[1].trim());}return [...seen];}
function findSection(content,section){if(typeof content!=='string'||!section)return null;const title=section.trim().replace(/^#+/,'').trim().toLocaleLowerCase();const lines=content.split(/\r?\n/);const start=lines.findIndex(line=>{const heading=line.match(/^ {0,3}#{1,6}[ \t]+(.+?)[ \t]*$/);return heading&&heading[1].trim().toLocaleLowerCase()===title;});if(start<0)return null;let end=lines.findIndex((line,index)=>index>start&&/^#\s/.test(line));if(end<0)end=lines.length;return lines.slice(start,end).join('\n').trimEnd();}
function bodyText(value){const root=document.createElement('div');root.className='comparison-body';const inline=(node,line)=>{const pattern=/(\\*\\*[^*]+\\*\\*|__[^_]+__|`[^`]+`|\\*[^*]+\\*|_[^_]+_)/g;let cursor=0,match;while((match=pattern.exec(line))!==null){if(match.index>cursor)node.append(document.createTextNode(line.slice(cursor,match.index)));const token=match[0],isBold=token.startsWith('**')||token.startsWith('__'),isCode=token.startsWith('`'),element=document.createElement(isCode?'code':isBold?'strong':'em');element.textContent=token.slice(isCode?1:isBold?2:1,isCode? -1:isBold?-2:-1);node.append(element);cursor=pattern.lastIndex;}if(cursor<line.length)node.append(document.createTextNode(line.slice(cursor)));};const lines=value.split(/\\r?\\n/);let listNode=null,codeLines=null;for(const line of lines){if(codeLines){if(/^\\s*```/.test(line)){const pre=document.createElement('pre'),code=document.createElement('code');code.textContent=codeLines.join('\\n');pre.append(code);root.append(pre);codeLines=null;}else codeLines.push(line);continue;}if(/^\\s*```/.test(line)){listNode=null;codeLines=[];continue;}if(!line.trim()){listNode=null;continue;}const heading=line.match(/^ {0,3}(#{1,6})\\s+(.+)$/),bullet=line.match(/^\\s*[-*+]\\s+(.+)$/),numbered=line.match(/^\\s*\\d+[.)]\\s+(.+)$/);let node;if(heading){listNode=null;node=document.createElement('h'+heading[1].length);inline(node,heading[2]);}else if(bullet||numbered){const tag=numbered?'ol':'ul';if(!listNode||listNode.tagName.toLowerCase()!==tag){listNode=document.createElement(tag);root.append(listNode);}node=document.createElement('li');inline(node,(bullet||numbered)[1]);listNode.append(node);continue;}else{listNode=null;node=document.createElement('p');inline(node,line);}root.append(node);}if(codeLines){const pre=document.createElement('pre'),code=document.createElement('code');code.textContent=codeLines.join('\\n');pre.append(code);root.append(pre);}return root;}
function render(data){csrf=data.csrf_token;const pending=data.approvals.filter(item=>item.status==='pending');list.replaceChildren(...pending.map(item=>{const proposal=item.edited_proposal||item.proposal||{},patches=Array.isArray(proposal.patches)?proposal.patches:[],patch=patches[0]||{},operation=text(patch.operation),section=text(patch.section),before=proposal.before&&typeof proposal.before==='object'?proposal.before:{},currentName=text(before.name,item.id),isCreate=text(proposal.operation)=== 'create_note'||text(item.operation)==='create_note',name=text(proposal.name),content=text(proposal.content,text(patch.content));const article=document.createElement('article'),label=document.createElement('label'),check=document.createElement('input'),copy=document.createElement('div'),heading=document.createElement('div'),title=document.createElement('strong');
check.type='checkbox';check.value=item.id;check.setAttribute('aria-label','Select proposal '+(section||name||currentName));check.addEventListener('change',updateButton);label.className='select';label.append(check,document.createTextNode(' Select'));article.append(label);copy.className='proposal';heading.className='heading';title.className='title';title.textContent=section?currentName+' · '+section:(name||currentName);heading.append(title);
if(['add','remove','replace'].includes(operation)){const pill=document.createElement('span');pill.className='pill '+operation;pill.textContent=operation;heading.append(pill);}copy.append(heading);
if(!isCreate&&text(proposal.preview)){const helper=document.createElement('div');helper.className='helper';helper.append(bodyText(text(proposal.preview)));copy.append(helper);}
if(section&&['add','remove','replace'].includes(operation)){const currentContent=text(before.content,null),currentSection=findSection(currentContent,section),comparison=document.createElement('div'),beforeBox=document.createElement('div'),afterBox=document.createElement('div'),beforeLabel=document.createElement('span'),afterLabel=document.createElement('span');comparison.className='comparison';beforeBox.className='change';afterBox.className='change result';beforeLabel.className=afterLabel.className='comparison-label';beforeLabel.textContent='Current section';afterLabel.textContent='Resulting section';beforeBox.append(beforeLabel,bodyText(currentSection||(currentContent===null?'Current note content is unavailable.':'Section does not exist yet.')));let resultText;if(operation==='remove')resultText=currentSection?'This section will be absent.':(currentContent===null?'Current note content is unavailable.':'This change cannot be applied to the current note.');else if(operation==='add')resultText=currentContent===null?'Current note content is unavailable.':currentSection?currentSection.trimEnd()+'\n'+content.trim():'# '+section.replace(/^#+/,'').trim()+'\n'+content.trim();else resultText=currentSection?currentSection.split(/\r?\n/,1)[0]+'\n'+content.trim():(currentContent===null?'Current note content is unavailable.':'This change cannot be applied because the section does not exist.');afterBox.append(afterLabel,bodyText(resultText));comparison.append(beforeBox,afterBox);copy.append(comparison);}
else{const change=document.createElement('div'),changeLabel=document.createElement('span');change.className='change standalone';changeLabel.className='comparison-label';changeLabel.textContent=isCreate?'Proposed note':'Proposed change';change.append(changeLabel,bodyText(isCreate?content:(operation==='remove'?'Remove the “'+(section||'selected')+'” section from '+currentName+'.':content||'Patch details are unavailable.')));copy.append(change);}
article.append(copy);const canEditName=isCreate,canEditSection=!isCreate&&operation==='add',canEditContent=isCreate||operation==='add'||operation==='replace';if(canEditName||canEditSection||canEditContent){const edit=document.createElement('button'),panel=document.createElement('div');edit.type='button';edit.className='edit';edit.textContent='Edit';edit.setAttribute('aria-expanded','false');panel.className='edit-panel';if(canEditName){const field=document.createElement('label'),input=document.createElement('input');field.textContent='Note name';input.type='text';input.value=name;input.dataset.field='name';input.setAttribute('aria-label','Proposed note name');field.append(input);panel.append(field);}if(canEditSection){const field=document.createElement('label'),input=document.createElement('input'),options=document.createElement('datalist'),listId='sections-'+item.id;field.textContent='Section heading (choose an existing section or enter a new heading)';input.type='text';input.maxLength=500;input.value=section;input.dataset.field='section';input.setAttribute('aria-label','Section heading');input.setAttribute('list',listId);options.id=listId;for(const value of sectionHeadings(text(before.content,''))){const option=document.createElement('option');option.value=value;options.append(option);}field.append(input,options);panel.append(field);}if(canEditContent){const field=document.createElement('label'),input=document.createElement('textarea');field.textContent='Proposed content';input.value=content;input.dataset.field='content';input.setAttribute('aria-label','Proposed content');field.append(input);panel.append(field);}edit.addEventListener('click',()=>{const open=panel.classList.toggle('open');edit.setAttribute('aria-expanded',String(open));});article.append(edit,panel);}return article;}));statusNode.textContent=pending.length?'Select proposals to review. Unchecked proposals will be rejected when you apply the selection.':'There are no pending proposals to review.';updateButton();}
async function load(){try{const response=await fetch(base+'/page-data',{cache:'no-store'});if(!response.ok)throw new Error(response.status===404?'This review link has expired or is unavailable.':'Could not load proposals.');render(await response.json());}catch(error){statusNode.textContent=error.message;}}
button.addEventListener('click',async()=>{const cards=[...list.querySelectorAll('article')],checks=[...list.querySelectorAll('input[type=checkbox]')],reviewed=checks.map(node=>node.value),selected=checks.filter(node=>node.checked).map(node=>node.value),edits=[];for(const card of cards){const check=card.querySelector('input[type=checkbox]');if(check.checked){const edit={approval_id:check.value};for(const field of card.querySelectorAll('[data-field]'))edit[field.dataset.field]=field.value;edits.push(edit);}}if(!selected.length||!confirm('Apply '+selected.length+' selected change(s)? '+(reviewed.length-selected.length)+' unchecked change(s) will be rejected. Continue?'))return;button.disabled=true;statusNode.textContent='Applying reviewed selection…';try{const response=await fetch(base+'/page/confirm',{method:'POST',headers:{'Content-Type':'application/json','X-MCP-Review-CSRF':csrf},body:JSON.stringify({reviewed_approval_ids:reviewed,selected_approval_ids:selected,edits})});const result=await response.json();if(!response.ok)throw new Error(result.detail||'Review action failed.');statusNode.textContent=result.status==='completed'?'Decision completed.':(result.error||'Decision needs attention.');button.disabled=true;list.replaceChildren();}catch(error){statusNode.textContent=error.message;button.disabled=!list.querySelector('input[type=checkbox]:checked');}});
load();
</script></main></html>""".replace("__NONCE__", nonce, 2).replace("__BASE__", base_json)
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
                content=edit.content, name=edit.name, section=edit.section,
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
            content=payload.content, name=payload.name, section=payload.section,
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
