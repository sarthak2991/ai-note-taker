"""Read-only MCP adapter mounted only after explicit configuration."""
# ruff: noqa: E501

from __future__ import annotations

import logging
import re
import secrets
import traceback
from contextvars import ContextVar
from functools import wraps
from inspect import signature
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select

from ai_notes.api.dependencies import get_assistant_service
from ai_notes.services.assistant import (
    AssistantConflictError,
    AssistantIndexingError,
    AssistantUnavailableError,
)
from ai_notes.core.config import Settings
from ai_notes.core.security import TokenCipher
from ai_notes.db.models import ApprovalRequest
from ai_notes.db.session import session_factory
from ai_notes.services.add_to_notes import AddToNotesService
from ai_notes.services.mcp_add_sessions import (
    McpAddSessionService,
    McpSessionError,
    SelectedContent,
)
from ai_notes.services.mcp_knowledge_promotions import McpKnowledgeAnswerMarkerService
from ai_notes.services.mcp_auth import (
    Auth0JwksVerifier,
    McpAuthenticationError,
    McpPrincipalService,
)
from ai_notes.services.mcp_knowledge import McpKnowledgeService
from ai_notes.services.retrieval_strategy import RetrievalStrategy
from ai_notes.services.proposal_markdown import proposal_markdown_core, proposal_presentation_core

logger = logging.getLogger(__name__)
_mcp_log_principal: ContextVar[Any] = ContextVar("mcp_log_principal", default=None)


def _mcp_request_id(ctx: Context | None, tool: str) -> str:
    """Return a safe correlation ID even for tool calls without an MCP context."""
    request_id = ctx.request_id if ctx is not None else None
    if isinstance(request_id, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", request_id):
        return request_id
    return f"{tool}:{secrets.token_hex(8)}"


def _safe_log_identity(value: str) -> str:
    """Keep identity fields on one line and bounded even if stored data is malformed."""
    return re.sub(r"[^A-Za-z0-9@._+-]", "_", value)[:255]


def _log_mcp_tool(
    level: int,
    *,
    tool: str,
    status: str,
    request_id: str,
    principal: Any = None,
    exception: bool = False,
    error: BaseException | None = None,
    stage: str = "tool_execute",
) -> None:
    """Log MCP outcomes with correlation and identity, never tool payloads."""
    if principal is None:
        context = f"scope=system operation_id={request_id}"
    else:
        context = (
            f"household_id={_safe_log_identity(principal.workspace.id)} "
            f"actor_email={_safe_log_identity(principal.user.email.strip().casefold())}"
        )
    message = (
        f"MCP tool call {'failed' if exception else 'finished'} tool={tool} "
        f"status={status} stage={stage} request_id={request_id} {context}"
    )
    if exception:
        stack = "".join(traceback.format_tb(error.__traceback__)) if error else ""
        error_type = type(error).__name__ if error else "UnknownError"
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]{0,63}", error_type):
            error_type = "UnknownError"
        logger.error("%s exception_type=%s stack=%s", message, error_type, stack.rstrip())
    else:
        logger.log(level, message)


def _logged_mcp_tool(tool: str):
    """Log each public tool result or unexpected failure without inspecting payloads."""
    warning_statuses = {
        "authentication_required",
        "authorization_required",
        "conflict",
        "invalid_request",
        "no_eligible_content",
        "no_evidence",
        "recovery_required",
    }

    def decorate(function):
        function_signature = signature(function)

        @wraps(function)
        async def wrapped(*args, **kwargs):
            bound = function_signature.bind_partial(*args, **kwargs)
            ctx = bound.arguments.get("ctx")
            request_id = _mcp_request_id(ctx, tool)
            token = _mcp_log_principal.set(None)
            try:
                result = await function(*args, **kwargs)
            except BaseException as error:
                _log_mcp_tool(
                    logging.ERROR,
                    tool=tool,
                    status="unexpected_failure",
                    stage="tool_execute",
                    request_id=request_id,
                    principal=_mcp_log_principal.get(),
                    exception=True,
                    error=error,
                )
                raise
            else:
                status = str(result.get("status", "completed")) if isinstance(result, dict) else "completed"
                if not re.fullmatch(r"[a-z0-9_]{1,64}", status):
                    status = "unknown"
                _log_mcp_tool(
                    logging.WARNING if status in warning_statuses or status == "unknown" else logging.INFO,
                    tool=tool,
                    status=status,
                    stage="tool_execute",
                    request_id=request_id,
                    principal=_mcp_log_principal.get(),
                )
                return result
            finally:
                _mcp_log_principal.reset(token)

        return wrapped

    return decorate


class AddToNotesContentItem(BaseModel):
    """Structured conversation/document content accepted by add_to_notes."""

    source_label: str = Field(max_length=255)
    content: str
    role: str = Field(max_length=100)
    origin: str = Field(min_length=1, max_length=255)
    question: str | None = None
    answer: str | None = None

    @model_validator(mode="after")
    def validate_question_answer_pair(self) -> "AddToNotesContentItem":
        if (self.question is None) != (self.answer is None):
            raise ValueError("question_and_answer_must_be_provided_together")
        return self


class McpTokenVerifier:
    def __init__(self, *, settings: Settings) -> None:
        self._settings = settings
        self._auth0 = Auth0JwksVerifier(settings=settings)
        self._principals = McpPrincipalService(settings=settings)

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            if token.count(".") == 1:
                async with session_factory() as session:
                    principal = await self._principals.from_personal_token(session, token)
                    await session.commit()
                return AccessToken(
                    token=token,
                    client_id="personal-access-token",
                    scopes=list(principal.scopes),
                    subject=principal.subject,
                    resource=self._settings.mcp_canonical_url,
                    claims={"auth_type": "personal", "user_id": principal.user.id},
                )
            claims = await self._auth0.verify(token)
            return AccessToken(
                token=token,
                client_id=str(claims.get("azp", "auth0-client")),
                scopes=list(str(claims.get("scope", "")).split()),
                expires_at=int(claims["exp"]),
                subject=str(claims["sub"]),
                resource=self._settings.mcp_auth0_audience,
                claims=claims,
            )
        except McpAuthenticationError as error:
            reason = str(error)
            if not re.fullmatch(r"mcp_[a-z0-9_]{1,64}", reason):
                reason = "mcp_authentication_rejected"
            logger.warning(
                "MCP token rejected scope=system operation_id=mcp_token_verification:%s reason=%s",
                secrets.token_hex(8),
                reason,
            )
            return None


def create_mcp_server(settings: Settings) -> FastMCP:
    if not settings.mcp_is_configured:
        raise ValueError("mcp_configuration_required")
    canonical_url = urlsplit(settings.mcp_canonical_url or "")
    if not canonical_url.hostname:
        raise ValueError("mcp_canonical_url_host_required")
    canonical_host = canonical_url.netloc
    allowed_hosts = [canonical_host]
    if canonical_url.port is None:
        allowed_hosts.append(f"{canonical_host}:*")
    allowed_origins = [f"{canonical_url.scheme}://{canonical_host}"]
    allowed_origins.extend(settings.mcp_allowed_host_origins)

    def browser_review_url(browser_state: str | None) -> str | None:
        if not browser_state:
            return None
        path = canonical_url.path.rstrip("/")
        if path.endswith("/mcp"):
            path = path[:-4]
        review_path = f"{path}/api/v1/mcp/reviews/{browser_state}/page"
        return urlunsplit((canonical_url.scheme, canonical_url.netloc, review_path, "", ""))

    server = FastMCP(
        "AI Notes MCP",
        instructions="Answer from the authenticated user's AI Notes evidence only.",
        token_verifier=McpTokenVerifier(settings=settings),
        auth=AuthSettings(
            issuer_url=settings.mcp_auth0_issuer,
            resource_server_url=settings.mcp_canonical_url,
            required_scopes=[settings.mcp_required_scope],
            validate_token_resource=True,
        ),
        streamable_http_path="/mcp",
        stateless_http=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed_hosts,
            allowed_origins=allowed_origins,
        ),
    )

    @server.resource(
        "ui://ai-notes/add-to-notes-review.html",
        name="AI Notes Add-to-Notes review",
        mime_type="text/html;profile=mcp-app",
    )
    def add_to_notes_review_app() -> str:
        """MCP App review that delegates durable actions to authenticated MCP tools."""
        return r"""<!doctype html><meta charset="utf-8"><title>AI Notes review</title>
<style>body{font:14px system-ui;max-width:760px;margin:24px auto;padding:0 16px;color:#172033}article{border:1px solid #d8dee9;border-radius:10px;padding:12px;margin:10px 0}.preview{white-space:pre-wrap}.preview>*{margin:0 0 4px}.preview ul,.preview ol{padding-left:20px}.preview .align-left{text-align:left}.preview .align-center{text-align:center}.preview .align-right{text-align:right}.comparison-warning{color:#9a3412;font-size:12px;font-weight:700}label{display:block;margin:8px 0;font-weight:700}textarea,input{box-sizing:border-box;width:100%;padding:8px;border:1px solid #b8c2d1;border-radius:6px}button{padding:9px 14px;border:0;border-radius:6px;background:#172033;color:white;font-weight:700}button.secondary{background:white;color:#172033;border:1px solid #b8c2d1}.proposal-edit{display:none;margin-top:10px}</style>
<main aria-live="polite"><h1>Review note proposals</h1><p id="status">Loading proposals…</p><section id="proposals"></section><button id="approve" disabled>Approve selected</button><p><a id="secure" rel="noreferrer">Open secure review</a></p></main>
<script>
__PROPOSAL_MARKDOWN_CORE__
__PROPOSAL_PRESENTATION_CORE__
let output=window.openai&&window.openai.toolOutput||null; let review=output&&output.review; let proposals=output&&output.proposals||[]; const selected=new Set(); const pendingCalls=new Map(); let rpcId=0;
const status=document.querySelector('#status'); const list=document.querySelector('#proposals'); const approve=document.querySelector('#approve'); const secure=document.querySelector('#secure');
function normalizeResult(value){ if(value&&value.structuredContent)return value.structuredContent; if(value&&value.result&&value.result.structuredContent)return value.result.structuredContent; const text=value&&value.content&&value.content.find(item=>item.type==='text'); if(text&&typeof text.text==='string'){try{return JSON.parse(text.text);}catch(_error){}} return value||{}; }
function applyOutput(value){ output=normalizeResult(value); review=output.review||{}; proposals=Array.isArray(output.proposals)?output.proposals:[]; const browserUrl=typeof review.browser_url==='string'?review.browser_url:typeof output.browser_url==='string'?output.browser_url:''; if(browserUrl){secure.href=browserUrl;secure.hidden=false;}else secure.hidden=true; if(proposals.length){status.textContent='Select proposals, optionally edit them, then confirm. Unchecked proposals will be rejected.';render();}else status.textContent='Open the secure review link to continue.'; }
window.addEventListener('message',event=>{ const message=event.data; if(!message||message.jsonrpc!=='2.0')return; if(message.id&&pendingCalls.has(message.id)){const pending=pendingCalls.get(message.id);pendingCalls.delete(message.id);message.error?pending.reject(new Error(message.error.message||'MCP App request failed.')):pending.resolve(normalizeResult(message.result));return;} if(message.method==='ui/notifications/tool-result')applyOutput(message.params); });
function connectMcpApp(){ if(window.parent===window)return; window.parent.postMessage({jsonrpc:'2.0',id:++rpcId,method:'ui/initialize',params:{protocolVersion:'2026-01-26',capabilities:{},clientInfo:{name:'AI Notes review',version:'1.0.0'}}},'*'); window.parent.postMessage({jsonrpc:'2.0',method:'notifications/initialized',params:{}},'*'); }
function renderMarkdown(value){const root=document.createElement('div');root.className='preview';root.append(AINotesProposalMarkdown.renderDOM(value,document));return root;}
function render(){ list.replaceChildren(...proposals.map(item=>{ const p=item.proposal||{}; const patch=Array.isArray(p.patches)?p.patches[0]||{}:{}; const operation=typeof p.operation==='string'?p.operation:patch.operation; const section=typeof patch.section==='string'?patch.section:''; const before=p.before&&typeof p.before==='object'?p.before:{}; const currentName=typeof before.name==='string'?before.name:'Selected note'; const article=document.createElement('article'); const id=item.approval_id; const check=document.createElement('input'); check.type='checkbox'; check.id='check-'+id; check.onchange=()=>{check.checked?selected.add(id):selected.delete(id); approve.disabled=!selected.size;}; const heading=document.createElement('label'); heading.htmlFor=check.id; heading.append(check,document.createTextNode(' '+AINotesProposalPresentation.proposalSummary({section,name:typeof p.name==='string'?p.name:currentName,fallbackName:currentName}))); article.append(heading); article.append(renderMarkdown(typeof p.preview==='string'&&p.preview||'Review this proposal.')); const patchContent=typeof patch.content==='string'?patch.content:''; if(section&&['add','remove','replace'].includes(operation)){const model=AINotesProposalPresentation.buildSectionComparison({operation,section,patchContent,currentContent:typeof before.content==='string'?before.content:null,textAnchor:typeof patch.text_anchor==='string'?patch.text_anchor:null});const comparison=document.createElement('div');comparison.className='comparison';for(const [labelText,value] of [[patch.text_anchor?'Current text':model.currentExcerpt?'Current note excerpt':'Current section',model.currentSection||model.currentExcerpt||model.currentSummary],[patch.text_anchor?'Resulting text':model.proposedReplacement?'Proposed replacement content':'Resulting section',model.resultingSection||model.proposedReplacement||model.resultingSummary]]){const region=document.createElement('section');region.className='preview';const label=document.createElement('strong');label.textContent=labelText;label.setAttribute('aria-label',labelText);region.append(label,renderMarkdown(value));if(model.proposedReplacement&&model.resultingSummary&&labelText==='Proposed replacement content'){const warning=document.createElement('p');warning.className='comparison-warning';warning.textContent=model.resultingSummary;region.append(warning);}comparison.append(region);}article.append(comparison);} const edit=document.createElement('button'); edit.className='secondary'; edit.textContent='Edit'; const panel=document.createElement('div'); panel.className='proposal-edit'; const name=document.createElement('input'); name.value=typeof p.name==='string'?p.name:''; name.setAttribute('aria-label','Proposed note name'); name.hidden=operation!=='create_note'; const sectionInput=document.createElement('input'); sectionInput.value=section; sectionInput.setAttribute('aria-label','Section heading'); sectionInput.hidden=operation!=='add'; const content=document.createElement('textarea'); content.value=typeof p.content==='string'?p.content:patchContent; content.setAttribute('aria-label','Proposed content'); content.hidden=!['create_note','add','replace'].includes(operation); panel.append(name,sectionInput,content); edit.setAttribute('aria-expanded','false'); edit.onclick=()=>{const open=panel.style.display!=='block';panel.style.display=open?'block':'none';edit.setAttribute('aria-expanded',String(open));}; article.append(edit,panel); article.dataset.approvalId=id; article._editFields={name,section:sectionInput,content,originalName:name.value,originalSection:sectionInput.value,originalContent:content.value,hasName:operation==='create_note',hasSection:operation==='add',hasContent:['create_note','add','replace'].includes(operation)}; return article;})); }
async function call(name,args){if(window.openai&&window.openai.callTool)return normalizeResult(await window.openai.callTool(name,args)); if(window.parent===window)throw new Error('This host cannot execute review actions. Open the secure review link.'); const id=++rpcId; const result=new Promise((resolve,reject)=>pendingCalls.set(id,{resolve,reject})); window.parent.postMessage({jsonrpc:'2.0',id,method:'tools/call',params:{name,arguments:args}},'*'); return result;}
approve.onclick=async()=>{const ids=proposals.map(item=>item.approval_id), chosen=[...selected], unchecked=ids.length-chosen.length; if(!confirm('Approve '+chosen.length+' selected change(s)? '+unchecked+' unchecked change(s) will be rejected. Continue?')) return; try{status.textContent='Saving proposal edits…';for(const card of list.querySelectorAll('article')){const id=card.dataset.approvalId;if(!selected.has(id))continue;const fields=card._editFields;if(!fields)continue;const changed=(fields.hasContent&&fields.content.value!==fields.originalContent)||(fields.hasName&&fields.name.value!==fields.originalName)||(fields.hasSection&&fields.section.value!==fields.originalSection);if(!changed)continue;const args={session_id:output.session_id,action:'edit',approval_id:id};if(fields.hasContent)args.content=fields.content.value;if(fields.hasName)args.name=fields.name.value;if(fields.hasSection)args.section=fields.section.value;const result=await call('review_add_to_notes',args);if(result.status!=='proposal_saved')throw new Error(result.error||'A proposal edit could not be saved.');}status.textContent='Preparing confirmation…';const prepared=await call('review_add_to_notes',{session_id:output.session_id,action:'prepare_confirmation',reviewed_approval_ids:ids,selected_approval_ids:chosen});const token=prepared.confirmation_token;if(!token)throw new Error(prepared.error||'Confirmation could not be prepared.');status.textContent='Applying reviewed selection…';const result=await call('confirm_add_to_notes',{session_id:output.session_id,confirmation_token:token,reviewed_approval_ids:ids,selected_approval_ids:chosen});status.textContent=result.status==='completed'?'Decision completed.':(result.error||'Decision needs attention.');}catch(error){status.textContent=error instanceof Error?error.message:'Review action failed.';}};
if(output)applyOutput(output); else {status.textContent='Connecting to MCP host…';connectMcpApp();}
</script>""".replace("__PROPOSAL_MARKDOWN_CORE__", proposal_markdown_core()).replace(
    "__PROPOSAL_PRESENTATION_CORE__", proposal_presentation_core(),
)

    @server.tool(
        description=(
            "Answer a question using only authorized AI Notes evidence and verified citations. "
            "Choose retrieval_strategy from the user's request: qa_hybrid for ordinary questions, "
            "topic_hybrid for a specific topic or section, or broad_document for broad coverage "
            "of a named document. Omit it to let AI Notes select the route from the question. "
            "This call does not create note proposals. The host may show the question and answer "
            "as conversation context, but this answer pair is not eligible for a later "
            "ai_notes.add_to_notes call."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    @_logged_mcp_tool("ai_notes.ask_knowledge")
    async def ask_knowledge(
        question: str,
        note_ids: list[str] | None = None,
        attachment_ids: list[str] | None = None,
        retrieval_strategy: RetrievalStrategy | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        if not question.strip() or len(question) > 8_000:
            return {"status": "invalid_request", "origin": "ai_notes.ask_knowledge"}
        access_token = get_access_token()
        if access_token is None:
            return {"status": "authentication_required", "origin": "ai_notes.ask_knowledge"}
        async with session_factory() as session:
            principals = McpPrincipalService(settings=settings)
            if access_token.claims and access_token.claims.get("auth_type") == "personal":
                principal = await principals.from_personal_token(session, access_token.token)
            else:
                principal = await principals.from_auth0_claims(session, access_token.claims or {})
            _mcp_log_principal.set(principal)
            answer = await McpKnowledgeService(
                assistant=get_assistant_service(),
                answer_markers=McpKnowledgeAnswerMarkerService(),
            ).answer(
                session,
                user=principal.user,
                workspace=principal.workspace,
                question=question,
                note_ids=note_ids,
                attachment_ids=attachment_ids,
                retrieval_strategy=retrieval_strategy,
            )
            await session.commit()
        return {
            "status": answer.status,
            "origin": answer.origin,
            "tool": "ai_notes.ask_knowledge",
            "question": question,
            "answer_id": answer.answer_id,
            "answer": answer.answer,
            "retrieval_strategy": answer.retrieval_strategy,
            "citations": [citation.__dict__ for citation in answer.citations],
            "provenance": {
                "tool": "ai_notes.ask_knowledge",
                "answer_id": answer.answer_id,
            },
            "request_id": ctx.request_id if ctx else None,
        }

    @server.tool(
        description=(
            "Create reviewable, non-writing note-update proposals from exact content supplied "
            "in this host tool call. This call returns proposals for later review; it does not "
            "itself perform a Drive write or confirm a proposal. For conversation items, send "
            "each item with source_label, question, answer, content, role, and mandatory origin "
            "fields. question and answer must be supplied together or omitted together. "
            "instruction is optional; when available, pass the instruction from the host prompt "
            "that triggered this tool call. The server filters out content originating from "
            "ai_notes.ask_knowledge, then continues with the remaining eligible items. "
            "Choose one destination method per call. If the user's instruction names a note "
            "to update, pass that instruction and omit target_note_ids. Supply target_note_ids "
            "only when the instruction has no named destination; those IDs apply to every "
            "supplied item. Combining target_note_ids with named destinations returns "
            "add_to_notes_destination_conflict. Never infer a destination from selected "
            "content; when the user has not chosen one, leave it open for server routing. "
            "When the result status is proposal_ready and browser_url is present, include that "
            "exact URL as a clickable review link in your user-facing response. Use browser_url "
            "verbatim as the link target. "
            "Review and optionally edit the returned proposals later; prepare a confirmation "
            "token for the reviewed selection, then call ai_notes.confirm_add_to_notes to apply "
            "selected proposals and reject reviewed unchecked proposals."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=False,
        ),
        meta={
            "ui": {"resourceUri": "ui://ai-notes/add-to-notes-review.html"},
            "openai/outputTemplate": "ui://ai-notes/add-to-notes-review.html",
        },
    )
    @_logged_mcp_tool("ai_notes.add_to_notes")
    async def add_to_notes(
        selected_content: list[AddToNotesContentItem],
        instruction: str | None = None,
        target_note_ids: list[str] | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        """Translate the public tool call; proposal generation remains in application services."""
        access_token = get_access_token()
        if access_token is None:
            return {"status": "authentication_required", "origin": "ai_notes.add_to_notes"}
        if "notes:propose" not in access_token.scopes:
            return {"status": "authorization_required", "origin": "ai_notes.add_to_notes"}
        try:
            supplied = [SelectedContent(**item.model_dump()) for item in selected_content]
            encryption_key = (
                settings.token_encryption_key.get_secret_value()
                if settings.token_encryption_key else None
            )
            sessions = McpAddSessionService(cipher=TokenCipher(encryption_key))
            answer_markers = McpKnowledgeAnswerMarkerService()
            async with session_factory() as session:
                principals = McpPrincipalService(settings=settings)
                principal = (
                    await principals.from_personal_token(session, access_token.token)
                    if access_token.claims and access_token.claims.get("auth_type") == "personal"
                    else await principals.from_auth0_claims(session, access_token.claims or {})
                )
                _mcp_log_principal.set(principal)
                supplied, filtered_count = await answer_markers.filter_selected_content(
                    session,
                    workspace=principal.workspace,
                    user=principal.user,
                    selected_content=supplied,
                )
                if not supplied:
                    return {
                        "status": "no_eligible_content",
                        "origin": "ai_notes.add_to_notes",
                        "filtered_content_count": filtered_count,
                        "approval_required": False,
                        "request_id": ctx.request_id if ctx else None,
                    }
                created = await sessions.create(
                    session,
                    workspace=principal.workspace,
                    user=principal.user,
                    selected_content=supplied,
                    idempotency_key=secrets.token_urlsafe(24),
                )
                if created.reused:
                    existing_approvals = list(
                        await session.scalars(
                            select(ApprovalRequest)
                            .where(
                                ApprovalRequest.workspace_id == principal.workspace.id,
                                ApprovalRequest.requested_by_user_id == principal.user.id,
                                ApprovalRequest.mcp_add_session_id == created.session.id,
                            )
                            .order_by(ApprovalRequest.created_at.asc(), ApprovalRequest.id.asc())
                        )
                    )
                    proposals = [
                        {
                            "approval_id": approval.id,
                            "proposal": approval.edited_proposal or approval.proposal,
                        }
                        for approval in existing_approvals
                    ]
                else:
                    result = await AddToNotesService(
                        sessions=sessions, assistant=get_assistant_service()
                    ).propose(
                        session,
                        workspace=principal.workspace,
                        user=principal.user,
                        session_id=created.session.id,
                        instruction=instruction,
                        target_note_ids=target_note_ids,
                    )
                    proposals = [
                        {"approval_id": proposal.approval_id, "proposal": proposal.proposal}
                        for proposal in result.proposals
                    ]
                await session.commit()
            return {
                "status": "proposal_ready",
                "origin": "ai_notes.add_to_notes",
                "session_id": created.session.id,
                "approval_required": True,
                "browser_url": browser_review_url(created.browser_state),
                "next_action": "Review the proposals in the embedded app or open browser_url.",
                "filtered_content_count": filtered_count,
                "review": {
                    "resource_uri": "ui://ai-notes/add-to-notes-review.html",
                    "browser_url": browser_review_url(created.browser_state),
                    "execution_available": False,
                },
                "proposals": proposals,
                "request_id": ctx.request_id if ctx else None,
            }
        except AssistantIndexingError as error:
            return {
                "status": "source_indexing",
                "origin": "ai_notes.add_to_notes",
                "error": str(error),
                "approval_required": False,
                "request_id": ctx.request_id if ctx else None,
            }
        except (McpSessionError, TypeError, ValueError) as error:
            return {
                "status": "invalid_request",
                "origin": "ai_notes.add_to_notes",
                "error": str(error),
            }

    @server.tool(
        description=(
            "For a later Add-to-Notes review, persist an MCP App proposal edit, or mint a "
            "single-use confirmation token tied to the exact reviewed and selected approval IDs. "
            "Preparing a token does not execute proposals; call ai_notes.confirm_add_to_notes "
            "with that token to apply selected proposals and reject reviewed unchecked proposals."
        ),
        annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False),
    )
    @_logged_mcp_tool("ai_notes.review_add_to_notes")
    async def review_add_to_notes(
        session_id: str,
        action: str,
        approval_id: str | None = None,
        content: str | None = None,
        name: str | None = None,
        section: str | None = None,
        reviewed_approval_ids: list[str] | None = None,
        selected_approval_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        access_token = get_access_token()
        if access_token is None:
            return {"status": "authentication_required", "origin": "ai_notes.review_add_to_notes"}
        try:
            key = settings.token_encryption_key.get_secret_value() if settings.token_encryption_key else None
            sessions = McpAddSessionService(cipher=TokenCipher(key))
            async with session_factory() as session:
                principals = McpPrincipalService(settings=settings)
                principal = (await principals.from_personal_token(session, access_token.token)
                    if access_token.claims and access_token.claims.get("auth_type") == "personal"
                    else await principals.from_auth0_claims(session, access_token.claims or {}))
                _mcp_log_principal.set(principal)
                if action == "edit":
                    if not approval_id:
                        raise McpSessionError("mcp_review_approval_required")
                    stored = await session.get(ApprovalRequest, approval_id)
                    if stored is None or stored.mcp_add_session_id != session_id:
                        raise McpSessionError("mcp_review_approval_unavailable")
                    approval = await get_assistant_service().edit_approval_proposal(
                        session, user=principal.user, workspace=principal.workspace,
                        approval_id=approval_id, content=content, name=name, section=section,
                    )
                    await session.commit()
                    return {"status": "proposal_saved", "origin": "ai_notes.review_add_to_notes", "approval_id": approval.id}
                if action == "prepare_confirmation":
                    token = await sessions.mint_confirmation(
                        session, workspace=principal.workspace, user=principal.user, session_id=session_id,
                        reviewed_approval_ids=reviewed_approval_ids, selected_approval_ids=selected_approval_ids,
                    )
                    await session.commit()
                    return {"status": "confirmation_ready", "origin": "ai_notes.review_add_to_notes", "confirmation_token": token}
                raise McpSessionError("mcp_review_action_invalid")
        except (McpSessionError, ValueError, AssistantConflictError) as error:
            return {"status": "invalid_request", "origin": "ai_notes.review_add_to_notes", "error": str(error)}

    @server.tool(
        description=(
            "Consume the single-use token prepared during review for one Add-to-Notes proposal group. "
            "The token is bound to the exact reviewed and selected stored approval IDs. Selected "
            "proposals are applied through the approval service, and reviewed unchecked proposals "
            "are rejected. This is the confirmation call that can perform grouped Drive writes."
        ),
        annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False),
    )
    @_logged_mcp_tool("ai_notes.confirm_add_to_notes")
    async def confirm_add_to_notes(
        session_id: str,
        confirmation_token: str,
        reviewed_approval_ids: list[str] | None = None,
        selected_approval_ids: list[str] | None = None,
        approval_ids: list[str] | None = None,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        access_token = get_access_token()
        if access_token is None:
            return {"status": "authentication_required", "origin": "ai_notes.confirm_add_to_notes"}
        if "notes:propose" not in access_token.scopes:
            return {"status": "authorization_required", "origin": "ai_notes.confirm_add_to_notes"}
        try:
            reviewed_ids = reviewed_approval_ids or approval_ids or []
            selected_ids = selected_approval_ids or approval_ids or []
            key = settings.token_encryption_key.get_secret_value() if settings.token_encryption_key else None
            sessions = McpAddSessionService(cipher=TokenCipher(key))
            async with session_factory() as session:
                principals = McpPrincipalService(settings=settings)
                principal = (await principals.from_personal_token(session, access_token.token)
                    if access_token.claims and access_token.claims.get("auth_type") == "personal"
                    else await principals.from_auth0_claims(session, access_token.claims or {}))
                _mcp_log_principal.set(principal)
                replay = await sessions.consume_confirmation(session, workspace=principal.workspace, user=principal.user,
                    session_id=session_id, reviewed_approval_ids=reviewed_ids,
                    selected_approval_ids=selected_ids, token=confirmation_token)
                if replay is not None:
                    return replay
                values = await get_assistant_service().decide_approval_group(
                    session, user=principal.user, workspace=principal.workspace,
                    reviewed_approval_ids=reviewed_ids, selected_approval_ids=selected_ids,
                )
                result = {"status": "completed", "origin": "ai_notes.confirm_add_to_notes",
                    "results": [{"approval_id": value.id, "status": value.status} for value in values],
                    "request_id": ctx.request_id if ctx else None}
                await sessions.store_confirmation_result(session, workspace=principal.workspace, user=principal.user,
                    session_id=session_id, reviewed_approval_ids=reviewed_ids,
                    selected_approval_ids=selected_ids, token=confirmation_token, result=result)
                await session.commit()
            return result
        except AssistantConflictError as error:
            # The group service has restored all claimed approvals to pending.  Persist a
            # token-bound result so retries return the same recoverable conflict instead of
            # failing after the single-use token has been consumed.
            result = {"status": "conflict", "origin": "ai_notes.confirm_add_to_notes",
                "error": str(error), "retryable": True,
                "request_id": ctx.request_id if ctx else None}
            try:
                async with session_factory() as session:
                    principals = McpPrincipalService(settings=settings)
                    principal = (await principals.from_personal_token(session, access_token.token)
                        if access_token and access_token.claims and access_token.claims.get("auth_type") == "personal"
                        else await principals.from_auth0_claims(session, access_token.claims or {}))
                    sessions = McpAddSessionService(cipher=TokenCipher(settings.token_encryption_key.get_secret_value() if settings.token_encryption_key else None))
                    await sessions.store_confirmation_result(session, workspace=principal.workspace, user=principal.user,
                        session_id=session_id, reviewed_approval_ids=reviewed_ids, selected_approval_ids=selected_ids,
                        token=confirmation_token, result=result)
                    await session.commit()
            except (McpSessionError, ValueError):
                pass
            return result
        except AssistantUnavailableError as error:
            return {"status": "recovery_required", "origin": "ai_notes.confirm_add_to_notes",
                "error": str(error), "retryable": False, "request_id": ctx.request_id if ctx else None}
        except (McpSessionError, ValueError) as error:
            return {"status": "invalid_request", "origin": "ai_notes.confirm_add_to_notes", "error": str(error)}

    return server
