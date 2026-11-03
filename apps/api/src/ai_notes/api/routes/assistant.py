from datetime import datetime

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from ai_notes.api.dependencies import (
    AiCredentials,
    AssistantOperations,
    CurrentAuth,
    DatabaseSession,
)
from ai_notes.integrations.generative_ai import (
    GenerativeAiConfigurationError,
    GenerativeAiError,
)
from ai_notes.services.assistant import (
    AssistantConflictError,
    AssistantError,
    AssistantNotFoundError,
    AssistantUnavailableError,
    Citation,
)

router = APIRouter(tags=["assistant"])


class AssistantRequest(BaseModel):
    prompt: str = Field(default="", max_length=20_000)
    note_ids: list[str] = Field(default_factory=list, max_length=10)
    source_note_ids: list[str] = Field(default_factory=list, max_length=10)
    attachment_ids: list[str] = Field(default_factory=list, max_length=10)
    parent_id: str | None = Field(default=None, max_length=255)
    knowledge_scope: str | None = Field(default=None, pattern="^(personal|global)$")
    grounding_scope: str = Field(default="selected", pattern="^(selected|workspace)$")
    response_mode: str | None = Field(default=None, pattern="^(notes|general|combined)$")
    route: str | None = Field(default=None, max_length=40)
    conversation_id: str | None = None


class CitationResponse(BaseModel):
    source_ref: str
    note_id: str | None
    attachment_id: str | None
    source_type: str
    drive_file_id: str
    name: str
    revision_id: str | None
    section_path: list[str] = Field(default_factory=list)
    line_start: int | None = None
    line_end: int | None = None


class AssistantResponse(BaseModel):
    conversation_id: str
    run_id: str
    route: str
    kind: str
    answer: str | None
    citations: list[CitationResponse]
    approval_id: str | None
    proposal: dict[str, object] | None
    response_mode: str = "notes"


class AttachmentSuggestionResponse(BaseModel):
    match_found: bool
    results: list[AssistantResponse] = Field(default_factory=list)


class AssistantBatchResponse(BaseModel):
    results: list[AssistantResponse] = Field(default_factory=list)


class ApprovalDecisionRequest(BaseModel):
    approve: bool


class GroqCredentialRequest(BaseModel):
    api_key: str = Field(min_length=8, max_length=512)


class GroqCredentialStatus(BaseModel):
    configured: bool


class ApprovalResponse(BaseModel):
    id: str
    status: str
    operation: str
    target_type: str
    target_id: str
    expected_drive_revision_id: str | None
    proposal: dict[str, object]
    created_at: datetime
    decided_at: datetime | None


def _citation(value: Citation) -> CitationResponse:
    return CitationResponse(
        source_ref=value.source_ref,
        note_id=value.note_id,
        attachment_id=value.attachment_id,
        source_type=value.source_type,
        drive_file_id=value.drive_file_id,
        name=value.name,
        revision_id=value.revision_id,
        section_path=list(value.section_path),
        line_start=value.line_start,
        line_end=value.line_end,
    )


def _approval(value: object) -> ApprovalResponse:
    return ApprovalResponse.model_validate(value, from_attributes=True)


def _raise_api_error(error: Exception) -> None:
    if isinstance(error, AssistantNotFoundError):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
    if isinstance(error, AssistantConflictError):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
    if isinstance(error, AssistantUnavailableError | GenerativeAiConfigurationError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
        ) from error
    if isinstance(error, AssistantError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    if isinstance(error, GenerativeAiError):
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(error)) from error
    raise error


def _record_provider_failure(request: Request, error: Exception) -> None:
    """Keep a bounded, known-safe provider failure reason for internal support logs."""
    if isinstance(error, GenerativeAiError):
        request.state.operational_message = (
            f"Assistant provider failed: {' '.join(str(error).split())[:180]}"
        )


@router.post("/requests", response_model=AssistantResponse)
async def submit_assistant_request(
    payload: AssistantRequest,
    request: Request,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
) -> AssistantResponse:
    try:
        result = await operations.submit(
            session,
            user=auth.user,
            workspace=auth.workspace,
            prompt=payload.prompt,
            note_ids=payload.note_ids,
            source_note_ids=payload.source_note_ids,
            attachment_ids=payload.attachment_ids,
            create_parent_id=payload.parent_id,
            create_knowledge_scope=payload.knowledge_scope,
            grounding_scope=payload.grounding_scope,
            explicit_route=payload.route,
            response_mode=payload.response_mode,
            conversation_id=payload.conversation_id,
        )
        return AssistantResponse(
            conversation_id=result.conversation_id,
            run_id=result.run_id,
            route=result.route,
            kind=result.kind,
            answer=result.answer,
            citations=[_citation(value) for value in result.citations],
            approval_id=result.approval_id,
            proposal=result.proposal,
            response_mode=result.response_mode,
        )
    except Exception as error:
        _record_provider_failure(request, error)
        _raise_api_error(error)


@router.post("/requests/updates", response_model=AssistantBatchResponse)
async def submit_selected_note_updates(
    payload: AssistantRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
) -> AssistantBatchResponse:
    try:
        results = await operations.submit_note_updates(
            session,
            user=auth.user,
            workspace=auth.workspace,
            prompt=payload.prompt,
            note_ids=payload.note_ids,
            source_note_ids=payload.source_note_ids,
            attachment_ids=payload.attachment_ids,
        )
        return AssistantBatchResponse(
            results=[
                AssistantResponse(
                    conversation_id=result.conversation_id,
                    run_id=result.run_id,
                    route=result.route,
                    kind=result.kind,
                    answer=result.answer,
                    citations=[_citation(value) for value in result.citations],
                    approval_id=result.approval_id,
                    proposal=result.proposal,
                    response_mode=result.response_mode,
                )
                for result in results
            ]
        )
    except Exception as error:
        _raise_api_error(error)


@router.post(
    "/attachments/{attachment_id}/suggest-note-update",
    response_model=AttachmentSuggestionResponse,
)
async def suggest_attachment_note_update(
    attachment_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
    include_global: bool = False,
) -> AttachmentSuggestionResponse:
    try:
        results = await operations.suggest_attachment_updates(
            session,
            user=auth.user,
            workspace=auth.workspace,
            attachment_id=attachment_id,
            include_global=include_global,
        )
        if not results:
            return AttachmentSuggestionResponse(match_found=False)
        return AttachmentSuggestionResponse(
            match_found=True,
            results=[
                AssistantResponse(
                    conversation_id=result.conversation_id,
                    run_id=result.run_id,
                    route=result.route,
                    kind=result.kind,
                    answer=result.answer,
                    citations=[_citation(value) for value in result.citations],
                    approval_id=result.approval_id,
                    proposal=result.proposal,
                    response_mode=result.response_mode,
                )
                for result in results
            ],
        )
    except Exception as error:
        _raise_api_error(error)


@router.get("/credentials/groq", response_model=GroqCredentialStatus)
async def groq_credential_status(
    auth: CurrentAuth,
    session: DatabaseSession,
    credentials: AiCredentials,
) -> GroqCredentialStatus:
    return GroqCredentialStatus(configured=await credentials.has_groq_key(session, user=auth.user))


@router.put("/credentials/groq", status_code=status.HTTP_204_NO_CONTENT)
async def save_groq_credential(
    payload: GroqCredentialRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    credentials: AiCredentials,
) -> None:
    try:
        await credentials.save_groq_key(session, user=auth.user, api_key=payload.api_key)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error


@router.delete("/credentials/groq", status_code=status.HTTP_204_NO_CONTENT)
async def delete_groq_credential(
    auth: CurrentAuth,
    session: DatabaseSession,
    credentials: AiCredentials,
) -> None:
    await credentials.delete_groq_key(session, user=auth.user)


@router.get("/approvals", response_model=list[ApprovalResponse])
async def list_approvals(
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
) -> list[ApprovalResponse]:
    await operations.recover_interrupted_approvals(
        session, user=auth.user, workspace=auth.workspace
    )
    values = await operations.list_approvals(session, workspace=auth.workspace)
    return [_approval(value) for value in values]


@router.post("/approvals/{approval_id}/decision", response_model=ApprovalResponse)
async def decide_approval(
    approval_id: str,
    payload: ApprovalDecisionRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
) -> ApprovalResponse:
    try:
        result = await operations.decide_approval(
            session,
            user=auth.user,
            workspace=auth.workspace,
            approval_id=approval_id,
            approve=payload.approve,
        )
        return _approval(result)
    except Exception as error:
        _raise_api_error(error)


@router.post("/approvals/{approval_id}/dismiss-interrupted", response_model=ApprovalResponse)
async def dismiss_interrupted_approval(
    approval_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
) -> ApprovalResponse:
    try:
        return _approval(
            await operations.dismiss_interrupted_approval(
                session,
                user=auth.user,
                workspace=auth.workspace,
                approval_id=approval_id,
            )
        )
    except Exception as error:
        _raise_api_error(error)
