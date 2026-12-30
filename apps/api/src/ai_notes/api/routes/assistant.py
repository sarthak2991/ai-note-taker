import asyncio
import hashlib
import json
import logging
import traceback
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from time import perf_counter

from fastapi import APIRouter, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from ai_notes.api.dependencies import (
    AiCredentials,
    AssistantOperations,
    CurrentAuth,
    DatabaseSession,
)
from ai_notes.api.errors import public_http_exception_handler
from ai_notes.integrations.generative_ai import (
    GenerativeAiConfigurationError,
    GenerativeAiError,
    NoEnabledEligibleModelError,
)
from ai_notes.services.assistant import (
    AssistantConflictError,
    AssistantCapacityError,
    AssistantContextLimitError,
    AssistantError,
    AssistantIndexingError,
    AssistantNotFoundError,
    AssistantUnsupportedError,
    AssistantUnavailableError,
    Citation,
    MissingSupportingCitationsError,
    NoIndexedEvidenceError,
    NoWorkspaceEvidenceError,
)
from ai_notes.services.user_ai_preferences import (
    UserAiPreferences,
    UserLlmPreferences,
    UserOcrPreferences,
    canonicalize_user_ai_preferences,
    enabled_model_map,
    parse_user_ai_preferences,
)
from ai_notes.services.workspace import WorkspaceItemNotFoundError
from ai_notes.db.models import AssistantRequestReplay, OperationalEvent
from ai_notes.db.session import session_factory

router = APIRouter(tags=["assistant"])
logger = logging.getLogger(__name__)


class AssistantRequest(BaseModel):
    prompt: str = Field(default="", max_length=20_000)
    add_to_note_answer: str | None = Field(default=None, max_length=20_000)
    note_ids: list[str] = Field(default_factory=list, max_length=10)
    source_note_ids: list[str] = Field(default_factory=list, max_length=10)
    attachment_ids: list[str] = Field(default_factory=list, max_length=10)
    selected_chunk_ids: list[str] = Field(default_factory=list, max_length=24)
    knowledge_scope: str | None = Field(default=None, pattern="^(personal|global)$")
    grounding_scope: str = Field(default="selected", pattern="^(selected|workspace)$")
    response_mode: str | None = Field(default=None, pattern="^(notes|general|combined)$")
    route: str | None = Field(default=None, max_length=40)
    conversation_id: str | None = None
    draft_approval_id: str | None = Field(default=None, max_length=36)


class CitationResponse(BaseModel):
    source_ref: str
    note_id: str | None
    attachment_id: str | None
    source_type: str
    drive_file_id: str | None
    name: str
    revision_id: str | None
    section_path: list[str] = Field(default_factory=list)
    line_start: int | None = None
    line_end: int | None = None
    url: str | None = None
    verification: str = "verified"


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


class AssistantBatchResponse(BaseModel):
    results: list[AssistantResponse] = Field(default_factory=list)


ProgressCallback = Callable[[str, int | None, int | None], Awaitable[None]]
AssistantStreamOperation = Callable[[ProgressCallback], Awaitable[BaseModel]]


async def _assistant_event_stream(
    *,
    request: Request,
    operation: AssistantStreamOperation,
    replay: AssistantRequestReplay | None = None,
    session: DatabaseSession | None = None,
) -> StreamingResponse:
    """Run one assistant operation and stream only approved progress metadata."""
    stream_started_at = perf_counter()
    events: asyncio.Queue[tuple[str, object]] = asyncio.Queue(maxsize=32)
    replay_completed = False

    async def report(stage: str, completed: int | None, total: int | None) -> None:
        data: dict[str, object] = {"stage": stage}
        if completed is not None and total is not None:
            data.update(completed=completed, total=total)
        try:
            events.put_nowait(("progress", data))
        except asyncio.QueueFull:
            # Progress is advisory; keep the request moving if a slow client falls behind.
            pass

    async def run() -> None:
        nonlocal replay_completed
        try:
            result = await operation(report)
            if replay is not None and session is not None:
                if not isinstance(result, AssistantResponse):
                    raise TypeError("Replay-protected assistant streams require a single response.")
                await _complete_request_replay(session, replay, result)
                replay_completed = True
            await events.put(("result", result.model_dump(mode="json")))
        except asyncio.CancelledError:
            raise
        except Exception as error:
            household_id = getattr(request.state, "household_id", None)
            actor_email = getattr(request.state, "actor_email", None)
            scope_fields = (
                f"household_id={household_id} actor_email={actor_email}"
                if household_id and actor_email else "scope=system"
            )
            request_id = getattr(request.state, "request_id", "-")
            stack = ";".join(
                f"{frame.name}@{frame.filename}:{frame.lineno}"
                for frame in traceback.extract_tb(error.__traceback__)
            )
            logger.error(
                "Assistant stream failed %s request_id=%s exception_type=%s stack=%s",
                scope_fields,
                request_id,
                type(error).__name__,
                stack.rstrip() or "-",
            )
            await _persist_assistant_stream_failure(
                request,
                duration_ms=round((perf_counter() - stream_started_at) * 1000),
            )
            if replay is not None and session is not None and not replay_completed:
                try:
                    await _release_request_replay(session, replay)
                except Exception:
                    pass
            try:
                _raise_api_error(error)
            except HTTPException as api_error:
                public_response = await public_http_exception_handler(request, api_error)
                public_body = json.loads(public_response.body)
                await events.put(("error", public_body))
            except Exception:
                await events.put(("error", {
                    "code": "internal_error",
                    "message": "Something went wrong. Please try again shortly.",
                    "request_id": getattr(request.state, "request_id", None),
                }))
        finally:
            await events.put(("end", {}))

    async def body() -> AsyncIterator[str]:
        task = asyncio.create_task(run())
        disconnected = False
        try:
            while True:
                if not disconnected and await request.is_disconnected():
                    disconnected = True
                try:
                    event, data = await asyncio.wait_for(events.get(), timeout=0.25)
                except TimeoutError:
                    continue
                if event == "end":
                    break
                if not disconnected:
                    yield f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"
        finally:
            # Keep the replay record and DB session alive until any started operation ends.
            while not task.done():
                try:
                    await asyncio.wait_for(events.get(), timeout=0.25)
                except TimeoutError:
                    continue

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _persist_assistant_stream_failure(request: Request, *, duration_ms: int) -> None:
    """Index an SSE failure whose HTTP response has already started successfully."""
    actor_email = getattr(request.state, "actor_email", None)
    normalized_actor = actor_email.strip().casefold() if isinstance(actor_email, str) else None
    request_id = getattr(request.state, "request_id", None) or "-"
    household_id = getattr(request.state, "household_id", None)
    scope_fields = (
        f"household_id={household_id} actor_email={normalized_actor}"
        if household_id and normalized_actor else "scope=system"
    )
    try:
        async with session_factory() as event_session:
            event_session.add(
                OperationalEvent(
                    service="api",
                    level="ERROR",
                    message="Assistant stream failed after headers",
                    api_path=request.url.path,
                    method=request.method,
                    status_code=200,
                    duration_ms=duration_ms,
                    request_id=request_id,
                    actor_email=normalized_actor,
                )
            )
            await event_session.commit()
    except Exception as error:
        stack = ";".join(
            f"{frame.name}@{frame.filename}:{frame.lineno}"
            for frame in traceback.extract_tb(error.__traceback__)
        )
        logger.error(
            "Assistant stream event persistence failed %s request_id=%s exception_type=%s stack=%s",
            scope_fields,
            request_id,
            type(error).__name__,
            stack or "-",
        )


def _request_hash(payload: AssistantRequest) -> str:
    serialized = json.dumps(payload.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def _key_hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


async def _claim_request_replay(
    session: DatabaseSession, *, auth: CurrentAuth, payload: AssistantRequest, idempotency_key: str
) -> AssistantRequestReplay | AssistantResponse:
    key = idempotency_key.strip()
    if not key or len(key) > 200:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="A valid Idempotency-Key is required.")
    workspace_id = auth.workspace.id
    user_id = auth.user.id
    actor_email = auth.user.email.strip().casefold()
    key_hash, request_hash = _key_hash(key), _request_hash(payload)
    record = AssistantRequestReplay(
        workspace_id=workspace_id,
        requested_by_user_id=user_id,
        idempotency_key_hash=key_hash,
        request_hash=request_hash,
        status="processing",
    )
    session.add(record)
    try:
        await session.commit()
        logger.info(
            "Assistant request replay claimed workspace_id=%s actor_email=%s",
            workspace_id,
            actor_email,
        )
        return record
    except IntegrityError:
        await session.rollback()
    existing = await session.scalar(
        select(AssistantRequestReplay).where(
            AssistantRequestReplay.workspace_id == workspace_id,
            AssistantRequestReplay.requested_by_user_id == user_id,
            AssistantRequestReplay.idempotency_key_hash == key_hash,
        )
    )
    if existing is None:  # Defensive retry boundary after a concurrent transaction rollback.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Assistant request is being processed.")
    if existing.request_hash != request_hash:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Idempotency key was used for a different request.")
    if existing.status == "completed" and existing.response_payload is not None:
        logger.info(
            "Assistant request replay returned workspace_id=%s actor_email=%s",
            workspace_id,
            actor_email,
        )
        return AssistantResponse.model_validate(existing.response_payload)
    raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Assistant request is already being processed.")


async def _complete_request_replay(
    session: DatabaseSession, record: AssistantRequestReplay, response: AssistantResponse
) -> None:
    record.status = "completed"
    # A replay payload would copy the assistant reply into PostgreSQL. Completed
    # retries are rejected safely instead of replaying transcript content.
    record.response_payload = None
    record.completed_at = datetime.now(UTC)
    await session.commit()


async def _release_request_replay(session: DatabaseSession, record: AssistantRequestReplay) -> None:
    await session.delete(record)
    await session.commit()


class UpdateCandidateResponse(BaseModel):
    chunk_id: str
    note_id: str
    name: str
    section_path: list[str] = Field(default_factory=list)
    line_start: int | None = None
    line_end: int | None = None
    excerpt: str


class UpdateCandidateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=20_000)


class GroupApprovalDecisionRequest(BaseModel):
    reviewed_approval_ids: list[str] = Field(min_length=1, max_length=100)
    selected_approval_ids: list[str] = Field(min_length=0, max_length=100)
    decision: str = Field(pattern="^approve_selected_reject_unselected$")


class ApprovalProposalEditRequest(BaseModel):
    content: str | None = Field(default=None, max_length=100_000)
    name: str | None = Field(default=None, max_length=255)
    section: str | None = Field(default=None, max_length=500)


class ProviderCredentialStatus(BaseModel):
    configured: bool


class ProviderCredentialRequest(BaseModel):
    api_key: str = Field(min_length=8, max_length=512)


class LlamaParseCredentialRequest(BaseModel):
    api_key: str = Field(min_length=8, max_length=512)


class LlamaParseCredentialStatus(BaseModel):
    configured: bool


class AvailableModelResponse(BaseModel):
    provider: str
    model: str
    supports_vision: bool
    configured: bool
    enabled: bool


class UserAiPreferencesResponse(BaseModel):
    schema_version: int
    revision: int
    llm: UserLlmPreferences
    ocr: UserOcrPreferences
    available_models: list[AvailableModelResponse]


class ApprovalResponse(BaseModel):
    id: str
    status: str
    operation: str
    target_type: str
    target_id: str
    expected_drive_revision_id: str | None
    proposal: dict[str, object]
    edited_proposal: dict[str, object] | None = None
    edited_at: datetime | None = None
    created_at: datetime
    decided_at: datetime | None
    error_code: str | None
    error_message: str | None
    execution_id: str | None = None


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
        url=value.url,
        verification=value.verification,
    )


def _approval(value: object) -> ApprovalResponse:
    return ApprovalResponse.model_validate(value, from_attributes=True)


def _raise_api_error(error: Exception) -> None:
    if isinstance(error, AssistantNotFoundError | WorkspaceItemNotFoundError):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
    if isinstance(error, AssistantConflictError):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
    if isinstance(error, NoIndexedEvidenceError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "no_matching_evidence", "message": str(error)},
        ) from error
    if isinstance(error, NoWorkspaceEvidenceError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "no_workspace_evidence", "message": str(error)},
        ) from error
    if isinstance(error, AssistantIndexingError):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "source_indexing", "message": str(error)},
        ) from error
    if isinstance(error, AssistantContextLimitError):
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail={"code": "assistant_context_too_large", "message": str(error)},
        ) from error
    if isinstance(error, AssistantCapacityError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={"code": "provider_capacity", "message": str(error)},
        ) from error
    if isinstance(error, AssistantUnsupportedError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "unsupported_action", "message": str(error)},
        ) from error
    if isinstance(error, MissingSupportingCitationsError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "missing_supporting_citations",
                "message": str(error),
            },
        ) from error
    if isinstance(error, NoEnabledEligibleModelError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": error.code, "message": str(error)},
        ) from error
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


async def _user_ai_preferences_response(
    *, session: DatabaseSession, auth: CurrentAuth, operations: AssistantOperations
) -> UserAiPreferencesResponse:
    preferences = parse_user_ai_preferences(auth.user.ai_preferences)
    enabled = enabled_model_map(preferences)
    models = [
        AvailableModelResponse(
            **item,
            enabled=(item["provider"] not in enabled or item["model"] in enabled[item["provider"]]),
        )
        for item in await operations.available_models(session, user=auth.user)
    ]
    return UserAiPreferencesResponse(
        schema_version=preferences.schema_version,
        revision=preferences.revision,
        llm=preferences.llm,
        ocr=preferences.ocr,
        available_models=models,
    )


@router.get("/user/ai-preferences", response_model=UserAiPreferencesResponse)
async def get_user_ai_preferences(
    auth: CurrentAuth, session: DatabaseSession, operations: AssistantOperations
) -> UserAiPreferencesResponse:
    return await _user_ai_preferences_response(session=session, auth=auth, operations=operations)


@router.put("/user/ai-preferences", response_model=UserAiPreferencesResponse)
async def update_user_ai_preferences(
    payload: UserAiPreferences,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
) -> UserAiPreferencesResponse:
    try:
        current = parse_user_ai_preferences(auth.user.ai_preferences)
        if payload.revision != current.revision:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="AI preferences changed in another session. Refresh and try again.",
            )
        preferences = canonicalize_user_ai_preferences(
            payload, available_models=operations.supported_model_map()
        )
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    auth.user.ai_preferences = preferences.model_copy(
        update={"revision": preferences.revision + 1}
    ).model_dump()
    session.add(auth.user)
    await session.commit()
    logger.info(
        "User AI preferences saved workspace_id=%s actor_email=%s",
        auth.workspace.id,
        auth.user.email.strip().casefold(),
    )
    return await _user_ai_preferences_response(session=session, auth=auth, operations=operations)


@router.post("/requests", response_model=AssistantResponse)
async def submit_assistant_request(
    payload: AssistantRequest,
    request: Request,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
    idempotency_key: str = Header(alias="Idempotency-Key"),
) -> AssistantResponse:
    replay = await _claim_request_replay(
        session, auth=auth, payload=payload, idempotency_key=idempotency_key
    )
    if isinstance(replay, AssistantResponse):
        return replay
    try:
        result = await operations.submit(
            session,
            user=auth.user,
            workspace=auth.workspace,
            prompt=payload.prompt,
            add_to_note_answer=payload.add_to_note_answer,
            note_ids=payload.note_ids,
            source_note_ids=payload.source_note_ids,
            attachment_ids=payload.attachment_ids,
            selected_chunk_ids=payload.selected_chunk_ids,
            create_knowledge_scope=payload.knowledge_scope,
            grounding_scope=payload.grounding_scope,
            explicit_route=payload.route,
            response_mode=payload.response_mode,
            conversation_id=payload.conversation_id,
            draft_approval_id=payload.draft_approval_id,
        )
        response = AssistantResponse(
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
        await _complete_request_replay(session, replay, response)
        return response
    except Exception as error:
        await _release_request_replay(session, replay)
        _record_provider_failure(request, error)
        _raise_api_error(error)


@router.post("/requests/stream")
async def submit_assistant_request_stream(
    payload: AssistantRequest,
    request: Request,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
    idempotency_key: str = Header(alias="Idempotency-Key"),
) -> StreamingResponse:
    replay = await _claim_request_replay(
        session, auth=auth, payload=payload, idempotency_key=idempotency_key
    )
    if isinstance(replay, AssistantResponse):
        async def replay_result(_progress: ProgressCallback) -> AssistantResponse:
            return replay

        return await _assistant_event_stream(
            request=request,
            operation=replay_result,
        )

    async def execute(progress: ProgressCallback) -> AssistantResponse:
        result = await operations.submit(
            session,
            user=auth.user,
            workspace=auth.workspace,
            prompt=payload.prompt,
            add_to_note_answer=payload.add_to_note_answer,
            note_ids=payload.note_ids,
            source_note_ids=payload.source_note_ids,
            attachment_ids=payload.attachment_ids,
            selected_chunk_ids=payload.selected_chunk_ids,
            create_knowledge_scope=payload.knowledge_scope,
            grounding_scope=payload.grounding_scope,
            explicit_route=payload.route,
            response_mode=payload.response_mode,
            conversation_id=payload.conversation_id,
            draft_approval_id=payload.draft_approval_id,
            progress=progress,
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

    return await _assistant_event_stream(
        request=request, operation=execute, replay=replay, session=session
    )


@router.post("/requests/updates", response_model=AssistantBatchResponse)
async def submit_selected_note_updates(
    payload: AssistantRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
) -> AssistantBatchResponse:
    try:
        results = await operations.submit_update_flow(
            session,
            user=auth.user,
            workspace=auth.workspace,
            prompt=payload.prompt,
            note_ids=payload.note_ids,
            source_note_ids=payload.source_note_ids,
            attachment_ids=payload.attachment_ids,
            selected_chunk_ids=payload.selected_chunk_ids,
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


@router.post("/requests/updates/stream")
async def submit_selected_note_updates_stream(
    payload: AssistantRequest,
    request: Request,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
) -> StreamingResponse:
    async def execute(progress: ProgressCallback) -> AssistantBatchResponse:
        results = await operations.submit_update_flow(
            session,
            user=auth.user,
            workspace=auth.workspace,
            prompt=payload.prompt,
            note_ids=payload.note_ids,
            source_note_ids=payload.source_note_ids,
            attachment_ids=payload.attachment_ids,
            selected_chunk_ids=payload.selected_chunk_ids,
            progress=progress,
        )
        response = AssistantBatchResponse(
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
        await progress("Ready for review", None, None)
        return response

    return await _assistant_event_stream(request=request, operation=execute)


@router.post("/requests/update-candidates", response_model=list[UpdateCandidateResponse])
async def retrieve_update_candidates(
    payload: UpdateCandidateRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
) -> list[UpdateCandidateResponse]:
    try:
        candidates = await operations.update_candidates(
            session, user=auth.user, workspace=auth.workspace, prompt=payload.prompt
        )
        return [
            UpdateCandidateResponse(
                chunk_id=value.chunk_id,
                note_id=value.note_id,
                name=value.name,
                section_path=list(value.section_path),
                line_start=value.line_start,
                line_end=value.line_end,
                excerpt=value.excerpt,
            )
            for value in candidates
        ]
    except Exception as error:
        _raise_api_error(error)


@router.get("/credentials/llamaparse", response_model=LlamaParseCredentialStatus)
async def llama_parse_credential_status(
    auth: CurrentAuth,
    session: DatabaseSession,
    credentials: AiCredentials,
) -> LlamaParseCredentialStatus:
    return LlamaParseCredentialStatus(
        configured=await credentials.has_llama_parse_key(session, user=auth.user)
    )


@router.put("/credentials/llamaparse", status_code=status.HTTP_204_NO_CONTENT)
async def save_llama_parse_credential(
    payload: LlamaParseCredentialRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    credentials: AiCredentials,
) -> None:
    try:
        await credentials.save_llama_parse_key(session, user=auth.user, api_key=payload.api_key)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error


@router.delete("/credentials/llamaparse", status_code=status.HTTP_204_NO_CONTENT)
async def delete_llama_parse_credential(
    auth: CurrentAuth,
    session: DatabaseSession,
    credentials: AiCredentials,
) -> None:
    await credentials.delete_llama_parse_key(session, user=auth.user)


@router.get("/credentials/{provider}", response_model=ProviderCredentialStatus)
async def provider_credential_status(
    provider: str, auth: CurrentAuth, session: DatabaseSession, credentials: AiCredentials
) -> ProviderCredentialStatus:
    try:
        configured = await credentials.provider_key(session, user=auth.user, provider=provider)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
    return ProviderCredentialStatus(configured=configured is not None)


@router.put("/credentials/{provider}", status_code=status.HTTP_204_NO_CONTENT)
async def save_provider_credential(
    provider: str,
    payload: ProviderCredentialRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    credentials: AiCredentials,
) -> None:
    try:
        await credentials.save_provider_key(
            session, user=auth.user, provider=provider, api_key=payload.api_key
        )
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error


@router.delete("/credentials/{provider}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_provider_credential(
    provider: str, auth: CurrentAuth, session: DatabaseSession, credentials: AiCredentials
) -> None:
    try:
        await credentials.delete_provider_key(session, user=auth.user, provider=provider)
    except ValueError as error:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error


@router.get("/approvals", response_model=list[ApprovalResponse])
async def list_approvals(
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
) -> list[ApprovalResponse]:
    await operations.recover_interrupted_approvals(
        session, user=auth.user, workspace=auth.workspace
    )
    values = await operations.list_approvals(
        session, user=auth.user, workspace=auth.workspace
    )
    return [_approval(value) for value in values]


@router.post("/approvals/group-decision", response_model=list[ApprovalResponse])
async def decide_approval_group(
    payload: GroupApprovalDecisionRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
) -> list[ApprovalResponse]:
    try:
        values = await operations.decide_approval_group(
            session,
            user=auth.user,
            workspace=auth.workspace,
            reviewed_approval_ids=payload.reviewed_approval_ids,
            selected_approval_ids=payload.selected_approval_ids,
        )
        return [_approval(value) for value in values]
    except Exception as error:
        _raise_api_error(error)


@router.patch("/approvals/{approval_id}/proposal", response_model=ApprovalResponse)
async def edit_approval_proposal(
    approval_id: str,
    payload: ApprovalProposalEditRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
) -> ApprovalResponse:
    try:
        if payload.content is None and payload.name is None and payload.section is None:
            raise AssistantError("An editable proposal field is required.")
        return _approval(
            await operations.edit_approval_proposal(
                session,
                user=auth.user,
                workspace=auth.workspace,
                approval_id=approval_id,
                content=payload.content,
                name=payload.name,
                section=payload.section,
            )
        )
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


@router.post("/approvals/{approval_id}/retry", response_model=list[ApprovalResponse])
async def retry_interrupted_approval(
    approval_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: AssistantOperations,
) -> list[ApprovalResponse]:
    try:
        values = await operations.retry_interrupted_approval(
            session,
            user=auth.user,
            workspace=auth.workspace,
            approval_id=approval_id,
        )
        return [_approval(value) for value in values]
    except Exception as error:
        _raise_api_error(error)
