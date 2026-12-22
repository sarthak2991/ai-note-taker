import asyncio
import logging
from datetime import datetime
from pathlib import PurePath

from ai_kit.documents import MAX_DOCUMENT_BYTES, TEXT_MIME_TYPES, DocumentConversionError, extract_native_text
from fastapi import APIRouter, Header, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from ai_notes.api.dependencies import CurrentAuth, DatabaseSession, WorkspaceOperations
from ai_notes.integrations.google_drive import DriveItem, GoogleDriveError
from ai_notes.integrations.google_oauth import GoogleOAuthError
from ai_notes.services.onboarding import OnboardingError
from ai_notes.services.workspace import (
    AttachmentContentView,
    AttachmentView,
    NoteConversationView,
    NoteView,
    OperationMetrics,
    WorkspaceConflictError,
    WorkspaceContentError,
    WorkspaceItemNotFoundError,
)

router = APIRouter(tags=["notes-and-files"])
logger = logging.getLogger(__name__)


class NoteCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    content: str = Field(default="", max_length=5_000_000)
    knowledge_scope: str | None = Field(default=None, pattern="^(personal|global)$")


class NoteUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    content: str | None = Field(default=None, max_length=5_000_000)


class NoteResponse(BaseModel):
    id: str
    drive_file_id: str
    name: str
    mime_type: str
    parent_ids: list[str]
    trashed: bool
    modified_at: datetime | None
    revision_id: str | None
    knowledge_scope: str
    scope_folder_id: str | None
    content: str | None = None
    extraction_status: str | None = None
    extraction_error_code: str | None = None


class ConversationMessageResponse(BaseModel):
    id: str
    role: str
    content: str
    created_at: datetime


class NoteConversationResponse(BaseModel):
    id: str
    title: str | None
    created_at: datetime
    updated_at: datetime
    messages: list[ConversationMessageResponse]


class FileResponse(BaseModel):
    drive_file_id: str
    name: str
    mime_type: str
    parent_ids: list[str]
    trashed: bool
    modified_at: datetime | None


class FileExtractPreviewResponse(BaseModel):
    name: str
    mime_type: str
    content: str


class AttachmentResponse(BaseModel):
    id: str
    drive_file_id: str
    name: str
    mime_type: str
    trashed: bool
    modified_at: datetime | None
    revision_id: str | None
    knowledge_scope: str
    scope_folder_id: str | None
    extraction_status: str | None = None
    extraction_error_code: str | None = None


class AttachmentContentResponse(AttachmentResponse):
    content: str | None = None


class DriveImportRequest(BaseModel):
    drive_file_id: str = Field(min_length=1, max_length=255)
    knowledge_scope: str | None = Field(default=None, pattern="^(personal|global)$")


class SyncResponse(BaseModel):
    notes_added: int
    attachments_added: int
    notes_updated: int
    attachments_updated: int
    items_seen: int


class OperationMetricsResponse(BaseModel):
    total_jobs: int
    indexed_jobs: int
    pending_jobs: int
    extracting_jobs: int
    retryable_failures: int
    permanent_failures: int
    unsupported_jobs: int
    total_attempts: int


def _note_response(note: NoteView) -> NoteResponse:
    return NoteResponse(
        id=note.id,
        drive_file_id=note.drive_file_id,
        name=note.name,
        mime_type=note.mime_type,
        parent_ids=list(note.parent_ids),
        trashed=note.trashed,
        modified_at=note.modified_at,
        revision_id=note.revision_id,
        knowledge_scope=note.knowledge_scope,
        scope_folder_id=note.scope_folder_id,
        content=note.content,
        extraction_status=note.extraction_status,
        extraction_error_code=note.extraction_error_code,
    )


def _file_response(item: DriveItem) -> FileResponse:
    return FileResponse(
        drive_file_id=item.id,
        name=item.name,
        mime_type=item.mime_type,
        parent_ids=list(item.parent_ids),
        trashed=item.trashed,
        modified_at=item.modified_at,
    )


def _attachment_response(attachment: AttachmentView) -> AttachmentResponse:
    return AttachmentResponse.model_validate(attachment, from_attributes=True)


def _attachment_content_response(attachment: AttachmentContentView) -> AttachmentContentResponse:
    return AttachmentContentResponse(
        id=attachment.id,
        drive_file_id=attachment.drive_file_id,
        name=attachment.name,
        mime_type=attachment.mime_type,
        trashed=attachment.trashed,
        modified_at=attachment.modified_at,
        revision_id=attachment.revision_id,
        knowledge_scope=attachment.knowledge_scope,
        scope_folder_id=attachment.scope_folder_id,
        extraction_status=attachment.extraction_status,
        extraction_error_code=attachment.extraction_error_code,
        content=attachment.content,
    )


def _raise_api_error(error: Exception) -> None:
    if isinstance(error, WorkspaceItemNotFoundError):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
    if isinstance(error, WorkspaceConflictError):
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
    if isinstance(error, WorkspaceContentError | OnboardingError):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    if isinstance(error, GoogleDriveError | GoogleOAuthError):
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(error)) from error
    raise error


@router.post("", response_model=NoteResponse, status_code=status.HTTP_201_CREATED)
async def create_note(
    payload: NoteCreateRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> NoteResponse:
    try:
        note = await operations.create_note(
            session,
            user=auth.user,
            workspace=auth.workspace,
            name=payload.name,
            content=payload.content,
            knowledge_scope=payload.knowledge_scope,
        )
        return _note_response(note)
    except Exception as error:
        _raise_api_error(error)


@router.get("", response_model=list[NoteResponse])
async def list_notes(
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
    include_trashed: bool = False,
) -> list[NoteResponse]:
    try:
        notes = await operations.list_notes(
            session,
            user=auth.user,
            workspace=auth.workspace,
            include_trashed=include_trashed,
        )
        return [_note_response(note) for note in notes]
    except Exception as error:
        _raise_api_error(error)


@router.get("/attachments", response_model=list[AttachmentResponse])
async def list_attachments(
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
    include_trashed: bool = False,
) -> list[AttachmentResponse]:
    try:
        attachments = await operations.list_attachments(
            session,
            user=auth.user,
            workspace=auth.workspace,
            include_trashed=include_trashed,
        )
        return [_attachment_response(attachment) for attachment in attachments]
    except Exception as error:
        _raise_api_error(error)


@router.post("/attachments/{attachment_id}/reindex", response_model=AttachmentResponse)
async def reindex_attachment(
    attachment_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> AttachmentResponse:
    try:
        attachment = await operations.reindex_attachment(
            session,
            user=auth.user,
            workspace=auth.workspace,
            attachment_id=attachment_id,
        )
        return _attachment_response(attachment)
    except Exception as error:
        _raise_api_error(error)


@router.get(
    "/attachments/{attachment_id}",
    response_model=AttachmentContentResponse,
)
async def get_attachment_content(
    attachment_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> AttachmentContentResponse:
    try:
        content = await operations.get_attachment_content(
            session,
            user=auth.user,
            workspace=auth.workspace,
            attachment_id=attachment_id,
        )
        return _attachment_content_response(content)
    except Exception as error:
        _raise_api_error(error)


@router.get(
    "/attachments/{attachment_id}/conversations",
    response_model=list[NoteConversationResponse],
)
async def list_attachment_conversations(
    attachment_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> list[NoteConversationResponse]:
    try:
        conversations: list[NoteConversationView] = await operations.list_attachment_conversations(
            session,
            user=auth.user,
            workspace=auth.workspace,
            attachment_id=attachment_id,
        )
        return [
            NoteConversationResponse.model_validate(value, from_attributes=True)
            for value in conversations
        ]
    except Exception as error:
        _raise_api_error(error)


@router.get("/operations/metrics", response_model=OperationMetricsResponse)
async def get_operation_metrics(
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> OperationMetricsResponse:
    try:
        metrics: OperationMetrics = await operations.operation_metrics(
            session, user=auth.user, workspace=auth.workspace
        )
        return OperationMetricsResponse.model_validate(metrics, from_attributes=True)
    except Exception as error:
        _raise_api_error(error)


@router.get("/{note_id}", response_model=NoteResponse)
async def get_note(
    note_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> NoteResponse:
    try:
        return _note_response(
            await operations.get_note(
                session,
                user=auth.user,
                workspace=auth.workspace,
                note_id=note_id,
            )
        )
    except Exception as error:
        _raise_api_error(error)


@router.post("/{note_id}/reindex", response_model=NoteResponse)
async def reindex_note(
    note_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> NoteResponse:
    try:
        note = await operations.reindex_note(
            session,
            user=auth.user,
            workspace=auth.workspace,
            note_id=note_id,
        )
        return _note_response(note)
    except Exception as error:
        _raise_api_error(error)


@router.get("/{note_id}/conversations", response_model=list[NoteConversationResponse])
async def list_note_conversations(
    note_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> list[NoteConversationResponse]:
    try:
        conversations: list[NoteConversationView] = await operations.list_note_conversations(
            session,
            user=auth.user,
            workspace=auth.workspace,
            note_id=note_id,
        )
        return [NoteConversationResponse.model_validate(value, from_attributes=True) for value in conversations]
    except Exception as error:
        _raise_api_error(error)


@router.patch("/{note_id}", response_model=NoteResponse)
async def update_note(
    note_id: str,
    payload: NoteUpdateRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> NoteResponse:
    if payload.name is None and payload.content is None:
        raise HTTPException(status_code=400, detail="At least one note change is required.")
    try:
        return _note_response(
            await operations.update_note(
                session,
                user=auth.user,
                workspace=auth.workspace,
                note_id=note_id,
                name=payload.name,
                content=payload.content,
            )
        )
    except Exception as error:
        _raise_api_error(error)


@router.delete("/{note_id}", response_model=NoteResponse)
async def trash_note(
    note_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> NoteResponse:
    try:
        return _note_response(
            await operations.set_note_trashed(
                session,
                user=auth.user,
                workspace=auth.workspace,
                note_id=note_id,
            )
        )
    except Exception as error:
        _raise_api_error(error)


@router.post("/sync/manual", response_model=SyncResponse)
async def synchronize_notes(
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> SyncResponse:
    try:
        result = await operations.sync(
            session, user=auth.user, workspace=auth.workspace
        )
        return SyncResponse(
            notes_added=result.notes_added,
            attachments_added=result.attachments_added,
            notes_updated=result.notes_updated,
            attachments_updated=result.attachments_updated,
            items_seen=result.items_seen,
        )
    except Exception as error:
        _raise_api_error(error)


@router.post("/files/upload", response_model=FileResponse, status_code=status.HTTP_201_CREATED)
async def upload_file(
    request: Request,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
    x_file_name: str = Header(min_length=1, max_length=255),
    knowledge_scope: str | None = Query(
        default=None, pattern="^(personal|global)$"
    ),
) -> FileResponse:
    content = await request.body()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file cannot be empty.")
    if len(content) > MAX_DOCUMENT_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 25 MB.")
    try:
        item = await operations.upload_file(
            session,
            user=auth.user,
            workspace=auth.workspace,
            name=x_file_name,
            mime_type=request.headers.get("content-type", "application/octet-stream"),
            content=content,
            knowledge_scope=knowledge_scope,
        )
        return _file_response(item)
    except Exception as error:
        _raise_api_error(error)


@router.post("/files/extract-preview", response_model=FileExtractPreviewResponse)
async def extract_file_preview(
    request: Request,
    auth: CurrentAuth,
    session: DatabaseSession,
    x_file_name: str = Header(min_length=1, max_length=255),
) -> FileExtractPreviewResponse:
    """Extract a draft source in memory without creating a Drive or index record."""
    raw = await request.body()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file cannot be empty.")
    if len(raw) > MAX_DOCUMENT_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 25 MB.")
    mime_type = request.headers.get("content-type", "application/octet-stream")
    mime_type = mime_type.split(";", 1)[0].strip().lower()
    filename = PurePath(x_file_name.replace("\\", "/")).name.strip() or "Untitled"
    if not filename.lower().endswith((".md", ".txt")) or mime_type not in TEXT_MIME_TYPES:
        logger.info(
            "Draft source extraction rejected household_id=%s actor_email=%s source_mime=%s",
            auth.workspace.id,
            auth.user.email.strip().casefold(),
            mime_type,
        )
        raise HTTPException(status_code=400, detail="This file type does not support extraction.")

    try:
        extract_native_text(raw, mime_type=mime_type)
        content = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError as error:
        raise HTTPException(status_code=400, detail="The text file encoding is not supported.") from error
    except DocumentConversionError as error:
        raise HTTPException(status_code=400, detail="This file could not be extracted.") from error
    if len(content) > 5_000_000:
        raise HTTPException(status_code=413, detail="Extracted text exceeds the note size limit.")
    logger.info(
        "Draft source extraction completed household_id=%s actor_email=%s source_mime=%s",
        auth.workspace.id,
        auth.user.email.strip().casefold(),
        mime_type,
    )
    return FileExtractPreviewResponse(name=filename, mime_type=mime_type, content=content)


@router.post(
    "/files/import", response_model=AttachmentResponse, status_code=status.HTTP_201_CREATED
)
async def import_drive_file(
    payload: DriveImportRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> AttachmentResponse:
    try:
        attachment = await operations.import_drive_file(
            session,
            user=auth.user,
            workspace=auth.workspace,
            drive_file_id=payload.drive_file_id,
            knowledge_scope=payload.knowledge_scope,
        )
        return _attachment_response(attachment)
    except Exception as error:
        _raise_api_error(error)
