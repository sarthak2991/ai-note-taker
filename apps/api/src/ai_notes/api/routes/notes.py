from datetime import datetime

from fastapi import APIRouter, Header, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from ai_notes.api.dependencies import CurrentAuth, DatabaseSession, WorkspaceOperations
from ai_notes.integrations.google_drive import DriveItem, GoogleDriveError
from ai_notes.integrations.google_oauth import GoogleOAuthError
from ai_notes.services.onboarding import OnboardingError
from ai_notes.services.workspace import (
    NoteView,
    WorkspaceConflictError,
    WorkspaceContentError,
    WorkspaceItemNotFoundError,
)

router = APIRouter(tags=["notes-and-files"])


class NoteCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    content: str = Field(default="", max_length=5_000_000)
    parent_id: str | None = Field(default=None, max_length=255)


class NoteUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    content: str | None = Field(default=None, max_length=5_000_000)
    parent_id: str | None = Field(default=None, max_length=255)


class NoteResponse(BaseModel):
    id: str
    drive_file_id: str
    name: str
    mime_type: str
    parent_ids: list[str]
    trashed: bool
    modified_at: datetime | None
    revision_id: str | None
    content: str | None = None


class FileResponse(BaseModel):
    drive_file_id: str
    name: str
    mime_type: str
    parent_ids: list[str]
    trashed: bool
    modified_at: datetime | None


class SyncResponse(BaseModel):
    notes_added: int
    attachments_added: int
    items_seen: int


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
        content=note.content,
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
            parent_id=payload.parent_id,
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
                session, user=auth.user, workspace=auth.workspace, note_id=note_id
            )
        )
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
    if payload.name is None and payload.content is None and payload.parent_id is None:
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
                parent_id=payload.parent_id,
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
                trashed=True,
            )
        )
    except Exception as error:
        _raise_api_error(error)


@router.post("/{note_id}/restore", response_model=NoteResponse)
async def restore_note(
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
                trashed=False,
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
    parent_id: str | None = Query(default=None, max_length=255),
) -> FileResponse:
    content = await request.body()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file cannot be empty.")
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 25 MB.")
    try:
        item = await operations.upload_file(
            session,
            user=auth.user,
            workspace=auth.workspace,
            name=x_file_name,
            mime_type=request.headers.get("content-type", "application/octet-stream"),
            content=content,
            parent_id=parent_id,
        )
        return _file_response(item)
    except Exception as error:
        _raise_api_error(error)
