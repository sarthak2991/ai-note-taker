from datetime import datetime

from fastapi import APIRouter, Response, status
from pydantic import BaseModel, Field

from ai_notes.api.dependencies import CurrentAuth, DatabaseSession, WorkspaceOperations
from ai_notes.api.routes.notes import FileResponse, _file_response, _raise_api_error
from ai_notes.db.models import NoteLink

router = APIRouter(tags=["organization"])


class FolderCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    parent_id: str | None = Field(default=None, max_length=255)


class FolderUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    parent_id: str | None = Field(default=None, max_length=255)
    trashed: bool | None = None


class LinkRequest(BaseModel):
    target_note_id: str
    link_type: str = Field(default="related", min_length=1, max_length=30)


class LinkResponse(BaseModel):
    id: str
    source_note_id: str
    target_note_id: str
    link_type: str
    created_at: datetime


class WorkspaceAiSettingsRequest(BaseModel):
    default_create_instruction: str | None = Field(default=None, max_length=10_000)


class WorkspaceAiSettingsResponse(BaseModel):
    default_create_instruction: str | None


def _link_response(link: NoteLink) -> LinkResponse:
    return LinkResponse(
        id=link.id,
        source_note_id=link.source_note_id,
        target_note_id=link.target_note_id,
        link_type=link.link_type,
        created_at=link.created_at,
    )


@router.get("/workspace/ai-settings", response_model=WorkspaceAiSettingsResponse)
async def get_workspace_ai_settings(auth: CurrentAuth) -> WorkspaceAiSettingsResponse:
    return WorkspaceAiSettingsResponse(
        default_create_instruction=auth.workspace.default_create_instruction
    )


@router.put("/workspace/ai-settings", response_model=WorkspaceAiSettingsResponse)
async def update_workspace_ai_settings(
    payload: WorkspaceAiSettingsRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
) -> WorkspaceAiSettingsResponse:
    value = (
        payload.default_create_instruction.strip() if payload.default_create_instruction else None
    )
    auth.workspace.default_create_instruction = value or None
    session.add(auth.workspace)
    await session.commit()
    return WorkspaceAiSettingsResponse(
        default_create_instruction=auth.workspace.default_create_instruction
    )


@router.get("/folders", response_model=list[FileResponse])
async def list_folders(
    auth: CurrentAuth, session: DatabaseSession, operations: WorkspaceOperations
) -> list[FileResponse]:
    try:
        return [
            _file_response(item)
            for item in await operations.list_folders(
                session, user=auth.user, workspace=auth.workspace
            )
        ]
    except Exception as error:
        _raise_api_error(error)


@router.post("/folders", response_model=FileResponse, status_code=status.HTTP_201_CREATED)
async def create_folder(
    payload: FolderCreateRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> FileResponse:
    try:
        return _file_response(
            await operations.create_folder(
                session,
                user=auth.user,
                workspace=auth.workspace,
                name=payload.name,
                parent_id=payload.parent_id,
            )
        )
    except Exception as error:
        _raise_api_error(error)


@router.patch("/folders/{folder_id}", response_model=FileResponse)
async def update_folder(
    folder_id: str,
    payload: FolderUpdateRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> FileResponse:
    try:
        return _file_response(
            await operations.update_folder(
                session,
                user=auth.user,
                workspace=auth.workspace,
                folder_id=folder_id,
                name=payload.name,
                parent_id=payload.parent_id,
                trashed=payload.trashed,
            )
        )
    except Exception as error:
        _raise_api_error(error)


@router.get("/notes/{note_id}/links", response_model=list[LinkResponse])
async def list_links(
    note_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> list[LinkResponse]:
    try:
        return [
            _link_response(value)
            for value in await operations.list_links(
                session, workspace=auth.workspace, note_id=note_id
            )
        ]
    except Exception as error:
        _raise_api_error(error)


@router.post("/notes/{note_id}/links", response_model=LinkResponse)
async def create_link(
    note_id: str,
    payload: LinkRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> LinkResponse:
    try:
        return _link_response(
            await operations.create_link(
                session,
                user=auth.user,
                workspace=auth.workspace,
                source_note_id=note_id,
                target_note_id=payload.target_note_id,
                link_type=payload.link_type,
            )
        )
    except Exception as error:
        _raise_api_error(error)


@router.delete("/links/{link_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_link(
    link_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> Response:
    try:
        await operations.delete_link(
            session, user=auth.user, workspace=auth.workspace, link_id=link_id
        )
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except Exception as error:
        _raise_api_error(error)
