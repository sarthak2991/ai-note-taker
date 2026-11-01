from datetime import datetime

from fastapi import APIRouter, Response, status
from pydantic import BaseModel, Field

from ai_notes.api.dependencies import CurrentAuth, DatabaseSession, WorkspaceOperations
from ai_notes.api.routes.notes import FileResponse, _file_response, _raise_api_error
from ai_notes.db.models import NoteLink, Rule, Tag, Topic

router = APIRouter(tags=["organization-and-rules"])


class FolderCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    parent_id: str | None = Field(default=None, max_length=255)


class FolderUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    parent_id: str | None = Field(default=None, max_length=255)
    trashed: bool | None = None


class TopicRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    parent_topic_id: str | None = None


class TopicUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    parent_topic_id: str | None = None


class TopicResponse(BaseModel):
    id: str
    name: str
    parent_topic_id: str | None
    created_at: datetime


class TagRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class TagResponse(BaseModel):
    id: str
    name: str
    created_at: datetime


class AssignmentRequest(BaseModel):
    ids: list[str] = Field(max_length=100)


class LinkRequest(BaseModel):
    target_note_id: str
    link_type: str = Field(default="related", min_length=1, max_length=30)


class LinkResponse(BaseModel):
    id: str
    source_note_id: str
    target_note_id: str
    link_type: str
    created_at: datetime


class RuleCreateRequest(BaseModel):
    scope_type: str = Field(pattern="^(global|folder|note)$")
    scope_id: str | None = None
    operation: str = Field(min_length=1, max_length=30)
    # Retained for backward compatibility; rule text is always combined for AI writes.
    effect: str = Field(default="instruction", pattern="^(instruction|allow|deny)$")
    instruction: str = Field(min_length=1, max_length=10_000)
    priority: int = Field(default=0, ge=-10_000, le=10_000)


class RuleUpdateRequest(BaseModel):
    instruction: str | None = Field(default=None, min_length=1, max_length=10_000)
    priority: int | None = Field(default=None, ge=-10_000, le=10_000)
    enabled: bool | None = None


class RuleResponse(BaseModel):
    id: str
    scope_type: str
    scope_id: str | None
    operation: str
    effect: str
    instruction: str
    priority: int
    enabled: bool
    version: int


class WorkspaceAiSettingsRequest(BaseModel):
    default_create_instruction: str | None = Field(default=None, max_length=10_000)


class WorkspaceAiSettingsResponse(BaseModel):
    default_create_instruction: str | None


def _topic_response(topic: Topic) -> TopicResponse:
    return TopicResponse(
        id=topic.id,
        name=topic.name,
        parent_topic_id=topic.parent_topic_id,
        created_at=topic.created_at,
    )


def _tag_response(tag: Tag) -> TagResponse:
    return TagResponse(id=tag.id, name=tag.name, created_at=tag.created_at)


def _link_response(link: NoteLink) -> LinkResponse:
    return LinkResponse(
        id=link.id,
        source_note_id=link.source_note_id,
        target_note_id=link.target_note_id,
        link_type=link.link_type,
        created_at=link.created_at,
    )


def _rule_response(rule: Rule) -> RuleResponse:
    return RuleResponse(
        id=rule.id,
        scope_type=rule.scope_type,
        scope_id=rule.scope_id,
        operation=rule.operation,
        effect=rule.effect,
        instruction=rule.instruction,
        priority=rule.priority,
        enabled=rule.enabled,
        version=rule.version,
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


@router.get("/topics", response_model=list[TopicResponse])
async def list_topics(
    auth: CurrentAuth, session: DatabaseSession, operations: WorkspaceOperations
) -> list[TopicResponse]:
    topics = await operations.list_topics(session, auth.workspace)
    return [_topic_response(value) for value in topics]


@router.post("/topics", response_model=TopicResponse, status_code=status.HTTP_201_CREATED)
async def create_topic(
    payload: TopicRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> TopicResponse:
    try:
        return _topic_response(
            await operations.create_topic(
                session,
                user=auth.user,
                workspace=auth.workspace,
                name=payload.name,
                parent_topic_id=payload.parent_topic_id,
            )
        )
    except Exception as error:
        _raise_api_error(error)


@router.patch("/topics/{topic_id}", response_model=TopicResponse)
async def update_topic(
    topic_id: str,
    payload: TopicUpdateRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> TopicResponse:
    try:
        return _topic_response(
            await operations.update_topic(
                session,
                user=auth.user,
                workspace=auth.workspace,
                topic_id=topic_id,
                name=payload.name,
                parent_topic_id=payload.parent_topic_id,
            )
        )
    except Exception as error:
        _raise_api_error(error)


@router.delete("/topics/{topic_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_topic(
    topic_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> Response:
    try:
        await operations.update_topic(
            session,
            user=auth.user,
            workspace=auth.workspace,
            topic_id=topic_id,
            delete_topic=True,
        )
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except Exception as error:
        _raise_api_error(error)


@router.get("/tags", response_model=list[TagResponse])
async def list_tags(
    auth: CurrentAuth, session: DatabaseSession, operations: WorkspaceOperations
) -> list[TagResponse]:
    return [_tag_response(value) for value in await operations.list_tags(session, auth.workspace)]


@router.post("/tags", response_model=TagResponse, status_code=status.HTTP_201_CREATED)
async def create_tag(
    payload: TagRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> TagResponse:
    try:
        return _tag_response(
            await operations.create_tag(
                session, user=auth.user, workspace=auth.workspace, name=payload.name
            )
        )
    except Exception as error:
        _raise_api_error(error)


@router.delete("/tags/{tag_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_tag(
    tag_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> Response:
    try:
        await operations.delete_tag(
            session, user=auth.user, workspace=auth.workspace, tag_id=tag_id
        )
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except Exception as error:
        _raise_api_error(error)


@router.put("/notes/{note_id}/topics", status_code=status.HTTP_204_NO_CONTENT)
async def assign_topics(
    note_id: str,
    payload: AssignmentRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> Response:
    try:
        await operations.set_note_topics(
            session,
            user=auth.user,
            workspace=auth.workspace,
            note_id=note_id,
            topic_ids=payload.ids,
        )
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except Exception as error:
        _raise_api_error(error)


@router.put("/notes/{note_id}/tags", status_code=status.HTTP_204_NO_CONTENT)
async def assign_tags(
    note_id: str,
    payload: AssignmentRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> Response:
    try:
        await operations.set_note_tags(
            session,
            user=auth.user,
            workspace=auth.workspace,
            note_id=note_id,
            tag_ids=payload.ids,
        )
        return Response(status_code=status.HTTP_204_NO_CONTENT)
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


@router.get("/rules", response_model=list[RuleResponse])
async def list_rules(
    auth: CurrentAuth, session: DatabaseSession, operations: WorkspaceOperations
) -> list[RuleResponse]:
    return [_rule_response(value) for value in await operations.list_rules(session, auth.workspace)]


@router.post("/rules", response_model=RuleResponse, status_code=status.HTTP_201_CREATED)
async def create_rule(
    payload: RuleCreateRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> RuleResponse:
    try:
        return _rule_response(
            await operations.create_rule(
                session,
                user=auth.user,
                workspace=auth.workspace,
                scope_type=payload.scope_type,
                scope_id=payload.scope_id,
                operation=payload.operation,
                effect=payload.effect,
                instruction=payload.instruction,
                priority=payload.priority,
            )
        )
    except Exception as error:
        _raise_api_error(error)


@router.patch("/rules/{rule_id}", response_model=RuleResponse)
async def update_rule(
    rule_id: str,
    payload: RuleUpdateRequest,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> RuleResponse:
    try:
        return _rule_response(
            await operations.update_rule(
                session,
                user=auth.user,
                workspace=auth.workspace,
                rule_id=rule_id,
                instruction=payload.instruction,
                priority=payload.priority,
                enabled=payload.enabled,
            )
        )
    except Exception as error:
        _raise_api_error(error)


@router.delete("/rules/{rule_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_rule(
    rule_id: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> Response:
    try:
        await operations.delete_rule(
            session, user=auth.user, workspace=auth.workspace, rule_id=rule_id
        )
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    except Exception as error:
        _raise_api_error(error)


@router.get("/notes/{note_id}/rules/{operation}", response_model=list[RuleResponse])
async def resolve_rules(
    note_id: str,
    operation: str,
    auth: CurrentAuth,
    session: DatabaseSession,
    operations: WorkspaceOperations,
) -> list[RuleResponse]:
    try:
        return [
            _rule_response(value)
            for value in await operations.resolve_rules(
                session,
                workspace=auth.workspace,
                note_id=note_id,
                operation=operation,
            )
        ]
    except Exception as error:
        _raise_api_error(error)
