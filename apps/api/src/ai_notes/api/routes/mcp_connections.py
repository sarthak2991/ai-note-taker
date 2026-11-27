"""Website control plane for manually configured MCP connections."""

from datetime import datetime

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from ai_notes.api.dependencies import CurrentAuth, DatabaseSession
from ai_notes.core.config import get_settings
from ai_notes.db.models import McpPersonalAccessToken
from ai_notes.services.mcp_auth import McpAuthenticationError, McpPrincipalService

router = APIRouter(tags=["mcp-connections"])


class McpConnectionResponse(BaseModel):
    id: str
    label: str
    token_prefix: str
    scopes: list[str]
    expires_at: datetime | None
    revoked_at: datetime | None


class McpTokenCreateRequest(BaseModel):
    label: str = Field(min_length=1, max_length=100)
    expires_in_days: int | None = Field(default=None, ge=1, le=365)


class McpTokenCreateResponse(McpConnectionResponse):
    token: str


@router.get("/connections", response_model=list[McpConnectionResponse])
async def list_mcp_connections(
    auth: CurrentAuth, session: DatabaseSession
) -> list[McpConnectionResponse]:
    records = list(
        await session.scalars(
            select(McpPersonalAccessToken)
            .where(
                McpPersonalAccessToken.workspace_id == auth.workspace.id,
                McpPersonalAccessToken.requested_by_user_id == auth.user.id,
            )
            .order_by(McpPersonalAccessToken.created_at.desc())
        )
    )
    return [_response(record) for record in records]


@router.post(
    "/connections", response_model=McpTokenCreateResponse, status_code=status.HTTP_201_CREATED
)
async def create_mcp_connection(
    payload: McpTokenCreateRequest, auth: CurrentAuth, session: DatabaseSession
) -> McpTokenCreateResponse:
    try:
        record, token = await McpPrincipalService(settings=get_settings()).issue_personal_token(
            session,
            user=auth.user,
            workspace=auth.workspace,
            label=payload.label,
            expires_in_days=payload.expires_in_days,
        )
        await session.commit()
    except McpAuthenticationError as error:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
    return McpTokenCreateResponse(**_response(record).model_dump(), token=token)


@router.delete("/connections/{connection_id}", status_code=status.HTTP_204_NO_CONTENT)
async def revoke_mcp_connection(
    connection_id: str, auth: CurrentAuth, session: DatabaseSession
) -> None:
    record = await session.scalar(
        select(McpPersonalAccessToken).where(
            McpPersonalAccessToken.id == connection_id,
            McpPersonalAccessToken.workspace_id == auth.workspace.id,
            McpPersonalAccessToken.requested_by_user_id == auth.user.id,
        )
    )
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Connection not found.")
    record.revoked_at = datetime.now().astimezone()
    await session.commit()


def _response(record: McpPersonalAccessToken) -> McpConnectionResponse:
    return McpConnectionResponse(
        id=record.id,
        label=record.label,
        token_prefix=record.token_prefix,
        scopes=record.scopes.split(),
        expires_at=record.expires_at,
        revoked_at=record.revoked_at,
    )
