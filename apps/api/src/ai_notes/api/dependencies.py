from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.core.config import get_settings
from ai_notes.core.security import (
    InvalidSessionTokenError,
    SecurityConfigurationError,
    SessionTokenService,
)
from ai_notes.db.models import User, Workspace, WorkspaceMember
from ai_notes.db.session import get_session
from ai_notes.services.onboarding import OnboardingService
from ai_notes.services.workspace import WorkspaceService

bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthContext:
    user: User
    workspace: Workspace


@lru_cache
def get_onboarding_service() -> OnboardingService:
    try:
        return OnboardingService(settings=get_settings())
    except SecurityConfigurationError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error),
        ) from error


@lru_cache
def get_workspace_service() -> WorkspaceService:
    return WorkspaceService(onboarding=get_onboarding_service())


async def get_auth_context(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    session: Annotated[AsyncSession, Depends(get_session)],
) -> AuthContext:
    if credentials is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Sign-in required.")
    settings = get_settings()
    signing_key = (
        settings.session_signing_key.get_secret_value() if settings.session_signing_key else None
    )
    try:
        claims = SessionTokenService(signing_key).decode(credentials.credentials)
    except (InvalidSessionTokenError, SecurityConfigurationError) as error:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session is invalid or expired.",
        ) from error

    user = await session.get(User, str(claims["sub"]))
    if user is None or user.session_version != int(claims["ver"]):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session is invalid.")
    workspace = await session.scalar(
        select(Workspace)
        .join(WorkspaceMember, WorkspaceMember.workspace_id == Workspace.id)
        .where(WorkspaceMember.user_id == user.id)
    )
    if workspace is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Workspace access denied.",
        )
    return AuthContext(user=user, workspace=workspace)


DatabaseSession = Annotated[AsyncSession, Depends(get_session)]
CurrentAuth = Annotated[AuthContext, Depends(get_auth_context)]
Onboarding = Annotated[OnboardingService, Depends(get_onboarding_service)]
WorkspaceOperations = Annotated[WorkspaceService, Depends(get_workspace_service)]
