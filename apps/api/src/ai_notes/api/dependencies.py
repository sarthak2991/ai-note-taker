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
    TokenCipher,
)
from ai_notes.db.models import User, Workspace, WorkspaceMember
from ai_notes.db.session import get_session
from ai_notes.integrations.generative_ai import GroqChatProvider
from ai_notes.services.ai_credentials import AiCredentialService
from ai_notes.services.assistant import AssistantService
from ai_notes.services.assistant_router import AssistantQueryRouter
from ai_notes.services.embedding_router import (
    LocalNotesEmbeddingRouter,
    SentenceTransformerEmbeddingEncoder,
)
from ai_notes.services.ingestion import IngestionService
from ai_notes.services.onboarding import OnboardingService
from ai_notes.services.retrieval import ChunkEmbeddingService, RetrievalService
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
    settings = get_settings()
    try:
        embeddings = ChunkEmbeddingService(
            encoder=SentenceTransformerEmbeddingEncoder(settings.assistant_embedding_model_path),
            model_name=settings.content_embedding_model_name,
            model_revision=settings.content_embedding_model_revision,
        )
    except (FileNotFoundError, RuntimeError):
        embeddings = None
    return WorkspaceService(
        onboarding=get_onboarding_service(), ingestion=IngestionService(embeddings=embeddings)
    )


@lru_cache
def get_retrieval_service() -> RetrievalService | None:
    settings = get_settings()
    try:
        return RetrievalService(
            encoder=SentenceTransformerEmbeddingEncoder(settings.assistant_embedding_model_path),
            model_name=settings.content_embedding_model_name,
            model_revision=settings.content_embedding_model_revision,
        )
    except (FileNotFoundError, RuntimeError):
        return None


@lru_cache
def get_ai_credential_service() -> AiCredentialService:
    settings = get_settings()
    key = (
        settings.token_encryption_key.get_secret_value()
        if settings.token_encryption_key
        else None
    )
    return AiCredentialService(cipher=TokenCipher(key))


def get_assistant_router() -> AssistantQueryRouter:
    settings = get_settings()
    try:
        semantic_router = LocalNotesEmbeddingRouter(
            artifact_path=settings.assistant_embedding_artifact_path,
            encoder=SentenceTransformerEmbeddingEncoder(settings.assistant_embedding_model_path),
            minimum_score=settings.assistant_embedding_minimum_score,
            minimum_margin=settings.assistant_embedding_minimum_margin,
        )
    except (FileNotFoundError, RuntimeError, ValueError):
        semantic_router = None
    return AssistantQueryRouter(semantic_router)


@lru_cache
def get_assistant_service() -> AssistantService:
    settings = get_settings()
    return AssistantService(
        workspace_service=get_workspace_service(),
        provider=GroqChatProvider(
            api_key=settings.groq_api_key.get_secret_value() if settings.groq_api_key else None,
            models=settings.groq_models,
            base_url=settings.groq_base_url,
            timeout_seconds=settings.groq_timeout_seconds,
        ),
        router=get_assistant_router(),
        credential_service=get_ai_credential_service(),
        max_context_characters=settings.assistant_max_context_characters,
        retrieval_service=get_retrieval_service(),
        retrieval_limit=settings.content_retrieval_limit,
    )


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
AssistantOperations = Annotated[AssistantService, Depends(get_assistant_service)]
AiCredentials = Annotated[AiCredentialService, Depends(get_ai_credential_service)]
