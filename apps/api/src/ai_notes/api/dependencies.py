from dataclasses import dataclass
from functools import lru_cache
from hmac import compare_digest
from typing import Annotated

from ai_kit.embeddings import SentenceTransformerEmbeddingEncoder
from fastapi import Depends, HTTPException, Request, status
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
from ai_notes.integrations.generative_ai import BestFitGenerativeAiProvider, GroqChatProvider
from ai_notes.services.ai_credentials import AiCredentialService
from ai_notes.services.assistant import AssistantService
from ai_notes.services.chunk_cards import CardContextBuilder, CrossEncoderChunkReranker
from ai_notes.services.docker_operations import DockerOperationsService
from ai_notes.services.ingestion import IngestionService
from ai_notes.services.llm_audit import LlmAuditService
from ai_notes.services.onboarding import OnboardingService
from ai_notes.services.provider_quota import ProviderQuotaService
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
            encoder=SentenceTransformerEmbeddingEncoder(settings.content_embedding_model_path),
            model_name=settings.content_embedding_model_name,
            model_revision=settings.content_embedding_model_revision,
        )
    except (FileNotFoundError, RuntimeError):
        embeddings = None
    return WorkspaceService(
        onboarding=get_onboarding_service(),
        ingestion=IngestionService(embeddings=embeddings),
    )


@lru_cache
def get_retrieval_service() -> RetrievalService | None:
    settings = get_settings()
    try:
        return RetrievalService(
            encoder=SentenceTransformerEmbeddingEncoder(settings.content_embedding_model_path),
            model_name=settings.content_embedding_model_name,
            model_revision=settings.content_embedding_model_revision,
        )
    except (FileNotFoundError, RuntimeError):
        return None


@lru_cache
@lru_cache
def get_ai_credential_service() -> AiCredentialService:
    settings = get_settings()
    key = (
        settings.token_encryption_key.get_secret_value() if settings.token_encryption_key else None
    )
    return AiCredentialService(cipher=TokenCipher(key))


@lru_cache
def get_llm_audit_service() -> LlmAuditService:
    settings = get_settings()
    key = (
        settings.token_encryption_key.get_secret_value()
        if settings.token_encryption_key
        else None
    )
    return LlmAuditService(
        enabled=settings.llm_audit_enabled,
        cipher=TokenCipher(key) if settings.llm_audit_enabled else None,
    )


@lru_cache
def get_provider_quota_service() -> ProviderQuotaService:
    settings = get_settings()
    key = (
        settings.token_encryption_key.get_secret_value()
        if settings.token_encryption_key
        else None
    )
    if not key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Token encryption key is required for provider quota tracking.",
        )
    return ProviderQuotaService(fingerprint_secret=key)


@lru_cache
def get_assistant_service() -> AssistantService:
    settings = get_settings()
    dispatcher = BestFitGenerativeAiProvider(
        [
            GroqChatProvider(
                api_key=None,
                models=settings.groq_models,
                base_url=settings.groq_base_url,
                timeout_seconds=settings.groq_timeout_seconds,
                max_completion_tokens=settings.assistant_max_completion_tokens,
                tokens_per_minute=settings.groq_free_tokens_per_minute,
                requests_per_minute=settings.groq_free_requests_per_minute,
                tokens_per_day=settings.groq_free_tokens_per_day,
                requests_per_day=settings.groq_free_requests_per_day,
                provider_name="groq",
            ),
            GroqChatProvider(
                api_key=None,
                models=settings.groq_vision_models,
                base_url=settings.groq_base_url,
                timeout_seconds=settings.groq_timeout_seconds,
                max_completion_tokens=settings.assistant_vision_max_completion_tokens,
                tokens_per_minute=settings.groq_free_tokens_per_minute,
                requests_per_minute=settings.groq_free_requests_per_minute,
                tokens_per_day=settings.groq_free_tokens_per_day,
                requests_per_day=settings.groq_free_requests_per_day,
                provider_name="groq",
                supports_vision=True,
            ),
            GroqChatProvider(
                api_key=None,
                models=settings.nvidia_ingestion_models,
                base_url=settings.nvidia_ingestion_base_url,
                timeout_seconds=settings.groq_timeout_seconds,
                max_completion_tokens=settings.assistant_max_completion_tokens,
                tokens_per_minute=settings.nvidia_ingestion_tokens_per_minute,
                requests_per_minute=settings.nvidia_ingestion_requests_per_minute,
                requests_per_day=settings.nvidia_ingestion_requests_per_day,
                provider_name="nvidia_nim",
                supports_vision=True,
            ),
            GroqChatProvider(
                api_key=None,
                models=settings.openrouter_ingestion_models,
                base_url=settings.openrouter_ingestion_base_url,
                timeout_seconds=settings.groq_timeout_seconds,
                max_completion_tokens=settings.assistant_max_completion_tokens,
                tokens_per_minute=settings.openrouter_ingestion_tokens_per_minute,
                requests_per_minute=settings.openrouter_ingestion_requests_per_minute,
                requests_per_day=settings.openrouter_ingestion_requests_per_day,
                provider_name="openrouter",
                supports_vision=True,
            ),
            GroqChatProvider(
                api_key=None,
                models=settings.gemini_ingestion_models,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                timeout_seconds=settings.groq_timeout_seconds,
                max_completion_tokens=settings.assistant_max_completion_tokens,
                context_window_tokens=1_000_000,
                tokens_per_minute=settings.gemini_ingestion_tokens_per_minute,
                requests_per_minute=settings.gemini_ingestion_requests_per_minute,
                requests_per_day=settings.gemini_ingestion_requests_per_day,
                provider_name="gemini",
                supports_vision=True,
            ),
        ],
        quota_service=get_provider_quota_service(),
    )
    return AssistantService(
        workspace_service=get_workspace_service(),
        provider=dispatcher,
        vision_provider=dispatcher,
        credential_service=get_ai_credential_service(),
        max_context_characters=settings.assistant_max_context_characters,
        retrieval_service=get_retrieval_service(),
        retrieval_limit=settings.content_retrieval_limit,
        qa_post_rrf_cosine_threshold=settings.qa_post_rrf_cosine_threshold,
        rule_context_characters=settings.assistant_rule_context_characters,
        card_context_builder=CardContextBuilder(
            provider_name="groq",
            model=settings.groq_models,
            cluster_similarity_threshold=settings.create_cluster_similarity_threshold,
            chunk_similarity_threshold=settings.create_chunk_similarity_threshold,
            reranker=CrossEncoderChunkReranker(settings.create_cross_encoder_model_path),
            rerank_retention_fraction=settings.create_rerank_retention_fraction,
        ),
        create_target_total_tokens=settings.create_target_total_tokens,
        create_reserved_completion_tokens=settings.create_reserved_completion_tokens,
        create_safety_margin_tokens=settings.create_safety_margin_tokens,
        llm_audit=get_llm_audit_service(),
    )


async def get_auth_context(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    session: Annotated[AsyncSession, Depends(get_session)],
    request: Request,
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
    request.state.actor_email = user.email.strip().casefold()
    return AuthContext(user=user, workspace=workspace)


DatabaseSession = Annotated[AsyncSession, Depends(get_session)]
CurrentAuth = Annotated[AuthContext, Depends(get_auth_context)]


async def require_internal_log_viewer(auth: CurrentAuth) -> AuthContext:
    """Allow the support console only for explicitly configured identities."""

    allowed = {email.strip().casefold() for email in get_settings().internal_log_viewer_emails}
    if auth.user.email.strip().casefold() not in allowed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Internal tool access denied."
        )
    return auth


InternalLogViewer = Annotated[AuthContext, Depends(require_internal_log_viewer)]


async def require_docker_operator(auth: CurrentAuth) -> AuthContext:
    """Allow Docker maintenance only for separately configured operators."""

    allowed = {email.strip().casefold() for email in get_settings().docker_operator_emails}
    if auth.user.email.strip().casefold() not in allowed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Internal tool access denied."
        )
    return auth


async def require_deployment_controller(request: Request) -> None:
    """Authenticate the VM-only controller without granting Docker to the API."""

    configured = get_settings().deployment_controller_token
    supplied = request.headers.get("x-ai-notes-controller-token")
    if (
        not configured
        or not supplied
        or not compare_digest(configured.get_secret_value(), supplied)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Controller access denied."
        )


@lru_cache
def get_docker_operations_service() -> DockerOperationsService:
    settings = get_settings()
    return DockerOperationsService(
        compose_file=settings.docker_compose_file,
        project_directory=settings.docker_compose_project_directory,
        env_file=settings.docker_compose_env_file,
        allowed_services=frozenset(settings.docker_allowed_services),
        timeout_seconds=settings.docker_command_timeout_seconds,
    )


DockerOperator = Annotated[AuthContext, Depends(require_docker_operator)]
DockerOperations = Annotated[DockerOperationsService, Depends(get_docker_operations_service)]
DeploymentController = Annotated[None, Depends(require_deployment_controller)]
Onboarding = Annotated[OnboardingService, Depends(get_onboarding_service)]
WorkspaceOperations = Annotated[WorkspaceService, Depends(get_workspace_service)]
AssistantOperations = Annotated[AssistantService, Depends(get_assistant_service)]
AiCredentials = Annotated[AiCredentialService, Depends(get_ai_credential_service)]
