# ruff: noqa: E501

from dataclasses import dataclass
from functools import lru_cache
from hmac import compare_digest
from threading import Lock
from typing import Annotated

from ai_kit.embeddings import EmbeddingEncoder, SentenceTransformerEmbeddingEncoder
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.core.config import UNSUPPORTED_OPENROUTER_MODELS, get_settings
from ai_notes.core.security import (
    InvalidSessionTokenError,
    SecurityConfigurationError,
    SessionTokenService,
    TokenCipher,
)
from ai_notes.db.models import User, Workspace, WorkspaceMember
from ai_notes.db.session import get_session
from ai_notes.integrations.generative_ai import (
    BestFitGenerativeAiProvider,
)
from ai_notes.integrations.langchain_models import LangChainModelConfig
from ai_notes.integrations.langchain_provider import LangChainGenerativeAiProvider
from ai_notes.services.ai_credentials import AiCredentialService
from ai_notes.services.assistant import AssistantService
from ai_notes.services.chunk_cards import CardContextBuilder, CrossEncoderChunkReranker
from ai_notes.services.docker_operations import DockerOperationsService
from ai_notes.services.ingestion import IngestionService
from ai_notes.services.llm_audit import LlmAuditService
from ai_notes.services.mcp_add_sessions import McpAddSessionService
from ai_notes.services.onboarding import OnboardingService
from ai_notes.services.provider_quota import ProviderQuotaService
from ai_notes.services.retrieval import ChunkEmbeddingService, RetrievalService
from ai_notes.services.workspace import WorkspaceService

bearer = HTTPBearer(auto_error=False)


class _ApiEmbeddingEncoderProvider:
    """Load one local encoder for API services, including concurrent first callers."""

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self._lock = Lock()
        self._loaded = False
        self._encoder: EmbeddingEncoder | None = None

    def get(self) -> EmbeddingEncoder | None:
        with self._lock:
            if not self._loaded:
                try:
                    self._encoder = SentenceTransformerEmbeddingEncoder(self.model_path)
                except (FileNotFoundError, RuntimeError):
                    self._encoder = None
                self._loaded = True
            return self._encoder


_embedding_encoder_providers: dict[str, _ApiEmbeddingEncoderProvider] = {}
_embedding_encoder_providers_lock = Lock()


def _get_api_embedding_encoder(model_path: str) -> EmbeddingEncoder | None:
    """Return the process-shared API encoder for a configured local model path."""
    with _embedding_encoder_providers_lock:
        provider = _embedding_encoder_providers.get(model_path)
        if provider is None:
            provider = _ApiEmbeddingEncoderProvider(model_path)
            _embedding_encoder_providers[model_path] = provider
    return provider.get()


def _ingestion_card_models(settings: object) -> tuple[str, ...]:
    """Return every model revision the sequential ingestion provider can persist."""

    model_groups = (
        getattr(settings, "gemini_ingestion_models", ()),
        getattr(settings, "nvidia_ingestion_models", ()),
        getattr(settings, "openrouter_ingestion_models", ()),
        getattr(settings, "groq_ingestion_models", ()),
    )
    return tuple(dict.fromkeys(model for models in model_groups for model in models))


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
    encoder = _get_api_embedding_encoder(settings.content_embedding_model_path)
    embeddings = None
    if encoder is not None:
        embeddings = ChunkEmbeddingService(
            encoder=encoder,
            model_name=settings.content_embedding_model_name,
            model_revision=settings.content_embedding_model_revision,
            batch_size=settings.embedding_batch_size,
        )
    return WorkspaceService(
        onboarding=get_onboarding_service(),
        ingestion=IngestionService(
            embeddings=embeddings,
        ),
    )


@lru_cache
def get_retrieval_service() -> RetrievalService | None:
    settings = get_settings()
    encoder = _get_api_embedding_encoder(settings.content_embedding_model_path)
    if encoder is None:
        return None
    try:
        return RetrievalService(
            encoder=encoder,
            model_name=settings.content_embedding_model_name,
            model_revision=settings.content_embedding_model_revision,
            reranker=CrossEncoderChunkReranker(settings.create_cross_encoder_model_path),
            reranker_card_provider="groq",
            reranker_card_models=tuple(settings.groq_models),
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
    try:
        return AiCredentialService(cipher=TokenCipher(key))
    except SecurityConfigurationError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Token encryption is not configured.",
        ) from error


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


def _langchain_assistant_providers(settings: object) -> list[LangChainGenerativeAiProvider]:
    """Build explicit, capability-scoped adapters for supported assistant models."""
    configs: list[LangChainModelConfig] = []

    def add_models(
        provider: str,
        models: list[str],
        base_url: str,
        *,
        max_completion_tokens: int,
        supports_vision: bool = False,
        context_window_tokens: int = 131_072,
        tokens_per_minute: int | None = None,
        requests_per_minute: int | None = None,
        tokens_per_day: int | None = None,
        requests_per_day: int | None = None,
    ) -> None:
        eligible_models = [
            model for model in models
            if not (provider == "openrouter" and model in UNSUPPORTED_OPENROUTER_MODELS)
        ]
        configs.extend(
            LangChainModelConfig(
                provider=provider,
                model=model,
                base_url=base_url,
                timeout_seconds=settings.groq_timeout_seconds,  # type: ignore[attr-defined]
                max_completion_tokens=max_completion_tokens,
                supports_vision=supports_vision,
                tokens_per_minute=tokens_per_minute,
                requests_per_minute=requests_per_minute,
                tokens_per_day=tokens_per_day,
                requests_per_day=requests_per_day,
                context_window_tokens=settings.assistant_context_window_for(  # type: ignore[attr-defined]
                    provider=provider,
                    model=model,
                    default=context_window_tokens,
                ),
            )
            for model in eligible_models
        )

    add_models(
        "groq", settings.groq_models, settings.groq_base_url,  # type: ignore[attr-defined]
        max_completion_tokens=settings.assistant_max_completion_tokens,  # type: ignore[attr-defined]
        tokens_per_minute=settings.groq_free_tokens_per_minute,  # type: ignore[attr-defined]
        requests_per_minute=settings.groq_free_requests_per_minute,  # type: ignore[attr-defined]
        tokens_per_day=settings.groq_free_tokens_per_day,  # type: ignore[attr-defined]
        requests_per_day=settings.groq_free_requests_per_day,  # type: ignore[attr-defined]
    )
    add_models(
        "groq", settings.groq_vision_models, settings.groq_base_url,  # type: ignore[attr-defined]
        max_completion_tokens=settings.assistant_vision_max_completion_tokens,  # type: ignore[attr-defined]
        supports_vision=True,
        tokens_per_minute=settings.groq_free_tokens_per_minute,  # type: ignore[attr-defined]
        requests_per_minute=settings.groq_free_requests_per_minute,  # type: ignore[attr-defined]
        tokens_per_day=settings.groq_free_tokens_per_day,  # type: ignore[attr-defined]
        requests_per_day=settings.groq_free_requests_per_day,  # type: ignore[attr-defined]
    )
    add_models(
        "nvidia_nim", settings.nvidia_ingestion_models, settings.nvidia_ingestion_base_url,  # type: ignore[attr-defined]
        max_completion_tokens=settings.assistant_max_completion_tokens,  # type: ignore[attr-defined]
        tokens_per_minute=settings.nvidia_ingestion_tokens_per_minute,  # type: ignore[attr-defined]
        requests_per_minute=settings.nvidia_ingestion_requests_per_minute,  # type: ignore[attr-defined]
        requests_per_day=settings.nvidia_ingestion_requests_per_day,  # type: ignore[attr-defined]
    )
    add_models(
        "openrouter", settings.openrouter_ingestion_models, settings.openrouter_ingestion_base_url,  # type: ignore[attr-defined]
        max_completion_tokens=settings.assistant_max_completion_tokens,  # type: ignore[attr-defined]
        tokens_per_minute=settings.openrouter_ingestion_tokens_per_minute,  # type: ignore[attr-defined]
        requests_per_minute=settings.openrouter_ingestion_requests_per_minute,  # type: ignore[attr-defined]
        requests_per_day=settings.openrouter_ingestion_requests_per_day,  # type: ignore[attr-defined]
    )
    add_models(
        "gemini", settings.gemini_ingestion_models, "https://generativelanguage.googleapis.com/v1beta/openai",  # type: ignore[attr-defined]
        max_completion_tokens=settings.assistant_max_completion_tokens,  # type: ignore[attr-defined]
        tokens_per_minute=settings.gemini_ingestion_tokens_per_minute,  # type: ignore[attr-defined]
        requests_per_minute=settings.gemini_ingestion_requests_per_minute,  # type: ignore[attr-defined]
        requests_per_day=settings.gemini_ingestion_requests_per_day,  # type: ignore[attr-defined]
    )
    return [LangChainGenerativeAiProvider(config=config) for config in configs]


@lru_cache
def get_assistant_service() -> AssistantService:
    settings = get_settings()
    provider = BestFitGenerativeAiProvider(
        _langchain_assistant_providers(settings), quota_service=get_provider_quota_service()
    )
    return AssistantService(
        workspace_service=get_workspace_service(),
        provider=provider,
        mcp_add_sessions=McpAddSessionService(
            cipher=TokenCipher(
                settings.token_encryption_key.get_secret_value()
                if settings.token_encryption_key else None
            )
        ),
        vision_provider=provider,
        credential_service=get_ai_credential_service(),
        max_context_characters=settings.assistant_max_context_characters,
        retrieval_service=get_retrieval_service(),
        retrieval_limit=settings.content_retrieval_limit,
        qa_post_rrf_cosine_threshold=settings.qa_post_rrf_cosine_threshold,
        rule_context_characters=settings.assistant_rule_context_characters,
        card_context_builder=CardContextBuilder(
            # Include sequential for cards written before provider attribution
            # was persisted, plus the actual providers used by new cards.
            provider_name=("sequential", "gemini", "nvidia_nim", "openrouter", "groq"),
            model=_ingestion_card_models(settings),
            reranker=CrossEncoderChunkReranker(settings.create_cross_encoder_model_path),
            rerank_retention_fraction=settings.create_rerank_retention_fraction,
            topic_reranker_max_ratio=settings.create_topic_reranker_max_ratio,
        ),
        create_target_total_tokens=settings.create_target_total_tokens,
        create_reserved_completion_tokens=settings.create_reserved_completion_tokens,
        extracted_update_reserved_completion_tokens=settings.extracted_update_reserved_completion_tokens,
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
    request.state.household_id = workspace.id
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
