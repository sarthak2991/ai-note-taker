from functools import lru_cache

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

UNSUPPORTED_OPENROUTER_MODELS = frozenset(
    {
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "nvidia/nemotron-3.5-lightning:free",
    }
)


class GoogleOAuthClientSettings(BaseModel):
    """Public OAuth values for one client platform; secrets remain separate."""

    client_id: str = Field(min_length=8)
    redirect_uri: str = Field(min_length=8)


class Settings(BaseSettings):
    """Runtime configuration read from environment variables."""

    model_config = SettingsConfigDict(
        env_file=(".env", "apps/api/.env", ".env.mcp"),
        env_prefix="AI_NOTES_",
        extra="ignore",
    )

    app_name: str = "AI Notes API"
    environment: str = "development"
    log_level: str = "INFO"
    request_error_email_to: str | None = None
    request_error_email_from: str | None = None
    request_error_smtp_host: str | None = None
    request_error_smtp_port: int = Field(default=587, ge=1, le=65535)
    request_error_smtp_username: str | None = None
    request_error_smtp_password: SecretStr | None = None
    request_error_smtp_starttls: bool = True
    internal_log_viewer_emails: list[str] = Field(default_factory=list)
    llm_audit_enabled: bool = False
    llm_audit_retention_days: int = Field(default=7, ge=1, le=30)
    # Docker control is deliberately opt-in. The API never accepts a command,
    # image, Compose file, or service name from a browser without checking this
    # server-side configuration first.
    docker_operator_emails: list[str] = Field(default_factory=list)
    docker_compose_file: str | None = None
    docker_compose_project_directory: str | None = None
    docker_compose_env_file: str | None = None
    docker_allowed_services: list[str] = Field(default_factory=list)
    docker_command_timeout_seconds: int = Field(default=900, ge=10, le=3600)
    deployment_controller_token: SecretStr | None = None
    database_url: str = "sqlite+aiosqlite:///./ai_notes.db"
    auto_create_schema: bool = True
    token_encryption_key: SecretStr | None = None
    session_signing_key: SecretStr | None = None
    google_oauth_clients: dict[str, GoogleOAuthClientSettings] = Field(default_factory=dict)
    google_client_secrets: dict[str, SecretStr] = Field(default_factory=dict)
    groq_api_key: SecretStr | None = None
    # Local-lab only: production obtains these from each user's encrypted credentials.
    gemini_api_key: SecretStr | None = None
    nvidia_nim_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_models: list[str] = Field(
        default_factory=lambda: ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
    )
    # Vision updates use a separate model because GPT-OSS accepts text only.
    groq_vision_models: list[str] = Field(default_factory=lambda: ["qwen/qwen3.8-27b"])
    groq_timeout_seconds: float = 120.0
    assistant_max_completion_tokens: int = Field(default=4_096, ge=128, le=16_384)
    assistant_vision_max_completion_tokens: int = Field(default=2_048, ge=128, le=16_384)
    # Optional exact model windows used by the best-fit dispatcher. Keys use
    # ``provider:model`` so the same model name can safely appear on multiple
    # provider endpoints. Unlisted models retain their provider default.
    assistant_model_context_windows: dict[str, int] = Field(default_factory=dict)
    groq_ingestion_models: list[str] = Field(
        default_factory=lambda: ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
    )
    # Groq Free-plan published baseline. Operators may lower these to match the
    # account Limits page; live response headers further constrain dispatch.
    groq_free_tokens_per_minute: int = Field(default=8_000, ge=1)
    groq_free_tokens_per_day: int = Field(default=200_000, ge=1)
    groq_free_requests_per_minute: int = Field(default=30, ge=1)
    groq_free_requests_per_day: int = Field(default=1_000, ge=1)
    groq_ingestion_output_tokens_per_chunk: int = Field(default=160, ge=20, le=500)
    gemini_ingestion_models: list[str] = Field(
        default_factory=lambda: ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
    )
    gemini_ingestion_tokens_per_minute: int = Field(default=250_000, ge=1)
    gemini_ingestion_requests_per_minute: int = Field(default=15, ge=1)
    gemini_ingestion_requests_per_day: int = Field(default=500, ge=1)
    gemini_ingestion_target_input_tokens: int = Field(default=45_000, ge=1, le=50_000)
    nvidia_ingestion_models: list[str] = Field(
        default_factory=lambda: [
            "nvidia/nemotron-3.5-super-vl-120b-a12b",
            "nvidia/nemotron-3-ultra-550b-a55b",
            "nvidia/nemotron-3.5-lightning-30b-a3b",
        ]
    )
    nvidia_ingestion_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_ingestion_tokens_per_minute: int = Field(default=250_000, ge=1)
    nvidia_ingestion_requests_per_minute: int = Field(default=40, ge=1)
    nvidia_ingestion_requests_per_day: int = Field(default=1_000, ge=1)
    nvidia_ingestion_target_input_tokens: int = Field(default=45_000, ge=1, le=50_000)
    openrouter_ingestion_models: list[str] = Field(
        default_factory=lambda: [
            "nvidia/nemotron-3.5-super-vl:free",
        ]
    )

    @field_validator("openrouter_ingestion_models")
    @classmethod
    def reject_unsupported_openrouter_models(cls, models: list[str]) -> list[str]:
        unsupported = sorted(set(models) & UNSUPPORTED_OPENROUTER_MODELS)
        if unsupported:
            raise ValueError(
                "Unsupported OpenRouter models are not allowed: " + ", ".join(unsupported)
            )
        return models

    @field_validator("assistant_model_context_windows")
    @classmethod
    def validate_assistant_model_context_windows(
        cls, windows: dict[str, int]
    ) -> dict[str, int]:
        for identifier, tokens in windows.items():
            provider, separator, model = identifier.partition(":")
            if not separator or not provider.strip() or not model.strip():
                raise ValueError(
                    "Assistant model context-window keys must use 'provider:model'."
                )
            if tokens < 1_024:
                raise ValueError("Assistant model context windows must be at least 1024 tokens.")
        return windows

    def assistant_context_window_for(
        self, *, provider: str, model: str, default: int
    ) -> int:
        """Return the configured exact-model context window or a provider fallback."""
        return self.assistant_model_context_windows.get(f"{provider}:{model}", default)

    openrouter_ingestion_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_ingestion_tokens_per_minute: int = Field(default=250_000, ge=1)
    openrouter_ingestion_requests_per_minute: int = Field(default=20, ge=1)
    openrouter_ingestion_requests_per_day: int = Field(default=50, ge=1)
    openrouter_ingestion_target_input_tokens: int = Field(default=45_000, ge=1, le=50_000)
    assistant_rule_context_characters: int = 10_000
    llama_parse_api_key: SecretStr | None = None
    llama_parse_language: str = "en"
    assistant_max_context_characters: int = 120_000
    content_embedding_model_path: str = ".local/models/huggingface/BAAI-bge-small-en-v1.5"
    content_embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    content_embedding_model_revision: str = "local-v1"
    embedding_batch_size: int = Field(default=8, ge=1, le=64)
    content_retrieval_limit: int = 8
    qa_post_rrf_cosine_threshold: float = Field(default=0.60, ge=-1, le=1)
    create_cross_encoder_model_path: str = (
        ".local/models/huggingface/cross-encoder-ms-marco-MiniLM-L-6-v2"
    )
    create_rerank_retention_fraction: float = Field(default=0.15, gt=0, le=1)
    create_topic_reranker_max_ratio: float = Field(default=0.7, ge=0, le=1)
    # Create batches use serialized chat input and a per-source output reserve.
    create_target_total_tokens: int = Field(default=50_000, ge=1_024, le=1_000_000)
    create_reserved_completion_tokens: int = Field(default=300, ge=128, le=16_384)
    extracted_update_reserved_completion_tokens: int = Field(default=400, ge=128, le=16_384)
    create_safety_margin_tokens: int = Field(default=512, ge=0, le=8_192)
    ingestion_worker_poll_seconds: float = 180.0
    ingestion_worker_deferred_poll_seconds: float = 300.0
    ingestion_worker_lease_seconds: int = 900
    ingestion_worker_max_attempts: int = 3
    retention_worker_interval_seconds: int = Field(default=21_600, ge=60)
    mcp_add_expiry_worker_interval_seconds: int = Field(default=60, ge=5)
    conversation_cleanup_worker_interval_seconds: int = Field(default=3_600, ge=60)
    conversation_cleanup_grace_hours: int = Field(default=24, ge=1)
    conversation_cleanup_batch_size: int = Field(default=100, ge=1, le=1_000)
    retention_grace_hours: int = Field(default=24, ge=1)
    retention_batch_size: int = Field(default=100, ge=1, le=1_000)
    retention_log_days: int = Field(default=7, ge=1, le=365)
    drive_notification_callback_url: str | None = None
    drive_notification_renewal_seconds: int = 86_400
    drive_sync_scheduler_poll_seconds: float = Field(default=10.0, gt=0)
    drive_sync_scheduler_lease_seconds: int = Field(default=900, ge=60)
    drive_sync_coalesce_seconds: int = Field(default=300, ge=300)
    drive_sync_retry_base_seconds: int = Field(default=30, ge=1)
    drive_sync_retry_max_seconds: int = Field(default=900, ge=1)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8081", "http://localhost:19006"]
    )
    mcp_enabled: bool = False
    mcp_canonical_url: str | None = None
    mcp_auth0_domain: str | None = None
    mcp_auth0_issuer: str | None = None
    mcp_auth0_audience: str | None = None
    mcp_auth0_jwks_url: str | None = None
    mcp_auth0_claim_namespace: str = "https://ai-notes.example.com/mcp"
    mcp_required_scope: str = "notes:read"
    mcp_allowed_host_origins: list[str] = Field(default_factory=list)
    mcp_allowed_app_origins: list[str] = Field(default_factory=list)
    mcp_oauth_callback_urls: list[str] = Field(default_factory=list)
    mcp_dynamic_client_registration_enabled: bool = False
    mcp_user_access_policy: str = "require_client_grant"
    mcp_client_access_policy: str = "deny_all"

    @property
    def mcp_is_configured(self) -> bool:
        return all(
            (
                self.mcp_canonical_url,
                self.mcp_auth0_issuer,
                self.mcp_auth0_audience,
                self.mcp_auth0_jwks_url,
            )
        )

    @field_validator("drive_notification_callback_url")
    @classmethod
    def require_https_drive_notification_callback(cls, value: str | None) -> str | None:
        if value and not value.startswith("https://"):
            raise ValueError("drive_notification_callback_url must use HTTPS.")
        return value

    def google_oauth_client_for_platform(self, platform: str) -> GoogleOAuthClientSettings | None:
        return self.google_oauth_clients.get(platform)

    def allows_google_oauth_client(self, *, client_id: str, redirect_uri: str) -> bool:
        return any(
            client.client_id == client_id and client.redirect_uri == redirect_uri
            for client in self.google_oauth_clients.values()
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
