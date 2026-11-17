from functools import lru_cache

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class GoogleOAuthClientSettings(BaseModel):
    """Public OAuth values for one client platform; secrets remain separate."""

    client_id: str = Field(min_length=8)
    redirect_uri: str = Field(min_length=8)


class Settings(BaseSettings):
    """Runtime configuration read from environment variables."""

    model_config = SettingsConfigDict(
        env_file=(".env", "apps/api/.env"),
        env_prefix="AI_NOTES_",
        extra="ignore",
    )

    app_name: str = "AI Notes API"
    environment: str = "development"
    log_level: str = "INFO"
    internal_log_viewer_emails: list[str] = Field(default_factory=list)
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
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_models: list[str] = Field(default_factory=lambda: ["openai/gpt-oss-20b"])
    groq_timeout_seconds: float = 120.0
    local_qwen_base_url: str | None = None
    local_qwen_model: str = "qwen3-1.7b"
    local_qwen_timeout_seconds: float = 120.0
    local_qwen_context_tokens: int = 3072
    local_qwen_rule_context_characters: int = 10_000
    paddle_ocr_base_url: str = "http://127.0.0.1:8081/v1"
    paddle_ocr_model: str = "PaddleOCR-VL-1.6"
    paddle_ocr_cache_dir: str = ".local/models/paddleocr"
    assistant_max_context_characters: int = 120_000
    content_embedding_model_path: str = (
        ".local/models/huggingface/BAAI-bge-small-en-v1.5"
    )
    content_embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    content_embedding_model_revision: str = "local-v1"
    content_retrieval_limit: int = 8
    topic_cluster_similarity_threshold: float = Field(default=0.78, ge=0.0, le=1.0)
    create_topic_shortlist_limit: int = Field(default=20, ge=1, le=50)
    create_topic_limit: int = Field(default=5, ge=1, le=10)
    create_topic_chunks_per_topic: int = Field(default=4, ge=1, le=10)
    ingestion_worker_poll_seconds: float = 2.0
    ingestion_worker_lease_seconds: int = 900
    ingestion_worker_max_attempts: int = 5
    drive_notification_callback_url: str | None = None
    drive_notification_renewal_seconds: int = 86_400
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8081", "http://localhost:19006"]
    )

    @field_validator("drive_notification_callback_url")
    @classmethod
    def require_https_drive_notification_callback(cls, value: str | None) -> str | None:
        if value and not value.startswith("https://"):
            raise ValueError("drive_notification_callback_url must use HTTPS.")
        return value

    def google_oauth_client_for_platform(
        self, platform: str
    ) -> GoogleOAuthClientSettings | None:
        return self.google_oauth_clients.get(platform)

    def allows_google_oauth_client(self, *, client_id: str, redirect_uri: str) -> bool:
        return any(
            client.client_id == client_id and client.redirect_uri == redirect_uri
            for client in self.google_oauth_clients.values()
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
