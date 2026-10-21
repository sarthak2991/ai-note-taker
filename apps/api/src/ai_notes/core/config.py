from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    database_url: str = "sqlite+aiosqlite:///./ai_notes.db"
    auto_create_schema: bool = True
    token_encryption_key: SecretStr | None = None
    session_signing_key: SecretStr | None = None
    google_client_ids: list[str] = Field(default_factory=list)
    google_client_secrets: dict[str, SecretStr] = Field(default_factory=dict)
    google_redirect_uris: list[str] = Field(default_factory=list)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8081", "http://localhost:19006"]
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
