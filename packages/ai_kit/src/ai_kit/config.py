"""Portable configuration values for reusable AI infrastructure."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ChatProviderConfig:
    """Configuration for any OpenAI-compatible chat-completions endpoint."""

    base_url: str
    models: tuple[str, ...]
    api_key: str | None = None
    timeout_seconds: float = 120.0
    max_retries: int = 2


@dataclass(frozen=True)
class EmbeddingModelConfig:
    """Configuration for a locally installed sentence-transformers model."""

    path: str | Path
    name: str
    revision: str = "local-v1"
