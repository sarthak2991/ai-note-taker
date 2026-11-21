"""Reusable, application-neutral AI infrastructure.

The package deliberately contains no FastAPI, SQLAlchemy, workspace, or note-domain
imports. Applications provide prompts, persistence, authorization, and domain schemas.
"""

from ai_kit.config import ChatProviderConfig, EmbeddingModelConfig
from ai_kit.documents import (
    ExtractedDocument,
    ExtractedSection,
    LlamaParseDocumentConverter,
    chunk_document,
    extract_native_text,
    supports_ingestion_mime_type,
)
from ai_kit.embeddings import EmbeddingEncoder, SentenceTransformerEmbeddingEncoder
from ai_kit.openai_compatible import (
    ModelRequestError,
    ModelResponse,
    OpenAICompatibleJsonClient,
    ProviderConfigurationError,
)

__all__ = [
    "ChatProviderConfig",
    "LlamaParseDocumentConverter",
    "EmbeddingEncoder",
    "EmbeddingModelConfig",
    "ExtractedDocument",
    "ExtractedSection",
    "ModelRequestError",
    "ModelResponse",
    "OpenAICompatibleJsonClient",
    "ProviderConfigurationError",
    "SentenceTransformerEmbeddingEncoder",
    "chunk_document",
    "extract_native_text",
    "supports_ingestion_mime_type",
]
