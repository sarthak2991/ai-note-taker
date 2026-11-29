"""Validated, non-secret user preferences for model dispatch and OCR."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

OCR_TIERS = ("fast", "cost_effective", "agentic", "agentic_plus")
DEFAULT_OCR_TIER = "fast"
PREFERENCE_SCHEMA_VERSION = 1


class UserLlmPreferences(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled_models: dict[str, list[str]] = Field(default_factory=dict)

    @field_validator("enabled_models")
    @classmethod
    def normalize_models(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        normalized: dict[str, list[str]] = {}
        for provider, models in value.items():
            provider_name = provider.strip().casefold()
            if not provider_name:
                raise ValueError("Provider names cannot be empty.")
            unique = list(dict.fromkeys(model.strip() for model in models if model.strip()))
            normalized[provider_name] = unique
        return normalized


class UserOcrPreferences(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tier: str = DEFAULT_OCR_TIER

    @field_validator("tier")
    @classmethod
    def validate_tier(cls, value: str) -> str:
        if value not in OCR_TIERS:
            raise ValueError(f"OCR tier must be one of: {', '.join(OCR_TIERS)}.")
        return value


class UserAiPreferences(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = PREFERENCE_SCHEMA_VERSION
    revision: int = Field(default=1, ge=1)
    llm: UserLlmPreferences = Field(default_factory=UserLlmPreferences)
    ocr: UserOcrPreferences = Field(default_factory=UserOcrPreferences)


def parse_user_ai_preferences(raw: Mapping[str, Any] | None) -> UserAiPreferences:
    """Parse persisted preferences, preserving defaults for absent fields."""

    return UserAiPreferences.model_validate(raw or {})


def canonicalize_user_ai_preferences(
    preferences: UserAiPreferences,
    *,
    available_models: Mapping[str, set[str]],
) -> UserAiPreferences:
    """Reject unknown server model IDs before persisting a user allowlist."""

    unknown: list[str] = []
    for provider, models in preferences.llm.enabled_models.items():
        supported = available_models.get(provider, set())
        unknown.extend(f"{provider}:{model}" for model in models if model not in supported)
    if unknown:
        raise ValueError("Unsupported provider models: " + ", ".join(sorted(unknown)))
    return preferences


def enabled_model_map(preferences: UserAiPreferences) -> dict[str, frozenset[str]]:
    """Return a request-safe map; omitted providers remain unrestricted."""

    return {
        provider: frozenset(models)
        for provider, models in preferences.llm.enabled_models.items()
    }


def is_model_enabled(
    enabled_models: Mapping[str, frozenset[str]], *, provider: str, model: str
) -> bool:
    """Apply an explicit provider allowlist without restricting omitted providers."""

    return provider not in enabled_models or model in enabled_models[provider]
