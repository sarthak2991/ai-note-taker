from types import SimpleNamespace

import pytest

from ai_notes.api.routes.assistant import UserAiPreferencesResponse
from ai_notes.integrations.generative_ai import (
    BestFitGenerativeAiProvider,
    GeneratedResult,
    NoEnabledEligibleModelError,
)
from ai_kit.documents import llamaparse_extractor_version, llamaparse_tier_from_extractor_version
from ai_notes.services.user_ai_preferences import (
    DEFAULT_OCR_TIER,
    UserAiPreferences,
    canonicalize_user_ai_preferences,
    enabled_model_map,
    is_model_enabled,
    parse_user_ai_preferences,
)


def test_preferences_default_to_fast_and_unrestricted_models() -> None:
    preferences = parse_user_ai_preferences(None)

    assert preferences.ocr.tier == DEFAULT_OCR_TIER
    assert enabled_model_map(preferences) == {}


def test_preferences_response_accepts_default_empty_model_map() -> None:
    preferences = parse_user_ai_preferences(None)

    response = UserAiPreferencesResponse(
        schema_version=preferences.schema_version,
        revision=preferences.revision,
        llm=preferences.llm,
        ocr=preferences.ocr,
        available_models=[],
    )

    assert response.llm.enabled_models == {}
    assert response.ocr.tier == DEFAULT_OCR_TIER


def test_explicit_provider_allowlist_applies_to_vision_models() -> None:
    enabled = {"groq": frozenset({"text-model"})}

    assert is_model_enabled(enabled, provider="gemini", model="vision-model")
    assert not is_model_enabled(enabled, provider="groq", model="vision-model")


def test_preferences_reject_unknown_models() -> None:
    preferences = UserAiPreferences.model_validate(
        {"llm": {"enabled_models": {"groq": ["unknown"]}}}
    )

    with pytest.raises(ValueError, match="Unsupported provider models"):
        canonicalize_user_ai_preferences(preferences, available_models={"groq": {"known"}})


class _Provider:
    def __init__(self, model: str) -> None:
        self.provider_name = "groq"
        self.model = model
        self.api_key = "configured"
        self.supports_vision = False
        self.max_completion_tokens = 128
        self.tokens_per_minute = None
        self.requests_per_minute = None
        self.tokens_per_day = None
        self.requests_per_day = None
        self.calls: list[str] = []

    def create_input_token_capacity(self, *, completion_tokens: int, safety_margin_tokens: int) -> int:
        return 100_000

    async def generate(self, **_: object) -> GeneratedResult:
        self.calls.append(self.model)
        return GeneratedResult(kind="answer", answer=self.model, metadata={"model": self.model})


@pytest.mark.anyio
async def test_dispatcher_never_calls_a_disabled_model() -> None:
    disabled = _Provider("disabled")
    enabled = _Provider("enabled")
    dispatcher = BestFitGenerativeAiProvider([disabled, enabled])

    result = await dispatcher.generate(
        prompt="hello",
        route=SimpleNamespace(value="general_answer"),
        sources=[],
        instructions=[],
        safety_identifier="test",
        api_keys={"groq": "configured"},
        enabled_models={"groq": frozenset({"enabled"})},
    )

    assert result.answer == "enabled"
    assert disabled.calls == []
    assert enabled.calls == ["enabled"]


def test_ocr_policy_version_snapshots_parse_v2_tier() -> None:
    version = llamaparse_extractor_version("agentic")

    assert version == "llamaparse-v2-markdown-v1:tier=agentic"
    assert llamaparse_tier_from_extractor_version(version) == "agentic"
    assert llamaparse_tier_from_extractor_version("llamaparse-markdown-v1") == "fast"


@pytest.mark.anyio
async def test_dispatcher_returns_stable_error_when_all_models_are_disabled() -> None:
    provider = _Provider("disabled")
    dispatcher = BestFitGenerativeAiProvider([provider])

    with pytest.raises(NoEnabledEligibleModelError, match="No enabled eligible model"):
        await dispatcher.generate(
            prompt="hello", route=SimpleNamespace(value="general_answer"), sources=[], instructions=[],
            safety_identifier="test", api_keys={"groq": "configured"},
            enabled_models={"groq": frozenset()},
        )
    assert provider.calls == []
