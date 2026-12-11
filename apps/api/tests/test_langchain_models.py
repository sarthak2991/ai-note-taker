import pytest

from ai_notes.api.dependencies import _ingestion_card_models, _langchain_assistant_providers
from ai_notes.core.config import UNSUPPORTED_OPENROUTER_MODELS, Settings
from ai_notes.integrations.langchain_models import LangChainModelConfig, LangChainModelFactory
from ai_notes.integrations.langchain_provider import LangChainGenerativeAiProvider


def test_create_completion_reservation_defaults_to_300_tokens() -> None:
    assert Settings(_env_file=None).create_reserved_completion_tokens == 300


def test_factory_builds_non_retrying_request_scoped_model() -> None:
    config = LangChainModelConfig("groq", "model", "https://provider.test/v1", 12, 256)
    first = LangChainModelFactory().create(config=config, api_key="first-key")
    second = LangChainModelFactory().create(config=config, api_key="second-key")
    assert first is not second
    assert first.max_retries == 0 and first.request_timeout == 12
    assert "first-key" not in repr(first)
    assert "second-key" not in repr(second)


@pytest.mark.parametrize(
    ("provider", "expected_extra_body"),
    [
        ("nvidia_nim", {"chat_template_kwargs": {"enable_thinking": False}}),
        ("openrouter", {"reasoning_effort": "none"}),
    ],
)
def test_factory_disables_reasoning_for_structured_provider_requests(
    provider: str, expected_extra_body: dict[str, object]
) -> None:
    model = LangChainModelFactory().create(
        config=LangChainModelConfig(
            provider, "model", "https://provider.test/v1", 12, 256, disable_reasoning=True
        ),
        api_key="key",
    )

    assert model.extra_body == expected_extra_body


def test_factory_leaves_reasoning_unconfigured_when_not_disabled() -> None:
    model = LangChainModelFactory().create(
        config=LangChainModelConfig(
            "openrouter", "model", "https://provider.test/v1", 12, 256
        ),
        api_key="key",
    )

    assert model.extra_body is None


def test_provider_config_preserves_capability_and_quota_limits() -> None:
    config = LangChainModelConfig(
        "groq", "vision-model", "https://provider.test/v1", 12, 256,
        supports_vision=True, context_window_tokens=32_000, tokens_per_minute=800,
        requests_per_minute=3, tokens_per_day=2_000, requests_per_day=10,
    )
    provider = LangChainGenerativeAiProvider(config=config)

    assert provider.supports_vision
    assert provider.create_input_token_capacity(
        completion_tokens=256, safety_margin_tokens=512
    ) == 31_232
    assert provider.tokens_per_minute == 800
    assert provider.requests_per_minute == 3
    assert provider.tokens_per_day == 2_000
    assert provider.requests_per_day == 10


def test_api_provider_configuration_contains_only_langchain_adapters() -> None:
    providers = _langchain_assistant_providers(Settings())

    assert providers
    assert all(isinstance(provider, LangChainGenerativeAiProvider) for provider in providers)


def test_ingestion_card_models_cover_all_sequential_provider_revisions() -> None:
    settings = Settings(
        _env_file=None,
        gemini_ingestion_models=["gemini-card"],
        nvidia_ingestion_models=["nvidia-card"],
        openrouter_ingestion_models=["openrouter-card"],
        groq_ingestion_models=["groq-card"],
    )

    assert _ingestion_card_models(settings) == (
        "gemini-card",
        "nvidia-card",
        "openrouter-card",
        "groq-card",
    )


def test_api_provider_configuration_uses_exact_model_context_windows() -> None:
    settings = Settings(
        _env_file=None,
        groq_models=["small", "large"],
        assistant_model_context_windows={
            "groq:small": 8_192,
            "groq:large": 131_072,
        },
    )

    providers = _langchain_assistant_providers(settings)
    groq_windows = {
        provider.model: provider.context_window_tokens
        for provider in providers
        if provider.provider_name == "groq" and not provider.supports_vision
    }

    assert groq_windows == {"small": 8_192, "large": 131_072}


def test_gemini_context_windows_use_exact_model_configuration() -> None:
    settings = Settings(
        _env_file=None,
        gemini_ingestion_models=["gemini-a", "gemini-b"],
        assistant_model_context_windows={
            "gemini:gemini-a": 1_048_576,
            "gemini:gemini-b": 65_536,
        },
    )

    providers = _langchain_assistant_providers(settings)
    gemini_windows = {
        provider.model: provider.context_window_tokens
        for provider in providers
        if provider.provider_name == "gemini"
    }

    assert gemini_windows == {"gemini-a": 1_048_576, "gemini-b": 65_536}


def test_model_context_window_configuration_requires_provider_and_model() -> None:
    with pytest.raises(ValueError, match="provider:model"):
        Settings(_env_file=None, assistant_model_context_windows={"model": 8_192})


def test_unsupported_openrouter_models_are_removed_from_defaults() -> None:
    settings = Settings(_env_file=None)

    assert not UNSUPPORTED_OPENROUTER_MODELS.intersection(settings.openrouter_ingestion_models)
    assert settings.openrouter_ingestion_models == ["nvidia/nemotron-3.5-super-vl:free"]


def test_unsupported_openrouter_models_are_rejected_from_configuration() -> None:
    with pytest.raises(ValueError, match="Unsupported OpenRouter models"):
        Settings(
            _env_file=None,
            openrouter_ingestion_models=["nvidia/nemotron-3.5-lightning:free"],
        )


def test_dispatcher_excludes_unsupported_openrouter_models_defensively() -> None:
    settings = Settings(_env_file=None)
    settings.openrouter_ingestion_models = [
        "nvidia/nemotron-3.5-super-vl:free",
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "nvidia/nemotron-3.5-lightning:free",
    ]

    providers = _langchain_assistant_providers(settings)
    openrouter_models = {
        provider.model for provider in providers if provider.provider_name == "openrouter"
    }

    assert openrouter_models == {"nvidia/nemotron-3.5-super-vl:free"}
