from ai_notes.api.dependencies import _langchain_assistant_providers
from ai_notes.core.config import Settings
from ai_notes.integrations.langchain_models import LangChainModelConfig, LangChainModelFactory
from ai_notes.integrations.langchain_provider import LangChainGenerativeAiProvider


def test_factory_builds_non_retrying_request_scoped_model() -> None:
    config = LangChainModelConfig("groq", "model", "https://provider.test/v1", 12, 256)
    first = LangChainModelFactory().create(config=config, api_key="first-key")
    second = LangChainModelFactory().create(config=config, api_key="second-key")
    assert first is not second
    assert first.max_retries == 0 and first.request_timeout == 12
    assert "first-key" not in repr(first)
    assert "second-key" not in repr(second)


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
