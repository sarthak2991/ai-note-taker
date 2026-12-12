import pytest

from ai_notes.integrations.generative_ai import (
    BestFitGenerativeAiProvider,
    GeneratedResult,
)
from ai_notes.services.assistant_routes import AssistantRoute


@pytest.mark.anyio
async def test_best_fit_uses_selected_nvidia_provider_key_over_groq_key() -> None:
    received_keys: dict[str, str | None] = {}

    class Candidate:
        api_key = None
        supports_vision = False
        model = "test-model"

        def __init__(self, provider_name: str, capacity: int) -> None:
            self.provider_name = provider_name
            self.capacity = capacity

        def create_input_token_capacity(self, **_: object) -> int:
            return self.capacity

        async def generate(self, **kwargs: object) -> GeneratedResult:
            received_keys[self.provider_name] = kwargs.get("api_key")  # type: ignore[assignment]
            return GeneratedResult(
                kind="answer", answer="ok", metadata={"model": self.model}
            )

    dispatcher = BestFitGenerativeAiProvider(
        [
            Candidate("groq", 8_000),
            Candidate("nvidia_nim", 4_000),
        ]
    )

    result = await dispatcher.generate(
        prompt="short",
        route=AssistantRoute.GENERAL_ANSWER,
        sources=[],
        instructions=[],
        safety_identifier="test",
        api_key="groq-personal-key",
        api_keys={
            "groq": "groq-personal-key",
            "nvidia_nim": "nvidia-personal-key",
        },
    )

    assert result.answer == "ok"
    assert dispatcher.last_provider.provider_name == "nvidia_nim"
    assert received_keys == {"nvidia_nim": "nvidia-personal-key"}
