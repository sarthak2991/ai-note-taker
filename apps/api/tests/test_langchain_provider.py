# ruff: noqa: E501

import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from openai import LengthFinishReasonError

from ai_notes.integrations.langchain_models import LangChainModelConfig
from ai_notes.integrations.langchain_provider import LangChainGenerativeAiProvider
from ai_notes.integrations.generative_ai import (
    GenerativeAiAuthenticationError,
    GenerativeAiError,
)
from ai_notes.services.assistant_routes import AssistantRoute


@dataclass
class Response:
    content: str
    response_metadata: dict[str, object]


class Model:
    def with_structured_output(self, schema: object, **kwargs: object) -> "Model":
        self.schema = schema
        self.structured_kwargs = kwargs
        return self

    async def ainvoke(self, _: object) -> dict[str, object]:
        return {
            "raw": Response('{"kind":"answer","answer":"ok","citations":[],"proposal":null}', {"token_usage": {"total_tokens": 5}, "finish_reason": "stop"}),
            "parsed": self.schema.model_validate({"kind": "answer", "answer": "ok", "citations": [], "proposal": None}),  # type: ignore[attr-defined]
            "parsing_error": None,
        }


class Factory:
    def __init__(self) -> None:
        self.model = Model()

    def create(self, **_: object) -> Model:
        return self.model


@pytest.mark.anyio
async def test_nvidia_gateway_prefers_its_provider_key() -> None:
    class CapturingFactory(Factory):
        def create(self, **kwargs: object) -> Model:
            assert kwargs["api_key"] == "nvidia-key"
            return super().create(**kwargs)

    provider = LangChainGenerativeAiProvider(
        config=LangChainModelConfig("nvidia_nim", "model", "https://provider.test/v1", 12, 256),
        factory=CapturingFactory(),  # type: ignore[arg-type]
    )
    await provider.generate(
        prompt="Question", route=AssistantRoute.GENERAL_ANSWER, sources=[],
        instructions=[], safety_identifier="id", api_key="groq-key",
        api_keys={"groq": "groq-key", "nvidia_nim": "nvidia-key"},
    )


@pytest.mark.anyio
async def test_gateway_converts_answer_without_exposing_key() -> None:
    factory = Factory()
    provider = LangChainGenerativeAiProvider(config=LangChainModelConfig("groq", "model", "https://provider.test/v1", 12, 256), factory=factory)  # type: ignore[arg-type]
    result = await provider.generate(prompt="Question", route=AssistantRoute.GENERAL_ANSWER, sources=[], instructions=[], safety_identifier="id", api_key="secret")
    assert result.answer == "ok" and result.metadata["total_tokens"] == 5
    assert result.metadata["finish_reason"] == "stop"
    assert factory.model.structured_kwargs == {"method": "json_mode", "include_raw": True}
    assert "secret" not in str(provider.last_request)


@pytest.mark.anyio
@pytest.mark.parametrize("provider_name", ["nvidia_nim", "openrouter"])
async def test_gateway_only_keeps_reasoning_for_general_answers(provider_name: str) -> None:
    class CapturingFactory(Factory):
        def __init__(self) -> None:
            super().__init__()
            self.disable_reasoning: list[bool] = []

        def create(self, **kwargs: object) -> Model:
            config = kwargs["config"]
            self.disable_reasoning.append(bool(config.disable_reasoning))  # type: ignore[attr-defined]
            return super().create(**kwargs)

    factory = CapturingFactory()
    provider = LangChainGenerativeAiProvider(
        config=LangChainModelConfig(
            provider_name, "model", "https://provider.test/v1", 12, 256
        ),
        factory=factory,
    )

    await provider.generate(
        prompt="General question",
        route=AssistantRoute.GENERAL_ANSWER,
        sources=[],
        instructions=[],
        safety_identifier="id",
        api_key="secret",
    )
    await provider.generate(
        prompt="Grounded question",
        route=AssistantRoute.ANSWER_FROM_NOTES,
        sources=[],
        instructions=[],
        safety_identifier="id",
        api_key="secret",
    )

    assert factory.disable_reasoning == [False, True]


@pytest.mark.anyio
async def test_gateway_maps_malformed_response_to_application_error() -> None:
    class BadModel:
        def with_structured_output(self, _: object, **__: object) -> "BadModel":
            return self

        async def ainvoke(self, _: object) -> dict[str, object]:
            return {"raw": Response(json.dumps({"bad": True}), {"finish_reason": "stop"}), "parsed": None, "parsing_error": ValueError("bad")}
    class BadFactory:
        def create(self, **_: object) -> BadModel:
            return BadModel()
    provider = LangChainGenerativeAiProvider(config=LangChainModelConfig("groq", "model", "https://provider.test/v1", 12, 256), factory=BadFactory())  # type: ignore[arg-type]
    provider.capture_raw_response = True
    with pytest.raises(Exception, match="invalid structured"):
        await provider.generate(prompt="Question", route=AssistantRoute.GENERAL_ANSWER, sources=[], instructions=[], safety_identifier="id", api_key="secret")
    assert provider.last_response == {
        "model": "model",
        "usage": {},
        "finish_reason": "stop",
        "content": '{"bad": true}',
        "error_code": "invalid_structured_response",
    }


@pytest.mark.anyio
async def test_gateway_classifies_length_finish_reason_when_parsed_output_is_absent() -> None:
    class TruncatedModel:
        def with_structured_output(self, _: object, **__: object) -> "TruncatedModel":
            return self

        async def ainvoke(self, _: object) -> dict[str, object]:
            return {
                "raw": Response('{"kind":"proposal"', {
                    "token_usage": {"completion_tokens": 256},
                    "finish_reason": "length",
                }),
                "parsed": None,
                "parsing_error": ValueError("truncated JSON"),
            }

    class TruncatedFactory:
        def create(self, **_: object) -> TruncatedModel:
            return TruncatedModel()

    provider = LangChainGenerativeAiProvider(
        config=LangChainModelConfig(
            "groq", "model", "https://provider.test/v1", 12, 256
        ),
        factory=TruncatedFactory(),  # type: ignore[arg-type]
    )
    provider.capture_raw_response = True

    with pytest.raises(GenerativeAiError, match="incomplete response") as raised:
        await provider.generate(
            prompt="Question",
            route=AssistantRoute.CREATE_NOTE,
            sources=[],
            instructions=[],
            safety_identifier="id",
            api_key="secret",
        )

    assert raised.value.error_code == "provider_truncated"
    assert raised.value.metadata == {"finish_reason": "length"}
    assert provider.last_response == {
        "model": "model",
        "usage": {"completion_tokens": 256},
        "finish_reason": "length",
        "error_code": "provider_truncated",
        "content": '{"kind":"proposal"',
    }


@pytest.mark.anyio
@pytest.mark.parametrize("capture_raw_response", [False, True])
async def test_gateway_length_exception_captures_content_only_when_enabled(
    capture_raw_response: bool,
) -> None:
    completion = SimpleNamespace(
        usage=SimpleNamespace(completion_tokens=256),
        choices=[
            SimpleNamespace(
                finish_reason="length",
                message=SimpleNamespace(content="private partial model reply"),
            )
        ],
    )

    class LengthModel:
        def with_structured_output(self, _: object, **__: object) -> "LengthModel":
            return self

        async def ainvoke(self, _: object) -> dict[str, object]:
            raise LengthFinishReasonError(completion=completion)  # type: ignore[arg-type]

    class LengthFactory:
        def create(self, **_: object) -> LengthModel:
            return LengthModel()

    provider = LangChainGenerativeAiProvider(
        config=LangChainModelConfig("groq", "model", "https://provider.test/v1", 12, 256),
        factory=LengthFactory(),  # type: ignore[arg-type]
    )
    provider.capture_raw_response = capture_raw_response

    with pytest.raises(GenerativeAiError, match="incomplete response"):
        await provider.generate(
            prompt="Question",
            route=AssistantRoute.GENERAL_ANSWER,
            sources=[],
            instructions=[],
            safety_identifier="id",
            api_key="secret",
        )

    assert provider.last_response == {
        "model": "model",
        "usage": {"completion_tokens": 256},
        "finish_reason": "length",
        **({"content": "private partial model reply"} if capture_raw_response else {}),
        "error_code": "provider_truncated",
    }


@pytest.mark.anyio
async def test_gateway_clears_stale_response_when_ainvoke_raises_before_return() -> None:
    class ProviderFailure(Exception):
        status_code = 200
        body = {"error": {"code": "invalid_request_error", "message": "private error detail"}}

    class FailingModel:
        def with_structured_output(self, _: object, **__: object) -> "FailingModel":
            return self

        async def ainvoke(self, _: object) -> dict[str, object]:
            raise ProviderFailure()

    class FailingFactory:
        def create(self, **_: object) -> FailingModel:
            return FailingModel()

    provider = LangChainGenerativeAiProvider(
        config=LangChainModelConfig("groq", "model", "https://provider.test/v1", 12, 256),
        factory=FailingFactory(),  # type: ignore[arg-type]
    )
    provider.last_response = {"model": "old-model", "content": "stale reply"}

    with pytest.raises(GenerativeAiError, match="HTTP 200, invalid_request_error"):
        await provider.generate(
            prompt="Question",
            route=AssistantRoute.GENERAL_ANSWER,
            sources=[],
            instructions=[],
            safety_identifier="id",
            api_key="secret",
        )

    assert provider.last_response == {
        "model": "model",
        "error_status": 200,
        "error_code": "invalid_request_error",
    }


@pytest.mark.anyio
async def test_gateway_records_safe_http_failure_diagnostics(caplog: pytest.LogCaptureFixture) -> None:
    class ProviderFailure(Exception):
        status_code = 400
        body = {"error": {"code": "invalid_request_error", "message": "must not be logged"}}

    class FailingModel:
        def with_structured_output(self, _: object, **__: object) -> "FailingModel":
            return self

        async def ainvoke(self, _: object) -> dict[str, object]:
            raise ProviderFailure()

    class FailingFactory:
        def create(self, **_: object) -> FailingModel:
            return FailingModel()

    provider = LangChainGenerativeAiProvider(
        config=LangChainModelConfig("groq", "openai/gpt-oss-20b", "https://provider.test/v1", 12, 256),
        factory=FailingFactory(),  # type: ignore[arg-type]
    )

    with pytest.raises(Exception, match="HTTP 400, invalid_request_error"):
        await provider.generate(prompt="Question", route=AssistantRoute.GENERAL_ANSWER, sources=[], instructions=[], safety_identifier="id", api_key="secret")

    assert provider.last_response == {
        "model": "openai/gpt-oss-20b",
        "error_status": 400,
        "error_code": "invalid_request_error",
    }
    assert "must not be logged" not in caplog.text
    assert "status=400 error_code=invalid_request_error" in caplog.text


@pytest.mark.anyio
async def test_gateway_classifies_authentication_failure_without_fallback_error() -> None:
    class ProviderFailure(Exception):
        status_code = 401

    class FailingModel:
        def with_structured_output(self, _: object, **__: object) -> "FailingModel":
            return self

        async def ainvoke(self, _: object) -> dict[str, object]:
            raise ProviderFailure()

    class FailingFactory:
        def create(self, **_: object) -> FailingModel:
            return FailingModel()

    provider = LangChainGenerativeAiProvider(
        config=LangChainModelConfig("groq", "model", "https://provider.test/v1", 12, 256),
        factory=FailingFactory(),  # type: ignore[arg-type]
    )

    with pytest.raises(GenerativeAiAuthenticationError) as raised:
        await provider.generate(
            prompt="Question",
            route=AssistantRoute.GENERAL_ANSWER,
            sources=[],
            instructions=[],
            safety_identifier="id",
            api_key="secret",
        )

    assert raised.value.status_code == 401


@pytest.mark.anyio
async def test_gateway_parses_dedicated_create_retrieval_filters() -> None:
    class FilterModel:
        def with_structured_output(self, schema: object, **__: object) -> "FilterModel":
            self.schema = schema
            return self

        async def ainvoke(self, _: object) -> dict[str, object]:
            value = {"document_title": "Attention is all you need", "section_topic": None, "has_equation": False, "has_table": False, "retrieval_path": "broad_document", "topics": []}
            return {"raw": Response(json.dumps(value), {}), "parsed": self.schema.model_validate(value), "parsing_error": None}  # type: ignore[attr-defined]

    class FilterFactory:
        def create(self, **_: object) -> FilterModel:
            return FilterModel()

    provider = LangChainGenerativeAiProvider(
        config=LangChainModelConfig("groq", "model", "https://provider.test/v1", 12, 256),
        factory=FilterFactory(),  # type: ignore[arg-type]
    )

    result = await provider.generate(
        prompt="Classify this retrieval request.",
        route=AssistantRoute.CREATE_RETRIEVAL_FILTER,
        sources=[],
        instructions=[],
        safety_identifier="id",
        api_key="secret",
    )

    assert json.loads(result.answer or "") == {
        "document_title": "Attention is all you need",
        "section_topic": None,
        "has_equation": False,
        "has_table": False,
        "retrieval_path": "broad_document",
        "topics": [],
    }
    assert provider.last_request is not None
    assert provider.last_request["route"] == AssistantRoute.CREATE_RETRIEVAL_FILTER
    assert "secret" not in str(provider.last_request)


@pytest.mark.anyio
async def test_gateway_calls_approval_hook_before_each_model_request() -> None:
    calls: list[dict[str, object]] = []

    async def approve(payload: dict[str, object]) -> None:
        calls.append(payload)

    provider = LangChainGenerativeAiProvider(
        config=LangChainModelConfig("groq", "model", "https://provider.test/v1", 12, 256),
        factory=Factory(),  # type: ignore[arg-type]
    )
    provider.before_request = approve

    await provider.generate(
        prompt="Question",
        route=AssistantRoute.GENERAL_ANSWER,
        sources=[],
        instructions=[],
        safety_identifier="id",
        api_key="secret",
    )

    assert len(calls) == 1 and calls[0]["model"] == "model"


