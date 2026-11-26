# ruff: noqa: E501

import json
from dataclasses import dataclass

import pytest

from ai_notes.integrations.langchain_models import LangChainModelConfig
from ai_notes.integrations.langchain_provider import LangChainGenerativeAiProvider
from ai_notes.services.assistant_routes import AssistantRoute


@dataclass
class Response:
    content: str
    response_metadata: dict[str, object]


class Model:
    async def ainvoke(self, _: object) -> Response:
        return Response('{"kind":"answer","answer":"ok","citations":[],"proposal":null}', {"token_usage": {"total_tokens": 5}})


class Factory:
    def create(self, **_: object) -> Model:
        return Model()


@pytest.mark.anyio
async def test_gateway_converts_answer_without_exposing_key() -> None:
    provider = LangChainGenerativeAiProvider(config=LangChainModelConfig("groq", "model", "https://provider.test/v1", 12, 256), factory=Factory())  # type: ignore[arg-type]
    result = await provider.generate(prompt="Question", route=AssistantRoute.GENERAL_ANSWER, sources=[], instructions=[], safety_identifier="id", api_key="secret")
    assert result.answer == "ok" and result.metadata["total_tokens"] == 5
    assert "secret" not in str(provider.last_request)


@pytest.mark.anyio
async def test_gateway_maps_malformed_response_to_application_error() -> None:
    class BadModel:
        async def ainvoke(self, _: object) -> Response:
            return Response(json.dumps({"bad": True}), {})
    class BadFactory:
        def create(self, **_: object) -> BadModel:
            return BadModel()
    provider = LangChainGenerativeAiProvider(config=LangChainModelConfig("groq", "model", "https://provider.test/v1", 12, 256), factory=BadFactory())  # type: ignore[arg-type]
    provider.capture_raw_response = True
    with pytest.raises(Exception, match="invalid structured"):
        await provider.generate(prompt="Question", route=AssistantRoute.GENERAL_ANSWER, sources=[], instructions=[], safety_identifier="id", api_key="secret")
    assert provider.last_response == {"model": "model", "usage": {}, "content": '{"bad": true}'}


@pytest.mark.anyio
async def test_gateway_parses_dedicated_create_retrieval_filters() -> None:
    class FilterModel:
        async def ainvoke(self, _: object) -> Response:
            return Response(
                '{"document_title":"Attention is all you need","section_topic":null,"has_equation":false,"has_table":false,"retrieval_path":"strict_metadata"}',
                {},
            )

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
        "retrieval_path": "strict_metadata",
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


