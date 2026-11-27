"""HTTP-fake compatibility checks for the disabled LangChain transport spike."""

import asyncio
import json

import httpx
import pytest
from langchain_openai import ChatOpenAI
from pydantic import BaseModel


class AnswerSchema(BaseModel):
    answer: str


class ProposalSchema(BaseModel):
    operation: str
    name: str


def _model(*, api_key: str, client: httpx.AsyncClient) -> ChatOpenAI:
    return ChatOpenAI(
        model="fake-groq-model",
        api_key=api_key,
        base_url="https://provider.example/v1",
        http_async_client=client,
        max_retries=0,
        timeout=3.0,
        temperature=0,
    )


def _completion(message: dict[str, object]) -> dict[str, object]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "fake-groq-model",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


@pytest.mark.anyio
async def test_openai_compatible_model_is_async_key_isolated_and_exposes_usage() -> None:
    observed_keys: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        observed_keys.append(request.headers["authorization"])
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == "fake-groq-model"
        assert payload["messages"][0]["role"] == "user"
        return httpx.Response(
            200,
            json=_completion({"role": "assistant", "content": "safe answer"}),
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    first = _model(api_key="first-secret", client=client)
    second = _model(api_key="second-secret", client=client)
    try:
        first_result, second_result = await asyncio.gather(
            first.ainvoke([("user", "first request")]),
            second.ainvoke([("user", "second request")]),
        )
    finally:
        await client.aclose()

    assert first_result.content == "safe answer"
    assert second_result.content == "safe answer"
    assert {
        key: first_result.response_metadata["token_usage"][key]
        for key in ("completion_tokens", "prompt_tokens", "total_tokens")
    } == {
        "completion_tokens": 2,
        "prompt_tokens": 3,
        "total_tokens": 5,
    }
    assert set(observed_keys) == {"Bearer first-secret", "Bearer second-secret"}
    assert "first-secret" not in repr(first)
    assert "second-secret" not in repr(second)
    assert first.max_retries == 0
    assert first.request_timeout == 3.0


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["json_schema", "function_calling", "json_mode"])
async def test_structured_output_strategies_parse_a_valid_answer(method: str) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        if method == "function_calling":
            assert payload["tool_choice"]["type"] == "function"
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-test",
                        "type": "function",
                        "function": {
                            "name": "AnswerSchema",
                            "arguments": '{"answer":"structured answer"}',
                        },
                    }
                ],
            }
        else:
            expected_type = "json_schema" if method == "json_schema" else "json_object"
            assert payload["response_format"]["type"] == expected_type
            message = {"role": "assistant", "content": '{"answer":"structured answer"}'}
        return httpx.Response(200, json=_completion(message))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await _model(api_key="test-secret", client=client).with_structured_output(
            AnswerSchema, method=method  # type: ignore[arg-type]
        ).ainvoke([("human", "Return an answer")])
    finally:
        await client.aclose()

    assert result == AnswerSchema(answer="structured answer")


@pytest.mark.anyio
async def test_malformed_json_is_exposed_as_a_typed_parsing_failure() -> None:
    async def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_completion({"role": "assistant", "content": '{"wrong":"shape"}'}),
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await _model(api_key="test-secret", client=client).with_structured_output(
            AnswerSchema, method="json_mode", include_raw=True
        ).ainvoke([("human", "Return an answer")])
    finally:
        await client.aclose()

    assert result["parsed"] is None
    assert result["parsing_error"] is not None
    assert "test-secret" not in str(result["parsing_error"])


@pytest.mark.anyio
async def test_json_mode_parses_a_proposal_schema() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["response_format"] == {"type": "json_object"}
        return httpx.Response(
            200,
            json=_completion(
                {
                    "role": "assistant",
                    "content": '{"operation":"create_note","name":"Plan.md"}',
                }
            ),
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        result = await _model(api_key="test-secret", client=client).with_structured_output(
            ProposalSchema, method="json_mode"
        ).ainvoke([("human", "Return a proposal")])
    finally:
        await client.aclose()

    assert result == ProposalSchema(operation="create_note", name="Plan.md")


@pytest.mark.anyio
async def test_ainvoke_cancellation_propagates_without_a_retry() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return httpx.Response(200, json=_completion({"role": "assistant", "content": "late"}))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    task = asyncio.create_task(
        _model(api_key="test-secret", client=client).ainvoke([("human", "Cancel this request")])
    )
    await started.wait()
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        await client.aclose()

    assert calls == 1
