import json
import logging

import httpx
import pytest

from ai_notes.integrations.gemini_chunk_cards import GeminiChunkCardProvider
from ai_notes.integrations.groq_chunk_cards import ProviderAuthenticationError
from ai_notes.services.sequential_chunk_cards import SequentialChunkCardProvider


@pytest.mark.anyio
async def test_sequential_gemini_cards_keep_provider_and_successful_model_provenance() -> None:
    request_urls: list[str] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        request_urls.append(str(request.url))
        if request.url.path.endswith("gemini-first:generateContent"):
            return httpx.Response(503, json={"error": "temporarily unavailable"})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "cards": [
                                                {
                                                    "chunk_id": "one",
                                                    "description": "Card description",
                                                    "importance": "core",
                                                    "coverage_roles": ["definition"],
                                                }
                                            ]
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    gemini = GeminiChunkCardProvider(
        api_key="test-key",
        models=["gemini-first", "gemini-success"],
        client=client,
    )
    provider = SequentialChunkCardProvider([gemini])
    assert provider.models == ("gemini-first", "gemini-success")

    try:
        cards = await provider.describe_chunks(
            chunks=[{"chunk_id": "one", "heading": "Heading", "text": "Evidence"}]
        )
    finally:
        await client.aclose()

    assert request_urls == [
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-first:generateContent",
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-success:generateContent",
    ]
    assert cards == [
        {
            "chunk_id": "one",
            "description": "Card description",
            "has_equation": False,
            "has_table": False,
            "importance": "core",
            "coverage_roles": ["definition"],
            "topics": [],
            "_provider": "gemini",
            "_model": "gemini-success",
        }
    ]


@pytest.mark.anyio
async def test_gemini_cards_use_json_and_enforce_target_batch_budget() -> None:
    requests: list[dict[str, object]] = []
    observed_requests: list[dict[str, object]] = []
    request_urls: list[str] = []
    request_keys: list[str | None] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        request_urls.append(str(request.url))
        request_keys.append(request.headers.get("x-goog-api-key"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "cards": [
                                                {
                                                    "chunk_id": "one",
                                                    "description": "Card",
                                                    "importance": "core",
                                                    "coverage_roles": [],
                                                }
                                            ]
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    async def observe(payload: dict[str, object]) -> None:
        observed_requests.append(payload)

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    provider = GeminiChunkCardProvider(
        api_key="test-key",
        models=["gemini-test"],
        target_input_tokens=45_000,
        client=client,
        before_request=observe,
    )
    cards = await provider.describe_chunks(
        chunks=[{"chunk_id": "one", "heading": "Heading", "text": "Text"}]
    )
    await client.aclose()
    assert cards[0]["chunk_id"] == "one"
    assert requests[0]["generationConfig"]["responseMimeType"] == "application/json"
    assert requests[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MINIMAL"}
    assert request_urls == [
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    ]
    assert request_keys == ["test-key"]
    system_instruction = requests[0]["systemInstruction"]["parts"][0]["text"]
    assert "Produce exactly one card for each supplied chunk." in system_instruction
    assert '"coverage_roles": ["definition"]' in system_instruction
    assert observed_requests == requests


@pytest.mark.anyio
async def test_gemini_logs_validation_failure_without_exposing_request_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": '{"cards": [{"chunk_id": "one"}]}'}]}}
                ]
            },
        )

    caplog.set_level(logging.WARNING, logger="ai_notes.integrations.gemini_chunk_cards")
    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    provider = GeminiChunkCardProvider(api_key="test-key", models=["gemini-test"], client=client)

    with pytest.raises(RuntimeError, match="gemini_chunk_card_request_failed"):
        await provider.describe_chunks(
            chunks=[{"chunk_id": "one", "heading": "Secret", "text": "Private source text"}]
        )
    await client.aclose()

    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "provider=gemini model=gemini-test error_type=ValidationError" in message
        for message in messages
    )
    assert all("Private source text" not in message for message in messages)


@pytest.mark.anyio
async def test_gemini_authentication_failure_does_not_try_the_next_model() -> None:
    request_urls: list[str] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        request_urls.append(str(request.url))
        return httpx.Response(403, json={"error": "forbidden"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    provider = GeminiChunkCardProvider(
        api_key="bad-key",
        models=["gemini-first", "gemini-second"],
        client=client,
    )

    with pytest.raises(ProviderAuthenticationError) as raised:
        await provider.describe_chunks(chunks=[{"chunk_id": "one", "heading": "H", "text": "T"}])

    await client.aclose()
    assert raised.value.status_code == 403
    assert request_urls == [
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-first:generateContent"
    ]
