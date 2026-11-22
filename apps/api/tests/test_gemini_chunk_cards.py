import json

import httpx
import pytest

from ai_notes.integrations.gemini_chunk_cards import GeminiChunkCardProvider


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
    assert request_urls == [
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    ]
    assert request_keys == ["test-key"]
    assert observed_requests == requests
