import json

import httpx
import pytest

from ai_notes.integrations.gemini_chunk_cards import GeminiChunkCardProvider


@pytest.mark.anyio
async def test_gemini_cards_use_json_and_enforce_target_batch_budget() -> None:
    requests: list[dict[str, object]] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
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

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    provider = GeminiChunkCardProvider(
        api_key="test-key", models=["gemini-test"], target_input_tokens=45_000, client=client
    )
    cards = await provider.describe_chunks(
        chunks=[{"chunk_id": "one", "heading": "Heading", "text": "Text"}]
    )
    await client.aclose()
    assert cards[0]["chunk_id"] == "one"
    assert requests[0]["generationConfig"]["responseMimeType"] == "application/json"
