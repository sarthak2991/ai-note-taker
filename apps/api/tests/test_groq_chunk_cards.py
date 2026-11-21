import json

import httpx
import pytest

from ai_notes.integrations.groq_chunk_cards import (
    MAX_DOCUMENT_OUTLINE_CHARACTERS,
    GroqChunkCardProvider,
)


@pytest.mark.anyio
async def test_groq_chunk_cards_sends_one_bounded_outline_not_one_per_chunk() -> None:
    requests: list[dict[str, object]] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "cards": [
                                        {
                                            "chunk_id": "chunk-1",
                                            "description": "Summary",
                                            "importance": "core",
                                            "coverage_roles": ["mechanism"],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ],
                "usage": {"total_tokens": 100},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    provider = GroqChunkCardProvider(
        api_key="key",
        models=["model"],
        base_url="https://example.test/openai/v1",
        timeout_seconds=10,
        tokens_per_minute=100_000,
        tokens_per_day=1_000_000,
        requests_per_minute=100,
        requests_per_day=1_000,
        output_tokens_per_chunk=100,
        client=client,
    )
    outline = tuple(f"Section {index}: {'x' * 100}" for index in range(1_000))

    cards = await provider.describe_chunks(
        chunks=[
            {
                "chunk_id": "chunk-1",
                "heading": "Current section",
                "text": "Source text.",
                "document_outline": outline,
            }
        ]
    )

    await client.aclose()
    content = requests[0]["messages"][1]["content"]
    assert isinstance(content, str)
    assert "document_outline" not in content
    assert content.count("Current section") == 2
    system = requests[0]["messages"][0]["content"]
    assert isinstance(system, str)
    assert "Keep each description between 1 and 800 characters." in system
    assert "Choose at most four coverage roles per card." in system
    schema = requests[0]["response_format"]["json_schema"]["schema"]
    assert isinstance(schema, dict)
    roles = schema["properties"]["cards"]["items"]["properties"]["coverage_roles"]
    assert roles["maxItems"] == 4
    description = schema["properties"]["cards"]["items"]["properties"]["description"]
    assert description == {"type": "string", "minLength": 1, "maxLength": 800}
    outline_text = content.split("\nSECTION CHUNKS:", maxsplit=1)[0]
    assert len(outline_text) <= MAX_DOCUMENT_OUTLINE_CHARACTERS + len("DOCUMENT OUTLINE: ")
    assert cards[0]["chunk_id"] == "chunk-1"
