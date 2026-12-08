import json

import httpx
import pytest

from ai_notes.integrations.groq_chunk_cards import (
    GroqChunkCardProvider,
    ProviderAuthenticationError,
    _request_payload,
)
from ai_notes.services.sequential_chunk_cards import SequentialChunkCardProvider


@pytest.mark.parametrize(
    ("provider_name", "expected_key", "expected_value"),
    [
        ("nvidia_nim", "chat_template_kwargs", {"enable_thinking": False}),
        ("openrouter", "reasoning_effort", "none"),
    ],
)
def test_structured_ingestion_payload_disables_reasoning_per_provider(
    provider_name: str, expected_key: str, expected_value: object
) -> None:
    payload = _request_payload(
        model="model",
        chunks=[{"chunk_id": "chunk-1", "heading": "Heading", "text": "Text"}],
        max_completion_tokens=100,
        provider_name=provider_name,
    )

    assert payload[expected_key] == expected_value


@pytest.mark.anyio
@pytest.mark.parametrize("provider_name", ["groq", "nvidia_nim", "openrouter"])
async def test_sequential_openai_compatible_cards_keep_provider_and_model_provenance(
    provider_name: str,
) -> None:
    requests: list[dict[str, object]] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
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
                                            "chunk_id": "one",
                                            "description": "Card description",
                                            "importance": "core",
                                            "coverage_roles": ["definition"],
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
    adapter = GroqChunkCardProvider(
        api_key="test-key",
        models=["model-first", "model-success"],
        base_url="https://example.test/openai/v1",
        timeout_seconds=10,
        tokens_per_minute=100_000,
        tokens_per_day=1_000_000,
        requests_per_minute=100,
        requests_per_day=1_000,
        output_tokens_per_chunk=100,
        client=client,
        provider_name=provider_name,
    )
    provider = SequentialChunkCardProvider([adapter])

    try:
        cards = await provider.describe_chunks(
            chunks=[{"chunk_id": "one", "heading": "Heading", "text": "Evidence"}]
        )
    finally:
        await client.aclose()

    assert [request["model"] for request in requests] == ["model-first"]
    assert provider.models == ("model-first", "model-success")
    assert cards == [
        {
            "chunk_id": "one",
            "description": "Card description",
            "has_equation": False,
            "has_table": False,
            "importance": "core",
            "coverage_roles": ["definition"],
            "topics": [],
            "_provider": provider_name,
            "_model": "model-first",
        }
    ]


@pytest.mark.anyio
async def test_groq_chunk_cards_sends_only_each_chunk_scoped_section_path() -> None:
    requests: list[dict[str, object]] = []
    observed_requests: list[dict[str, object]] = []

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

    async def observe(payload: dict[str, object]) -> None:
        observed_requests.append(payload)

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
        before_request=observe,
    )
    cards = await provider.describe_chunks(
        chunks=[
            {
                "chunk_id": "chunk-1",
                "heading": "Current section",
                "text": "Source text.",
                "document_outline": tuple(f"Section {index}" for index in range(1_000)),
            }
        ]
    )

    await client.aclose()
    content = requests[0]["messages"][1]["content"]
    assert isinstance(content, str)
    assert "document_outline" not in content
    assert "DOCUMENT OUTLINE" not in content
    assert content.count("Current section") == 1
    assert '"section_path": "Current section"' in content
    system = requests[0]["messages"][0]["content"]
    assert isinstance(system, str)
    assert "### Description rules" in system
    assert "Produce exactly one card for each supplied chunk." in system
    assert "Do not merge or omit chunks." in system
    schema = requests[0]["response_format"]["json_schema"]["schema"]
    assert isinstance(schema, dict)
    roles = schema["properties"]["cards"]["items"]["properties"]["coverage_roles"]
    assert roles["maxItems"] == 4
    description = schema["properties"]["cards"]["items"]["properties"]["description"]
    assert description == {"type": "string", "minLength": 1, "maxLength": 400}
    assert requests[0]["max_completion_tokens"] == 100
    assert cards[0]["chunk_id"] == "chunk-1"
    assert observed_requests == requests


def test_groq_chunk_card_provider_honors_configured_input_packing_target() -> None:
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
        target_input_tokens=45_000,
    )

    assert provider.can_accept(estimated_input_tokens=45_000, chunk_count=1)
    assert not provider.can_accept(estimated_input_tokens=45_001, chunk_count=1)


@pytest.mark.anyio
async def test_groq_authentication_failure_is_not_wrapped_as_retryable_provider_error() -> None:
    async def respond(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid_api_key"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    provider = GroqChunkCardProvider(
        api_key="bad-key",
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

    with pytest.raises(ProviderAuthenticationError) as raised:
        await provider.describe_chunks(chunks=[{"chunk_id": "one", "heading": "H", "text": "T"}])

    await client.aclose()
    assert raised.value.status_code == 401
