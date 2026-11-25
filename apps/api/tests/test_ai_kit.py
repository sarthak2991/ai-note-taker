import json

import httpx
import pytest
from ai_kit import (
    ChatProviderConfig,
    OpenAICompatibleJsonClient,
    chunk_document,
    extract_native_text,
)
from ai_kit.openai_compatible import ProviderConfigurationError


@pytest.mark.anyio
async def test_openai_compatible_client_uses_configured_model_fallback() -> None:
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.read())
        calls.append(payload["model"])
        if payload["model"] == "unavailable-model":
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"answer":"ok"}'}}],
                "usage": {"total_tokens": 7, "ignored": 1},
            },
        )

    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="https://models.example"
    )
    client = OpenAICompatibleJsonClient(
        ChatProviderConfig(
            base_url="https://models.example/v1",
            models=("unavailable-model", "working-model"),
            api_key="secret",
        ),
        client=http_client,
    )

    result = await client.complete_json(messages=[{"role": "user", "content": "Hello"}])
    await http_client.aclose()

    assert result.content == '{"answer":"ok"}'
    assert result.model == "working-model"
    assert result.usage == {"total_tokens": 7}
    assert calls == ["unavailable-model", "working-model"]


def test_failed_model_uses_a_twenty_second_initial_cooldown() -> None:
    client = OpenAICompatibleJsonClient(
        ChatProviderConfig(
            base_url="https://models.example/v1", models=("unavailable-model",), api_key="secret"
        )
    )

    client._record_failure("unavailable-model")

    health = client._health["unavailable-model"]
    assert health.unhealthy_until - health.last_used_at == 20


@pytest.mark.anyio
async def test_openai_compatible_client_requires_configuration() -> None:
    client = OpenAICompatibleJsonClient(
        ChatProviderConfig(base_url="http://127.0.0.1:8080/v1", models=("local",))
    )

    with pytest.raises(ProviderConfigurationError, match="API key"):
        await client.complete_json(messages=[])


def test_document_chunking_is_configurable_without_application_models() -> None:
    document = extract_native_text(
        b"# Decisions\nAlpha paragraph.\n\nBeta paragraph.",
        mime_type="text/markdown",
    )

    chunks = chunk_document(document, target_characters=20, overlap_characters=4)

    assert len(chunks) >= 2
    assert all(chunk.path == ("Decisions",) for chunk in chunks)


def test_document_extraction_removes_doc_tags_and_layout_whitespace() -> None:
    document = extract_native_text(
        b"<doc id='source-1'>\n# Decisions\n\n Alpha\tparagraph. \n\nBeta paragraph.\n</doc>",
        mime_type="text/markdown",
    )

    chunks = chunk_document(document)

    assert document.text == "# Decisions Alpha paragraph. Beta paragraph."
    assert [chunk.text for chunk in chunks] == ["Alpha paragraph. Beta paragraph."]
