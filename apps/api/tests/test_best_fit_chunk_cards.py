import json

import httpx
import pytest

from ai_notes.integrations.groq_chunk_cards import (
    ChunkCardQuotaError,
    GroqChunkCardProvider,
    ProviderAuthenticationError,
)
from ai_notes.services.best_fit_chunk_cards import BestFitChunkCardProvider
from ai_notes.services.sequential_chunk_cards import SequentialChunkCardProvider


class FakeCardProvider:
    def __init__(self, name: str, capacity: int, *, fails: Exception | None = None) -> None:
        self.provider_name = name
        self.model = f"{name}-model"
        self.models = (self.model,)
        self.target_input_tokens = capacity
        self.fails = fails
        self.calls: list[list[str]] = []

    def estimate_input_tokens(self, *, chunks: list[dict[str, object]]) -> int:
        return sum(len(str(chunk["text"])) for chunk in chunks)

    def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool:
        return estimated_input_tokens <= self.target_input_tokens

    async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        self.calls.append([str(chunk["chunk_id"]) for chunk in chunks])
        if self.fails:
            raise self.fails
        return [
            {
                "chunk_id": str(chunk["chunk_id"]),
                "description": "A useful card",
                "importance": "core",
                "coverage_roles": ["fact"],
                "_model": self.model,
            }
            for chunk in chunks
        ]


@pytest.mark.anyio
async def test_best_fit_selects_smallest_eligible_provider_and_preserves_provenance() -> None:
    large = FakeCardProvider("large", 1_000)
    small = FakeCardProvider("small", 100)
    selector = BestFitChunkCardProvider([large, small])

    cards = await selector.describe_chunks(
        chunks=[{"chunk_id": "one", "heading": "Heading", "text": "evidence"}]
    )

    assert small.calls == [["one"]]
    assert large.calls == []
    assert cards[0]["_provider"] == "small"
    assert cards[0]["_model"] == "small-model"


@pytest.mark.anyio
async def test_best_fit_falls_back_after_provider_failure() -> None:
    first = FakeCardProvider("first", 100, fails=ChunkCardQuotaError(30))
    fallback = FakeCardProvider("fallback", 200)
    selector = BestFitChunkCardProvider([first, fallback])

    cards = await selector.describe_chunks(
        chunks=[{"chunk_id": "one", "heading": "Heading", "text": "evidence"}]
    )

    assert first.calls == [["one"]]
    assert fallback.calls == [["one"]]
    assert cards[0]["_provider"] == "fallback"
    assert cards[0]["_model"] == "fallback-model"


@pytest.mark.anyio
@pytest.mark.parametrize("returned_chunk_id", [None, "unrelated"])
async def test_best_fit_falls_back_after_http_success_with_incomplete_chunk_ids(
    returned_chunk_id: str | None,
) -> None:
    async def respond(_: httpx.Request) -> httpx.Response:
        cards = [] if returned_chunk_id is None else [
            {
                "chunk_id": returned_chunk_id,
                "description": "Wrong chunk response",
                "importance": "core",
                "coverage_roles": ["fact"],
            }
        ]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps({"cards": cards})}}
                ],
                "usage": {"total_tokens": 10},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    first = GroqChunkCardProvider(
        api_key="test-key",
        models=["test-model"],
        base_url="https://provider.test/v1",
        timeout_seconds=10,
        tokens_per_minute=100_000,
        tokens_per_day=1_000_000,
        requests_per_minute=100,
        requests_per_day=1_000,
        output_tokens_per_chunk=100,
        target_input_tokens=100_000,
        client=client,
        provider_name="first",
    )
    fallback = FakeCardProvider("fallback", 200_000)
    selector = BestFitChunkCardProvider([first, fallback])

    try:
        cards = await selector.describe_chunks(
            chunks=[{"chunk_id": "expected", "heading": "Heading", "text": "Evidence"}]
        )
    finally:
        await client.aclose()

    assert cards[0]["chunk_id"] == "expected"
    assert cards[0]["_provider"] == "fallback"
    assert cards[0]["_model"] == "fallback-model"
    assert fallback.calls == [["expected"]]


@pytest.mark.anyio
async def test_best_fit_raises_quota_error_when_all_providers_return_wrong_chunk_ids() -> None:
    request_count = 0

    async def respond(_: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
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
                                            "chunk_id": "unrelated",
                                            "description": "Wrong chunk response",
                                            "importance": "core",
                                            "coverage_roles": ["fact"],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ],
                "usage": {"total_tokens": 10},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    providers = [
        GroqChunkCardProvider(
            api_key="test-key",
            models=["test-model"],
            base_url="https://provider.test/v1",
            timeout_seconds=10,
            tokens_per_minute=100_000,
            tokens_per_day=1_000_000,
            requests_per_minute=100,
            requests_per_day=1_000,
            output_tokens_per_chunk=100,
            client=client,
            provider_name=name,
        )
        for name in ("first", "second")
    ]

    try:
        with pytest.raises(ChunkCardQuotaError):
            await BestFitChunkCardProvider(providers).describe_chunks(
                chunks=[{"chunk_id": "expected", "heading": "Heading", "text": "Evidence"}]
            )
    finally:
        await client.aclose()

    assert request_count == 2


@pytest.mark.anyio
async def test_best_fit_does_not_fallback_after_authentication_failure() -> None:
    invalid_key = FakeCardProvider(
        "invalid", 100, fails=ProviderAuthenticationError("invalid", 401)
    )
    fallback = FakeCardProvider("fallback", 200)
    selector = BestFitChunkCardProvider([invalid_key, fallback])

    with pytest.raises(ProviderAuthenticationError):
        await selector.describe_chunks(
            chunks=[{"chunk_id": "one", "heading": "Heading", "text": "evidence"}]
        )

    assert invalid_key.calls == [["one"]]
    assert fallback.calls == []


@pytest.mark.anyio
async def test_best_fit_splits_failed_batch_and_preserves_all_chunk_ids() -> None:
    # The provider accepts the whole request by its estimate, but its adapter
    # can only serve one chunk at a time. Bisection must happen after failure.
    one_at_a_time = FakeCardProvider("limited", 100)
    original_describe = one_at_a_time.describe_chunks

    async def reject_multi(*, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        if len(chunks) > 1:
            one_at_a_time.calls.append([str(chunk["chunk_id"]) for chunk in chunks])
            raise RuntimeError("batch rejected")
        return await original_describe(chunks=chunks)

    one_at_a_time.describe_chunks = reject_multi  # type: ignore[method-assign]
    selector = BestFitChunkCardProvider([one_at_a_time])
    chunks = [
        {"chunk_id": "one", "heading": "Heading", "text": "a"},
        {"chunk_id": "two", "heading": "Heading", "text": "b"},
    ]

    cards = await selector.describe_chunks(chunks=chunks)

    assert {card["chunk_id"] for card in cards} == {"one", "two"}
    assert ["one", "two"] in one_at_a_time.calls
    assert ["one"] in one_at_a_time.calls
    assert ["two"] in one_at_a_time.calls


def test_sequential_chunk_card_provider_remains_compatible() -> None:
    provider = FakeCardProvider("existing", 100)

    wrapper = SequentialChunkCardProvider([provider])

    assert isinstance(wrapper, BestFitChunkCardProvider)
    assert wrapper.provider_name == "best_fit"
