import pytest

from ai_notes.integrations.groq_chunk_cards import (
    ChunkCardQuotaError,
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
