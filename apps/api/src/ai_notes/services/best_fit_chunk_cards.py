"""Best-fit provider fallback for ingestion chunk cards."""

from __future__ import annotations

import logging

from ai_notes.integrations.groq_chunk_cards import (
    ChunkCardQuotaError,
    ProviderAuthenticationError,
)

logger = logging.getLogger(__name__)


class _InvalidChunkCardResponse(RuntimeError):
    def __init__(self, *, reason: str, expected: int, received: int) -> None:
        super().__init__("chunk_card_response_invalid")
        self.reason = reason
        self.expected = expected
        self.received = received


class BestFitChunkCardProvider:
    """Choose the smallest eligible card provider, then fall back on retryable failures."""

    def __init__(self, providers: list[object]) -> None:
        self.providers = providers
        self.provider_name = "best_fit"
        self.model_names = (self.provider_name, *tuple(
            str(getattr(provider, "provider_name", ""))
            for provider in providers
            if getattr(provider, "provider_name", None)
        ))
        self.model = getattr(providers[0], "model", "unconfigured") if providers else "unconfigured"
        configured_models: list[str] = []
        for provider in providers:
            provider_models = getattr(provider, "models", None)
            if isinstance(provider_models, (list, tuple)) and provider_models:
                configured_models.extend(str(model) for model in provider_models)
            else:
                configured_models.append(str(getattr(provider, "model", "unknown")))
        self.models = tuple(dict.fromkeys(configured_models))

    def estimate_input_tokens(self, *, chunks: list[dict[str, object]]) -> int:
        for provider in self.providers:
            estimate = provider.estimate_input_tokens(chunks=chunks)
            if provider.can_accept(estimated_input_tokens=estimate, chunk_count=len(chunks)):
                return estimate
        return self.providers[0].estimate_input_tokens(chunks=chunks)

    def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool:
        return any(
            provider.can_accept(
                estimated_input_tokens=estimated_input_tokens, chunk_count=chunk_count
            )
            for provider in self.providers
        )

    async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        errors: list[Exception] = []
        eligible: list[tuple[int, int, object]] = []
        for index, provider in enumerate(self.providers):
            estimate = provider.estimate_input_tokens(chunks=chunks)
            if not provider.can_accept(estimated_input_tokens=estimate, chunk_count=len(chunks)):
                continue
            eligible.append((self._capacity(provider, len(chunks)), index, provider))
        for _, _, provider in sorted(eligible, key=lambda value: (value[0], value[1])):
            try:
                cards = self._validated_response(
                    await provider.describe_chunks(chunks=chunks), chunks
                )
                return [{**card, "_provider": provider.provider_name} for card in cards]
            except ProviderAuthenticationError:
                raise
            except (ChunkCardQuotaError, RuntimeError) as error:
                errors.append(error)
                if isinstance(error, _InvalidChunkCardResponse):
                    logger.warning(
                        "Chunk card provider response rejected scope=system "
                        "operation_id=chunk_card_generation provider=%s model=%s "
                        "reason=%s expected_cards=%s received_cards=%s",
                        getattr(provider, "provider_name", "unknown"),
                        getattr(provider, "model", "unknown"),
                        error.reason,
                        error.expected,
                        error.received,
                    )
                logger.warning(
                    "Chunk card provider fallback scope=system "
                    "operation_id=chunk_card_generation provider=%s model=%s error_type=%s",
                    getattr(provider, "provider_name", "unknown"),
                    getattr(provider, "model", "unknown"),
                    type(error).__name__,
                )
        # A larger provider may fail with a request-size limit not reflected in
        # local estimates. Repack only after all eligible models have failed.
        if len(chunks) > 1:
            midpoint = len(chunks) // 2
            return [
                *(await self.describe_chunks(chunks=chunks[:midpoint])),
                *(await self.describe_chunks(chunks=chunks[midpoint:])),
            ]
        raise ChunkCardQuotaError(60) from (errors[-1] if errors else None)

    @staticmethod
    def _validated_response(
        cards: object, chunks: list[dict[str, object]]
    ) -> list[dict[str, object]]:
        """Reject successful replies that do not cover the requested chunks exactly."""
        expected_ids = [str(chunk["chunk_id"]) for chunk in chunks]
        if not isinstance(cards, list):
            raise _InvalidChunkCardResponse(
                reason="not_a_list", expected=len(expected_ids), received=0
            )
        if any(not isinstance(card, dict) for card in cards):
            raise _InvalidChunkCardResponse(
                reason="invalid_card", expected=len(expected_ids), received=len(cards)
            )

        received_cards = [card for card in cards if isinstance(card, dict)]
        received_ids = [card.get("chunk_id") for card in received_cards]
        expected_set = set(expected_ids)
        if any(
            not isinstance(chunk_id, str) or chunk_id not in expected_set
            for chunk_id in received_ids
        ):
            raise _InvalidChunkCardResponse(
                reason="mismatched_ids", expected=len(expected_ids), received=len(cards)
            )
        if len(set(received_ids)) != len(received_ids):
            raise _InvalidChunkCardResponse(
                reason="duplicate_ids", expected=len(expected_ids), received=len(cards)
            )
        if set(received_ids) != expected_set:
            raise _InvalidChunkCardResponse(
                reason="incomplete_ids", expected=len(expected_ids), received=len(cards)
            )
        for card in received_cards:
            roles = card.get("coverage_roles")
            topics = card.get("topics", [])
            if (
                not isinstance(card.get("description"), str)
                or not card["description"]
                or not isinstance(card.get("importance"), str)
                or not isinstance(roles, (list, tuple))
                or any(not isinstance(role, str) for role in roles)
                or not isinstance(topics, (list, tuple))
                or any(not isinstance(topic, str) for topic in topics)
            ):
                raise _InvalidChunkCardResponse(
                    reason="incomplete_fields", expected=len(expected_ids), received=len(cards)
                )
        return received_cards

    @staticmethod
    def _capacity(provider: object, chunk_count: int) -> int:
        """Rank eligible adapters by the smallest usable input budget."""
        target = getattr(provider, "target_input_tokens", None)
        if isinstance(target, int):
            return target
        tokens_per_minute = getattr(provider, "tokens_per_minute", None)
        output_per_chunk = getattr(provider, "output_tokens_per_chunk", 0)
        if isinstance(tokens_per_minute, int) and isinstance(output_per_chunk, int):
            return max(0, tokens_per_minute - chunk_count * output_per_chunk)
        return 1_000_000_000
