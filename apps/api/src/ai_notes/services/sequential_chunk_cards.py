"""Sequential provider fallback for ingestion cards."""

from __future__ import annotations

from ai_notes.integrations.groq_chunk_cards import ChunkCardQuotaError


class SequentialChunkCardProvider:
    """Try one provider at a time; never fan out ingestion requests concurrently."""

    def __init__(self, providers: list[object]) -> None:
        self.providers = providers
        self.provider_name = "sequential"
        self.model = getattr(providers[0], "model", "unconfigured") if providers else "unconfigured"
        self.models = tuple(getattr(provider, "model", "unknown") for provider in providers)

    def estimate_input_tokens(self, *, chunks: list[dict[str, object]]) -> int:
        for provider in self.providers:
            estimate = provider.estimate_input_tokens(chunks=chunks)
            if provider.can_accept(estimated_input_tokens=estimate, chunk_count=len(chunks)):
                return estimate
        return self.providers[0].estimate_input_tokens(chunks=chunks)

    def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool:
        # The service supplies Gemini's estimate for packing; the active provider
        # makes the final admission decision immediately before its sequential call.
        return bool(self.providers) and estimated_input_tokens <= min(
            getattr(provider, "target_input_tokens", estimated_input_tokens)
            for provider in self.providers
        )

    async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        errors: list[Exception] = []
        for provider in self.providers:
            estimate = provider.estimate_input_tokens(chunks=chunks)
            if not provider.can_accept(estimated_input_tokens=estimate, chunk_count=len(chunks)):
                continue
            try:
                return await provider.describe_chunks(chunks=chunks)
            except (ChunkCardQuotaError, RuntimeError) as error:
                errors.append(error)
        # A large Gemini-sized batch may exceed Groq's 8K free-tier budget.
        # Repack only after higher-context providers have failed, retaining any
        # successful cards from independently valid smaller calls.
        if len(chunks) > 1:
            midpoint = len(chunks) // 2
            return [
                *(await self.describe_chunks(chunks=chunks[:midpoint])),
                *(await self.describe_chunks(chunks=chunks[midpoint:])),
            ]
        raise ChunkCardQuotaError(60) from (errors[-1] if errors else None)
