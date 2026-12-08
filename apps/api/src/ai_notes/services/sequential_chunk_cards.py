"""Sequential provider fallback for ingestion cards."""

from __future__ import annotations

from ai_notes.integrations.groq_chunk_cards import ChunkCardQuotaError, ProviderAuthenticationError


class SequentialChunkCardProvider:
    """Use the smallest eligible provider first; never fan out requests concurrently."""

    def __init__(self, providers: list[object]) -> None:
        self.providers = providers
        self.provider_name = "sequential"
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
        eligible: list[tuple[int, object]] = []
        for provider in self.providers:
            estimate = provider.estimate_input_tokens(chunks=chunks)
            if not provider.can_accept(estimated_input_tokens=estimate, chunk_count=len(chunks)):
                continue
            eligible.append((self._capacity(provider, len(chunks)), provider))
        for _, provider in sorted(eligible, key=lambda value: value[0]):
            estimate = provider.estimate_input_tokens(chunks=chunks)
            try:
                cards = await provider.describe_chunks(chunks=chunks)
                return [{**card, "_provider": provider.provider_name} for card in cards]
            except ProviderAuthenticationError:
                raise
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
