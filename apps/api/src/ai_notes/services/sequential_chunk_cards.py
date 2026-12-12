"""Compatibility import for the former sequential card-provider selector."""

from ai_notes.services.best_fit_chunk_cards import BestFitChunkCardProvider


class SequentialChunkCardProvider(BestFitChunkCardProvider):
    """Backward-compatible name for best-fit card provider selection."""
