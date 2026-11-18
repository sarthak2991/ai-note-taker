"""Local embedding contracts with no network or persistence dependency."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol


class EmbeddingEncoder(Protocol):
    def encode(self, text: str) -> tuple[float, ...]: ...

    def encode_many(
        self, texts: Sequence[str], *, batch_size: int = 8
    ) -> tuple[tuple[float, ...], ...]: ...


class SentenceTransformerEmbeddingEncoder:
    """Load a sentence-transformers model from disk without runtime downloads."""

    def __init__(self, model_path: str | Path) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Content embedding model is missing: {path}")
        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "sentence-transformers is required for content embeddings."
            ) from error
        self._model = SentenceTransformer(str(path), local_files_only=True)

    def encode(self, text: str) -> tuple[float, ...]:
        values = self._model.encode(text, normalize_embeddings=True)
        return tuple(float(value) for value in values)

    def encode_many(
        self, texts: Sequence[str], *, batch_size: int = 8
    ) -> tuple[tuple[float, ...], ...]:
        """Embed local text in bounded batches without changing output order."""
        if batch_size < 1:
            raise ValueError("embedding_batch_size_must_be_positive")
        if not texts:
            return ()
        values = self._model.encode(
            list(texts), batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return tuple(tuple(float(value) for value in vector) for vector in values)
