"""Local embedding contracts with no network or persistence dependency."""

from pathlib import Path
from typing import Protocol


class EmbeddingEncoder(Protocol):
    def encode(self, text: str) -> tuple[float, ...]: ...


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
