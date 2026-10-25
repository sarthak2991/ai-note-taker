import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ai_notes.services.assistant_router import AssistantRoute

logger = logging.getLogger(__name__)


class EmbeddingEncoder(Protocol):
    def encode(self, text: str) -> tuple[float, ...]: ...


@dataclass(frozen=True)
class EmbeddingRouteDecision:
    route: AssistantRoute
    top_score: float
    runner_up_score: float

    @property
    def margin(self) -> float:
        return self.top_score - self.runner_up_score


class SentenceTransformerEmbeddingEncoder:
    """Loads only a local sentence-transformers model; no runtime download occurs."""

    def __init__(self, model_path: str | Path) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Assistant embedding model is missing: {path}")
        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "sentence-transformers is required for embedding routing."
            ) from error
        self._model = SentenceTransformer(str(path), local_files_only=True)

    def encode(self, text: str) -> tuple[float, ...]:
        values = self._model.encode(text, normalize_embeddings=True)
        return tuple(float(value) for value in values)


class LocalNotesEmbeddingRouter:
    """Scores a Notes-specific labelled query set without sending prompts off-device."""

    def __init__(
        self,
        *,
        artifact_path: str | Path,
        encoder: EmbeddingEncoder,
        minimum_score: float,
        minimum_margin: float,
    ) -> None:
        payload = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
        records = payload.get("records")
        if not isinstance(records, list) or not records:
            raise ValueError("Assistant embedding artifact has no records.")
        self._records: tuple[tuple[AssistantRoute, tuple[float, ...]], ...] = tuple(
            self._record(value) for value in records
        )
        self._encoder = encoder
        self._minimum_score = minimum_score
        self._minimum_margin = minimum_margin

    def route(self, prompt: str) -> EmbeddingRouteDecision | None:
        vector = self._encoder.encode(" ".join(prompt.split()))
        if not vector:
            return None
        scores: dict[AssistantRoute, float] = {}
        for route, exemplar in self._records:
            if len(vector) != len(exemplar):
                raise ValueError("Assistant embedding dimensions do not match.")
            score = sum(left * right for left, right in zip(vector, exemplar, strict=True))
            scores[route] = max(scores.get(route, float("-inf")), score)
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if not ranked:
            return None
        route, top_score = ranked[0]
        runner_up_score = ranked[1][1] if len(ranked) > 1 else float("-inf")
        decision = EmbeddingRouteDecision(route, top_score, runner_up_score)
        if decision.top_score < self._minimum_score or decision.margin < self._minimum_margin:
            logger.info("Assistant embedding route uncertain scope=system")
            return None
        logger.info("Assistant embedding route selected scope=system route=%s", route.value)
        return decision

    @staticmethod
    def _record(value: object) -> tuple[AssistantRoute, tuple[float, ...]]:
        if not isinstance(value, dict):
            raise ValueError("Assistant embedding record is invalid.")
        try:
            route = AssistantRoute(str(value["route"]))
            vector = tuple(float(item) for item in value["embedding"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Assistant embedding record is invalid.") from error
        if not vector:
            raise ValueError("Assistant embedding record has no vector.")
        return route, vector
