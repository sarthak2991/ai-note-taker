"""Held-out quality regression test for the local BGE assistant router."""

import json
from collections import Counter
from pathlib import Path

import pytest

from ai_notes.core.config import Settings
from ai_notes.services.assistant_router import AssistantRoute
from ai_notes.services.embedding_router import (
    LocalNotesEmbeddingRouter,
    SentenceTransformerEmbeddingEncoder,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
GOLDEN_EVALUATION_PATH = (
    REPOSITORY_ROOT / "apps/api/data/notes_assistant_router_golden_eval.json"
)


def _macro_precision(
    expected_routes: list[AssistantRoute], predicted_routes: list[AssistantRoute | None]
) -> float:
    labels = set(expected_routes)
    precisions = []
    for label in labels:
        true_positives = sum(
            expected == label and predicted == label
            for expected, predicted in zip(expected_routes, predicted_routes, strict=True)
        )
        predicted_positives = sum(predicted == label for predicted in predicted_routes)
        precisions.append(true_positives / predicted_positives if predicted_positives else 0.0)
    return sum(precisions) / len(precisions)


def test_local_bge_router_meets_golden_accuracy_and_precision() -> None:
    """Protect held-out intent-routing quality with the checked-in local model."""
    pytest.importorskip("sentence_transformers")
    settings = Settings()
    model_path = REPOSITORY_ROOT / settings.assistant_embedding_model_path
    artifact_path = REPOSITORY_ROOT / settings.assistant_embedding_artifact_path
    if not model_path.exists() or not artifact_path.exists():
        pytest.skip("Local BGE model or assistant router artifact is unavailable.")

    examples = json.loads(GOLDEN_EVALUATION_PATH.read_text(encoding="utf-8"))["examples"]
    expected_routes = [AssistantRoute(example["route"]) for example in examples]
    router = LocalNotesEmbeddingRouter(
        artifact_path=artifact_path,
        encoder=SentenceTransformerEmbeddingEncoder(model_path),
        minimum_score=settings.assistant_embedding_minimum_score,
        minimum_margin=settings.assistant_embedding_minimum_margin,
    )
    predicted_routes = [
        decision.route if (decision := router.route(str(example["text"]))) else None
        for example in examples
    ]

    correct = sum(
        expected == predicted
        for expected, predicted in zip(expected_routes, predicted_routes, strict=True)
    )
    accuracy = correct / len(examples)
    macro_precision = _macro_precision(expected_routes, predicted_routes)
    failures = Counter(
        f"{expected.value}->{predicted.value if predicted else 'abstain'}"
        for expected, predicted in zip(expected_routes, predicted_routes, strict=True)
        if expected != predicted
    )
    metrics_message = (
        "BGE golden routing metrics "
        f"accuracy={accuracy:.1%} macro_precision={macro_precision:.1%} "
        f"examples={len(examples)} failures={dict(failures)}"
    )
    print(metrics_message)

    assert accuracy >= 0.95, metrics_message
    assert macro_precision >= 0.95, metrics_message
