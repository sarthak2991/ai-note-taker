from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def test_production_compose_separates_slim_api_from_ml_worker_images() -> None:
    dockerfile = (REPOSITORY_ROOT / "apps/api/Dockerfile").read_text()
    compose = (REPOSITORY_ROOT / "compose.production.yaml").read_text()

    assert "FROM python:3.12-slim AS model-init" in dockerfile
    assert "FROM python:3.12-slim AS dependency-manifests" in dockerfile
    assert "FROM api-dependencies AS api" in dockerfile
    assert "ARG INSTALL_ML_DEPS=false" in dockerfile
    assert "INSTALL_ML_DEPS" in compose
    assert dockerfile.count("ARG INSTALL_ML_DEPS=false") == 2
    assert compose.count("INSTALL_ML_DEPS: ${AI_NOTES_INSTALL_ML_DEPS:-false}") == 2
    assert "project['project']['optional-dependencies']['document']" in dockerfile
    assert "project['project']['optional-dependencies']['ml']" in dockerfile
    assert '"/build/ai_kit"' in dockerfile
    assert "FROM worker-dependencies AS worker" in dockerfile
    assert "COPY packages/ai_kit/pyproject.toml /build/ai_kit/pyproject.toml" in dockerfile
    assert "--no-build-isolation --no-deps" in dockerfile
    assert "target: api" in compose
    assert "target: worker" in compose
    assert "target: model-init" in compose
    assert "image: ai-notes-worker:production" in compose
    assert "cross-encoder/ms-marco-MiniLM-L-6-v2" in compose
    assert "AI_NOTES_CREATE_CROSS_ENCODER_MODEL_PATH" in compose
