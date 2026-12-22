from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock
from time import sleep
from types import SimpleNamespace

import pytest

from ai_notes.api import dependencies


class FakeEncoder:
    def encode(self, text: str) -> tuple[float, ...]:
        return (float(len(text)),)

    def encode_many(
        self, texts: list[str], *, batch_size: int = 8
    ) -> tuple[tuple[float, ...], ...]:
        return tuple(self.encode(text) for text in texts)


class FakeOnboarding:
    drive_gateway = object()


def _clear_dependency_caches() -> None:
    dependencies.get_workspace_service.cache_clear()
    dependencies.get_retrieval_service.cache_clear()
    dependencies._embedding_encoder_providers.clear()


@pytest.fixture(autouse=True)
def clear_dependency_caches() -> None:
    _clear_dependency_caches()
    yield
    _clear_dependency_caches()


def _settings() -> SimpleNamespace:
    return SimpleNamespace(
        content_embedding_model_path="/fake/model",
        content_embedding_model_name="fake-embedding-model",
        content_embedding_model_revision="fake-v1",
        embedding_batch_size=4,
        create_cross_encoder_model_path="/fake/reranker",
        groq_models=(),
    )


def test_workspace_and_retrieval_share_one_encoder_during_concurrent_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed: list[FakeEncoder] = []
    constructor_lock = Lock()
    start = Barrier(2)

    def build_encoder(_: str) -> FakeEncoder:
        sleep(0.03)
        encoder = FakeEncoder()
        with constructor_lock:
            constructed.append(encoder)
        return encoder

    monkeypatch.setattr(dependencies, "get_settings", _settings)
    monkeypatch.setattr(dependencies, "get_onboarding_service", FakeOnboarding)
    monkeypatch.setattr(dependencies, "SentenceTransformerEmbeddingEncoder", build_encoder)
    monkeypatch.setattr(
        dependencies,
        "CrossEncoderChunkReranker",
        lambda _: object(),
    )

    def build_workspace() -> object:
        start.wait()
        return dependencies.get_workspace_service()

    def build_retrieval() -> object:
        start.wait()
        return dependencies.get_retrieval_service()

    with ThreadPoolExecutor(max_workers=2) as executor:
        workspace_future = executor.submit(build_workspace)
        retrieval_future = executor.submit(build_retrieval)
        workspace = workspace_future.result()
        retrieval = retrieval_future.result()

    assert len(constructed) == 1
    assert workspace is not None
    assert retrieval is not None
    assert workspace.ingestion.embeddings.encoder is constructed[0]  # type: ignore[attr-defined]
    assert retrieval.encoder is constructed[0]  # type: ignore[union-attr]


@pytest.mark.parametrize("failure", [FileNotFoundError, RuntimeError])
def test_missing_or_unavailable_encoder_preserves_optional_service_behavior(
    monkeypatch: pytest.MonkeyPatch, failure: type[Exception]
) -> None:
    def unavailable_encoder(_: str) -> FakeEncoder:
        raise failure("model unavailable")

    monkeypatch.setattr(dependencies, "get_settings", _settings)
    monkeypatch.setattr(dependencies, "get_onboarding_service", FakeOnboarding)
    monkeypatch.setattr(
        dependencies, "SentenceTransformerEmbeddingEncoder", unavailable_encoder
    )
    monkeypatch.setattr(
        dependencies,
        "CrossEncoderChunkReranker",
        lambda _: object(),
    )

    workspace = dependencies.get_workspace_service()
    retrieval = dependencies.get_retrieval_service()

    assert workspace.ingestion.embeddings is None
    assert retrieval is None
