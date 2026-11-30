import json
import logging
from pathlib import Path

import httpx
import pytest

from ai_notes.core.config import Settings
from ai_notes.integrations.generative_ai import (
    BestFitGenerativeAiProvider,
    GeneratedProposal,
    GeneratedResult,
    GroqChatProvider,
    GroundingSource,
    SectionPatch,
)
from ai_notes.integrations.groq_chunk_cards import ChunkCardQuotaError, GroqChunkCardProvider
from ai_notes.integrations.langchain_models import LangChainModelConfig
from ai_notes.integrations.langchain_provider import LangChainGenerativeAiProvider
from ai_notes.local_lab import (
    LocalApprovedChunkCardProvider,
    LocalApprovedGenerativeAiProvider,
    LocalKnowledgeLab,
    LocalChunk,
    LocalLlmApprovalRequired,
    LocalRetryingGenerativeAiProvider,
    _build_local_clusters,
    _configured_provider_keys,
    _lab_providers,
    _parser,
    _update_sources,
    run_note_action,
)
from ai_notes.services.assistant_outputs import EvaluationRouterDecisionOutput
from ai_notes.services.assistant_routes import AssistantRoute
from ai_notes.services.sequential_chunk_cards import SequentialChunkCardProvider
from evaluation.router_retrieval_evaluation import (
    _available_metadata,
    _validate_llm_metadata,
)


class FakeEmbeddingEncoder:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def encode(self, text: str) -> tuple[float, ...]:
        if "alpha" in text.casefold():
            return (1.0, 0.0)
        return (0.0, 1.0)

    def encode_many(
        self, texts: list[str], *, batch_size: int = 8
    ) -> tuple[tuple[float, ...], ...]:
        self.batch_sizes.append(batch_size)
        return tuple(self.encode(text) for text in texts)


class FakeChunkCardProvider:
    provider_name = "fake_cards"
    model = "test-cards"

    def __init__(self) -> None:
        self.batches: list[list[dict[str, object]]] = []

    def estimate_input_tokens(self, *, chunks: list[dict[str, object]]) -> int:
        return len(chunks)

    def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool:
        return True

    async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        self.batches.append(chunks)
        return [
            {
                "chunk_id": chunk["chunk_id"],
                "description": f"Card for {chunk['heading']}",
                "importance": "core",
                "coverage_roles": ["mechanism"],
            }
            for chunk in chunks
        ]


def _semantic_router_result() -> GeneratedResult:
    return GeneratedResult(
        kind="answer",
        answer=(
            '{"document_title":null,"section_topic":null,"has_equation":false,'
            '"has_table":false,"retrieval_path":"semantic_cluster"}'
        ),
    )


def test_local_evaluation_router_exposes_document_titles_only() -> None:
    lab = LocalKnowledgeLab(encoder=FakeEmbeddingEncoder(), card_provider=FakeChunkCardProvider())
    lab.chunks = [
        LocalChunk(
            id="one",
            source_path="1607.06450v1.pdf",
            source_name="1607.06450v1",
            source_revision="revision",
            ordinal=1,
            text="one",
            section_path=("Introduction",),
            line_start=None,
            line_end=None,
            page_start=None,
            page_end=None,
            vector=[1.0, 0.0],
            description="one",
            importance="core",
            coverage_roles=(),
        ),
        LocalChunk(
            id="two",
            source_path="1706.03762v7.pdf",
            source_name="1706.03762v7",
            source_revision="revision",
            ordinal=1,
            text="two",
            section_path=("Architecture",),
            line_start=None,
            line_end=None,
            page_start=None,
            page_end=None,
            vector=[0.0, 1.0],
            description="two",
            importance="core",
            coverage_roles=(),
        ),
    ]

    assert _available_metadata(lab) == {
        "document_titles": ["1607.06450v1", "1706.03762v7"]
    }


def test_local_evaluation_router_allows_explicit_unlisted_document_title() -> None:
    decision = EvaluationRouterDecisionOutput(
        task_id="Q001",
        query_router_taken="create_note",
        retrieval_pipeline_taken="strict_metadata",
        document_title="unlisted-paper",
        section_topic="Results",
        has_equation=False,
        has_table=False,
    )

    _validate_llm_metadata(
        decision,
        {"document_titles": ["1607.06450v1", "1706.03762v7"]},
        lab=object(),  # type: ignore[arg-type]
    )


@pytest.mark.anyio
async def test_local_lab_writes_heading_aware_card_report_without_database(tmp_path: Path) -> None:
    alpha = tmp_path / "alpha.md"
    beta = tmp_path / "beta.md"
    alpha.write_text("# Alpha\n\nAlpha knowledge.", encoding="utf-8")
    beta.write_text("# Beta\n\nBeta knowledge.", encoding="utf-8")
    encoder = FakeEmbeddingEncoder()
    cards = FakeChunkCardProvider()
    lab = LocalKnowledgeLab(encoder=encoder, card_provider=cards, embedding_batch_size=8)

    await lab.ingest([alpha, beta])
    report_dir = tmp_path / "report"
    lab.write_report(report_dir)

    assert len(lab.chunks) == 2
    assert encoder.batch_sizes == [8, 8]
    assert len(cards.batches) == 1
    assert all(chunk.description.startswith("Card for") for chunk in lab.chunks)
    chunks_report = (report_dir / "chunks.csv").read_text(encoding="utf-8")
    assert chunks_report.count("mechanism") == 2
    assert "description" in chunks_report
    assert not (report_dir / "cards.csv").exists()
    html_report = (report_dir / "report.html").read_text(encoding="utf-8")
    assert "Local knowledge clusters" in html_report
    assert f"{len(lab.chunks)} heading-aware chunk cards across {len(lab.clusters)} semantic clusters" in html_report
    assert all(cluster.id in html_report for cluster in lab.clusters)
    assert "Alpha knowledge." in html_report
    assert "Alpha knowledge." in (report_dir / "chunks.csv").read_text(encoding="utf-8")
    timings = (report_dir / "timings.csv").read_text(encoding="utf-8")
    assert "total_ingestion" in timings
    assert "extract" in timings
    assert "Ingestion timing" in (report_dir / "report.html").read_text(encoding="utf-8")
    knowledge_base = report_dir / "knowledge-base.json"
    loaded = LocalKnowledgeLab.load_knowledge_base(
        knowledge_base,
        encoder=FakeEmbeddingEncoder(),
        card_provider=FakeChunkCardProvider(),
    )
    assert [chunk.id for chunk in loaded.chunks] == [chunk.id for chunk in lab.chunks]
    assert [chunk.description for chunk in loaded.chunks] == [
        chunk.description for chunk in lab.chunks
    ]
    assert {chunk.document_title for chunk in loaded.chunks} == {
        "alpha — Alpha",
        "beta — Beta",
    }
    assert {chunk.section_topic for chunk in loaded.chunks} == {"Alpha", "Beta"}
    assert [chunk.source_name for chunk in loaded.context("Alpha")] == ["alpha"]


def test_local_lab_backfills_production_metadata_for_legacy_indexes(tmp_path: Path) -> None:
    knowledge_base = tmp_path / "legacy-knowledge-base.json"
    knowledge_base.write_text(
        json.dumps(
            {
                "format_version": 2,
                "chunks": [
                    {
                        "id": "legacy",
                        "source_path": "/tmp/report.md",
                        "source_revision": "revision",
                        "ordinal": 0,
                        "text": "Report text",
                        "section_path": ["Executive Summary", "Results"],
                        "line_start": 1,
                        "line_end": 2,
                        "page_start": None,
                        "page_end": None,
                        "vector": [1.0, 0.0],
                        "description": "Report card",
                        "importance": "core",
                        "coverage_roles": [],
                    }
                ],
                "clusters": [],
            }
        ),
        encoding="utf-8",
    )

    loaded = LocalKnowledgeLab.load_knowledge_base(
        knowledge_base,
        encoder=FakeEmbeddingEncoder(),
        card_provider=FakeChunkCardProvider(),
    )

    assert loaded.chunks[0].document_title == "report — Executive Summary"
    assert loaded.chunks[0].section_topic == "Executive Summary > Results"


@pytest.mark.anyio
async def test_local_lab_emits_live_privacy_safe_ingestion_progress(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source = tmp_path / "alpha.md"
    source.write_text("# Alpha\n\nPrivate source text.", encoding="utf-8")
    lab = LocalKnowledgeLab(encoder=FakeEmbeddingEncoder(), card_provider=FakeChunkCardProvider())
    caplog.set_level(logging.INFO, logger="ai_notes.local_lab")

    await lab.ingest([source])

    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "Local ingestion started" in message and "source_count=1" in message for message in messages
    )
    assert any(
        "Local extraction started" in message and "source_name=alpha.md" in message
        for message in messages
    )
    assert any(
        "Local embedding started" in message and "chunk_count=1" in message for message in messages
    )
    assert any("Local card generation complete" in message for message in messages)
    assert any(
        "Local ingestion complete" in message and "chunk_count=1" in message for message in messages
    )
    assert all("Private source text." not in message for message in messages)


@pytest.mark.anyio
async def test_local_lab_can_cluster_without_generating_cards(tmp_path: Path) -> None:
    source = tmp_path / "alpha.md"
    source.write_text("# Alpha\n\nAlpha knowledge.", encoding="utf-8")
    cards = FakeChunkCardProvider()
    lab = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(), card_provider=cards, skip_cards=True
    )

    await lab.ingest([source])

    assert cards.batches == []
    assert lab.clusters
    assert lab.chunks[0].description == "Alpha"
    assert lab.chunks[0].importance == "supporting"
    assert lab.context("Alpha") == lab.chunks


def _experiment_chunks(vectors: list[list[float]]) -> list[LocalChunk]:
    return [
        LocalChunk(
            id=f"chunk-{index}",
            source_path="source.md",
            source_name="source",
            source_revision="revision",
            ordinal=index,
            text=f"Chunk {index}",
            section_path=(f"Section {index}",),
            line_start=None,
            line_end=None,
            page_start=None,
            page_end=None,
            vector=vector,
            description=f"Description {index}",
            importance="core",
            coverage_roles=(),
        )
        for index, vector in enumerate(vectors)
    ]


def test_local_lab_parser_selects_experimental_cluster_algorithm() -> None:
    args = _parser().parse_args(["inspect", "--cluster-algorithm", "hdbscan"])

    assert args.cluster_algorithm == "hdbscan"


def test_local_lab_parser_accepts_cluster_similarity_threshold() -> None:
    args = _parser().parse_args(
        ["inspect", "--cluster-similarity-threshold", "0.85"]
    )

    assert args.cluster_similarity_threshold == 0.85


def test_local_lab_production_threshold_controls_cluster_membership() -> None:
    chunks = _experiment_chunks([[1.0, 0.0], [0.7, 0.71414284]])

    clusters = _build_local_clusters(
        chunks,
        encoder=FakeEmbeddingEncoder(),
        similarity_threshold=0.85,
    )

    assert [cluster.chunk_ids for cluster in clusters] == [
        ("chunk-0",),
        ("chunk-1",),
    ]


def test_local_lab_agglomerative_experiment_uses_cosine_distance_groups() -> None:
    chunks = _experiment_chunks(
        [[1.0, 0.0], [0.98, 0.2], [0.0, 1.0], [0.1, 0.995]]
    )

    clusters = _build_local_clusters(
        chunks, encoder=FakeEmbeddingEncoder(), algorithm="agglomerative"
    )

    assert [cluster.chunk_ids for cluster in clusters] == [
        ("chunk-0", "chunk-1"),
        ("chunk-2", "chunk-3"),
    ]


def test_local_lab_hdbscan_experiment_uses_fixed_parameters_and_keeps_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeHdbscan:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def fit_predict(self, vectors: list[list[float]]) -> list[int]:
            captured["vectors"] = vectors
            return [0, 0, -1]

    monkeypatch.setattr("ai_notes.local_lab.HDBSCAN", FakeHdbscan)
    chunks = _experiment_chunks([[3.0, 4.0], [6.0, 8.0], [1.0, 0.0]])

    clusters = _build_local_clusters(
        chunks, encoder=FakeEmbeddingEncoder(), algorithm="hdbscan"
    )

    assert captured == {
        "min_cluster_size": 3,
        "min_samples": 2,
        "metric": "euclidean",
        "cluster_selection_method": "leaf",
        "vectors": [[0.6, 0.8], [0.6, 0.8], [1.0, 0.0]],
    }
    assert [cluster.chunk_ids for cluster in clusters] == [
        ("chunk-0", "chunk-1"),
        ("chunk-2",),
    ]


@pytest.mark.anyio
async def test_local_lab_waits_and_retries_the_current_card_batch_after_quota_exhaustion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class QuotaThenSuccessProvider(FakeChunkCardProvider):
        def __init__(self) -> None:
            super().__init__()
            self.attempts = 0

        async def describe_chunks(
            self, *, chunks: list[dict[str, object]]
        ) -> list[dict[str, object]]:
            self.attempts += 1
            if self.attempts == 1:
                raise ChunkCardQuotaError(7)
            return await super().describe_chunks(chunks=chunks)

    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr("ai_notes.local_lab.asyncio.sleep", sleep)
    source = tmp_path / "alpha.md"
    source.write_text("# Alpha\n\nAlpha knowledge.", encoding="utf-8")
    provider = QuotaThenSuccessProvider()

    lab = LocalKnowledgeLab(encoder=FakeEmbeddingEncoder(), card_provider=provider)
    await lab.ingest([source])

    assert waits == [7]
    assert provider.attempts == 2
    assert len(lab.chunks) == 1


@pytest.mark.anyio
async def test_local_lab_reuses_successful_groq_card_batches_after_a_retry(tmp_path: Path) -> None:
    class FakeGroqCardProvider(FakeChunkCardProvider):
        provider_name = "groq"
        model = "test-groq"
        models = ("test-groq",)

    source = tmp_path / "topics.md"
    source.write_text(
        "\n\n".join(f"# Topic {index}\n\nAlpha knowledge {index}." for index in range(7)),
        encoding="utf-8",
    )
    cache_dir = tmp_path / "groq-card-cache"
    first_provider = FakeGroqCardProvider()
    first_run = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=first_provider,
        groq_card_cache_dir=cache_dir,
    )
    await first_run.ingest([source])

    retry_provider = FakeGroqCardProvider()
    retry = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=retry_provider,
        groq_card_cache_dir=cache_dir,
    )
    await retry.ingest([source])

    assert len(first_provider.batches) >= 1
    assert retry_provider.batches == []
    assert len(list(cache_dir.glob("*.json"))) == 7
    assert [chunk.description for chunk in retry.chunks] == [
        chunk.description for chunk in first_run.chunks
    ]


@pytest.mark.anyio
async def test_local_lab_reuses_groq_cards_when_the_same_source_moves(tmp_path: Path) -> None:
    class FakeGroqCardProvider(FakeChunkCardProvider):
        provider_name = "groq"
        model = "test-groq"
        models = ("test-groq",)

    first_source = tmp_path / "first" / "source.md"
    second_source = tmp_path / "second" / "source.md"
    first_source.parent.mkdir()
    second_source.parent.mkdir()
    content = "# Alpha\n\nAlpha knowledge."
    first_source.write_text(content, encoding="utf-8")
    second_source.write_text(content, encoding="utf-8")
    cache_dir = tmp_path / "groq-card-cache"
    first_provider = FakeGroqCardProvider()
    first_run = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=first_provider,
        groq_card_cache_dir=cache_dir,
    )
    await first_run.ingest([first_source])

    moved_provider = FakeGroqCardProvider()
    moved_run = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=moved_provider,
        groq_card_cache_dir=cache_dir,
    )
    await moved_run.ingest([second_source])

    assert len(first_provider.batches) == 1
    assert moved_provider.batches == []
    assert first_run.chunks[0].id != moved_run.chunks[0].id
    assert moved_run.chunks[0].description == first_run.chunks[0].description


@pytest.mark.anyio
async def test_local_lab_retries_any_groq_card_provider_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingGroqCardProvider(FakeChunkCardProvider):
        provider_name = "groq"
        model = "test-groq"
        models = ("test-groq",)

        def __init__(self) -> None:
            super().__init__()
            self.attempts = 0

        async def describe_chunks(
            self, *, chunks: list[dict[str, object]]
        ) -> list[dict[str, object]]:
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("provider unavailable")
            return await super().describe_chunks(chunks=chunks)

    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr("ai_notes.local_lab.asyncio.sleep", sleep)
    source = tmp_path / "alpha.md"
    source.write_text("# Alpha\n\nAlpha knowledge.", encoding="utf-8")
    provider = FailingGroqCardProvider()

    await LocalKnowledgeLab(encoder=FakeEmbeddingEncoder(), card_provider=provider).ingest([source])

    assert provider.attempts == 2
    assert waits == [5]


@pytest.mark.anyio
async def test_local_lab_retries_any_groq_proposal_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingGroqProposalProvider:
        provider_name = "groq"
        model = "test-groq"

        def __init__(self) -> None:
            self.attempts = 0

        async def generate(self, **_: object) -> GeneratedResult:
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("provider unavailable")
            return GeneratedResult(kind="answer", answer="Recovered")

    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr("ai_notes.local_lab.asyncio.sleep", sleep)
    provider = FailingGroqProposalProvider()

    result = await LocalRetryingGenerativeAiProvider(provider).generate(prompt="retry")  # type: ignore[arg-type]

    assert result.answer == "Recovered"
    assert provider.attempts == 2
    assert waits == [5]


@pytest.mark.anyio
async def test_local_lab_retries_invalid_proposal_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class InvalidThenValidProvider:
        provider_name = "groq"
        model = "test-groq"

        def __init__(self) -> None:
            self.attempts = 0

        async def generate(self, **values: object) -> GeneratedResult:
            if values["route"] == AssistantRoute.CREATE_RETRIEVAL_FILTER:
                return _semantic_router_result()
            self.attempts += 1
            sources = values["sources"]
            assert isinstance(sources, list) and sources
            source_ref = "unknown-chunk" if self.attempts == 1 else sources[0].ref
            return GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="create_note",
                    target_id=None,
                    name="Retry.md",
                    content="# Retry",
                    tag_ids=(),
                    preview="retry",
                    reason="test",
                    source_refs=(source_ref,),
                ),
            )

    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr("ai_notes.local_lab.asyncio.sleep", sleep)
    source = tmp_path / "retry.md"
    source.write_text("# Retry\n\nEvidence.", encoding="utf-8")
    lab = LocalKnowledgeLab(encoder=FakeEmbeddingEncoder(), card_provider=FakeChunkCardProvider())
    await lab.ingest([source])
    provider = InvalidThenValidProvider()

    proposal_path = await run_note_action(
        lab=lab,
        route=AssistantRoute.CREATE_NOTE,
        prompt="Create a retry note",
        provider=provider,  # type: ignore[arg-type]
        output_dir=tmp_path / "output",
        notes_dir=tmp_path / "notes",
    )

    assert proposal_path.is_file()
    assert provider.attempts == 2
    assert waits == [5]


@pytest.mark.anyio
async def test_local_lab_reuses_persisted_pdf_ocr_on_later_ingestion(
    tmp_path: Path,
) -> None:
    class CountingPdfConverter:
        def __init__(self) -> None:
            self.calls = 0

        def convert(self, *, raw: bytes, filename: str, mime_type: str) -> str:
            self.calls += 1
            return "# Converted\n\nConverted PDF content."

    source = tmp_path / "source.pdf"
    source.write_bytes(b"pdf bytes")
    converter = CountingPdfConverter()
    cache_dir = tmp_path / "ocr-cache"

    first_run = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=FakeChunkCardProvider(),
        converter=converter,
        ocr_cache_dir=cache_dir,
    )
    await first_run.ingest([source])

    retry = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=FakeChunkCardProvider(),
        converter=converter,
        ocr_cache_dir=cache_dir,
    )
    await retry.ingest([source])

    assert converter.calls == 1
    assert len(list(cache_dir.glob("*.json"))) == 1
    assert [chunk.text for chunk in retry.chunks] == ["Converted PDF content."]


def test_local_lab_update_retrieval_selects_matching_markdown_section(tmp_path: Path) -> None:
    note = tmp_path / "target.md"
    note.write_text("# Alpha\n\nAlpha details.\n\n# Beta\n\nBeta details.", encoding="utf-8")

    sources = _update_sources(
        target_note=note,
        target_id="target-note-id",
        prompt="Alpha",
        encoder=FakeEmbeddingEncoder(),
    )

    assert sources[0].section_path == ("Alpha",)
    assert "Alpha details." in sources[0].content
    assert all("Beta details." not in source.content for source in sources[:1])


@pytest.mark.anyio
async def test_local_lab_creates_and_updates_only_local_markdown(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.md"
    source.write_text("# Alpha\n\nAlpha knowledge.", encoding="utf-8")

    class FakeProvider(FakeChunkCardProvider):
        def __init__(self, **_: object) -> None:
            super().__init__()

        async def generate(self, **kwargs: object) -> GeneratedResult:
            if kwargs["route"] == AssistantRoute.CREATE_RETRIEVAL_FILTER:
                return _semantic_router_result()
            sources = kwargs["sources"]
            assert isinstance(sources, list)
            evidence_ref = sources[0].ref
            route = kwargs["route"]
            if route == AssistantRoute.CREATE_NOTE:
                proposal = GeneratedProposal(
                    operation="create_note",
                    target_id=None,
                    name="Brief.md",
                    content="# Brief\n\nCreated locally.",
                    tag_ids=(),
                    preview="brief",
                    reason="test",
                    source_refs=(evidence_ref,),
                )
            else:
                target = next(item.note_id for item in sources if item.ref == "target-note")
                proposal = GeneratedProposal(
                    operation="update_note",
                    target_id=target,
                    name=None,
                    content=None,
                    tag_ids=(),
                    preview="update",
                    reason="test",
                    source_refs=(evidence_ref,),
                    patches=(
                        SectionPatch(section="Risks", operation="add", content="Local risk."),
                    ),
                )
            return GeneratedResult(kind="proposal", proposal=proposal)

    lab = LocalKnowledgeLab(encoder=FakeEmbeddingEncoder(), card_provider=FakeProvider())
    await lab.ingest([source])
    output_dir = tmp_path / "output"
    notes_dir = tmp_path / "notes"
    created = await run_note_action(
        lab=lab,
        route=AssistantRoute.CREATE_NOTE,
        prompt="Create an alpha brief",
        provider=FakeProvider(),
        output_dir=output_dir,
        notes_dir=notes_dir,
        apply=True,
    )
    assert created.read_text(encoding="utf-8") == "# Brief\n\nCreated locally.\n"

    updated = await run_note_action(
        lab=lab,
        route=AssistantRoute.UPDATE_NOTE,
        prompt="Add risks",
        provider=FakeProvider(),
        output_dir=output_dir,
        notes_dir=notes_dir,
        target_note=created,
        apply=True,
    )
    assert updated == created
    assert "# Risks\nLocal risk." in created.read_text(encoding="utf-8")
    assert (output_dir / "note_proposal.json").is_file()


@pytest.mark.anyio
async def test_local_lab_create_can_limit_evidence_to_selected_source_paths(tmp_path: Path) -> None:
    alpha = tmp_path / "alpha.md"
    beta = tmp_path / "nested" / "beta.md"
    beta.parent.mkdir()
    alpha.write_text("# Alpha\n\nAlpha knowledge.", encoding="utf-8")
    beta.write_text("# Beta\n\nBeta knowledge.", encoding="utf-8")

    class FakeProvider(FakeChunkCardProvider):
        async def generate(self, **kwargs: object) -> GeneratedResult:
            if kwargs["route"] == AssistantRoute.CREATE_RETRIEVAL_FILTER:
                return _semantic_router_result()
            sources = kwargs["sources"]
            assert isinstance(sources, list)
            assert [source.name for source in sources] == ["beta"]
            return GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="create_note",
                    target_id=None,
                    name="Brief.md",
                    content="# Brief\n\nBeta only.",
                    tag_ids=(),
                    preview="brief",
                    reason="test",
                    source_refs=(sources[0].ref,),
                ),
            )

    lab = LocalKnowledgeLab(encoder=FakeEmbeddingEncoder(), card_provider=FakeProvider())
    await lab.ingest([alpha, beta])

    proposal = await run_note_action(
        lab=lab,
        route=AssistantRoute.CREATE_NOTE,
        prompt="Create a beta brief",
        provider=FakeProvider(),
        output_dir=tmp_path / "output",
        notes_dir=tmp_path / "notes",
        source_paths=[beta.parent],
    )

    assert proposal.name == "note_proposal.json"


@pytest.mark.anyio
async def test_local_lab_create_context_routes_strict_metadata_to_exact_local_filters(
    tmp_path: Path,
) -> None:
    alpha = tmp_path / "alpha.md"
    beta = tmp_path / "beta.md"
    alpha.write_text("# Alpha\n\nAlpha knowledge.", encoding="utf-8")
    beta.write_text("# Beta\n\nBeta knowledge.", encoding="utf-8")

    class StrictRouterProvider(FakeChunkCardProvider):
        def __init__(self) -> None:
            super().__init__()
            self.router_calls = 0
            self.router_prompt = ""

        async def generate(self, **kwargs: object) -> GeneratedResult:
            assert kwargs["route"] == AssistantRoute.CREATE_RETRIEVAL_FILTER
            self.router_calls += 1
            self.router_prompt = str(kwargs["prompt"])
            return GeneratedResult(
                kind="answer",
                answer=(
                    '{"document_title":"alpha — Alpha","section_topic":"Alpha",'
                    '"has_equation":false,"has_table":false,'
                    '"retrieval_path":"strict_metadata"}'
                ),
            )

    lab = LocalKnowledgeLab(encoder=FakeEmbeddingEncoder(), card_provider=FakeChunkCardProvider())
    await lab.ingest([alpha, beta])
    provider = StrictRouterProvider()

    evidence = await lab.create_context("Create an alpha note", provider=provider)

    assert provider.router_calls == 1
    assert "AVAILABLE DOCUMENT TITLES" not in provider.router_prompt
    assert [chunk.source_name for chunk in evidence] == ["alpha"]


def test_local_lab_strict_fallback_excludes_boilerplate_without_reranking() -> None:
    class FailingReranker:
        def score(self, *_: object) -> list[float]:
            raise AssertionError("strict fallback must not rerank")

    def chunk(chunk_id: str, ordinal: int, importance: str) -> LocalChunk:
        return LocalChunk(
            id=chunk_id, source_path=f"{chunk_id}.md", source_name="paper",
            source_revision="revision", ordinal=ordinal, text=f"Evidence {chunk_id}",
            section_path=("Overview",), line_start=None, line_end=None, page_start=None,
            page_end=None, vector=[0.0, 1.0], description="General overview",
            importance=importance, coverage_roles=(),
        )

    lab = LocalKnowledgeLab(encoder=FakeEmbeddingEncoder(), card_provider=FakeChunkCardProvider())
    lab.chunks = [
        chunk("boilerplate", 1, "boilerplate"),
        chunk("later", 3, "supporting"),
        chunk("first", 2, "core"),
    ]

    evidence = lab.strict_metadata_context(
        "Interview briefing", source_paths=None, document_title="paper", section_topic=None,
        has_equation=False, has_table=False, reranker=FailingReranker(),
        rerank_retention_fraction=0.15,
    )

    assert [chunk.id for chunk in evidence] == ["first", "later"]


def test_local_lab_rejects_unindexed_selected_source_paths(tmp_path: Path) -> None:
    source = tmp_path / "source.md"
    source.write_text("# Alpha\n\nAlpha knowledge.", encoding="utf-8")
    lab = LocalKnowledgeLab(encoder=FakeEmbeddingEncoder(), card_provider=FakeChunkCardProvider())
    lab.chunks = []

    with pytest.raises(ValueError, match="local_selected_source_paths_not_found"):
        lab.context("Create a brief", source_paths=[source])


def test_local_lab_parser_accepts_multiple_create_source_paths() -> None:
    args = _parser().parse_args(
        [
            "create",
            "--knowledge-base",
            "index.json",
            "--source-path",
            "research.md",
            "--source-path",
            "references",
            "--prompt",
            "Create a brief",
        ]
    )

    assert args.source_path == [Path("research.md"), Path("references")]


@pytest.mark.anyio
async def test_local_lab_create_context_reranks_then_applies_production_fraction(
    tmp_path: Path,
) -> None:
    alpha = tmp_path / "alpha.md"
    beta = tmp_path / "beta.md"
    alpha.write_text("# Alpha\n\nAlpha knowledge.", encoding="utf-8")
    beta.write_text("# Alpha\n\nAlpha supporting knowledge.", encoding="utf-8")
    lab = LocalKnowledgeLab(encoder=FakeEmbeddingEncoder(), card_provider=FakeChunkCardProvider())
    await lab.ingest([alpha, beta])

    class FakeReranker:
        def score(self, prompt: str, chunks: list[str]) -> list[float]:
            assert prompt == "Create an alpha brief"
            assert len(chunks) == 2
            return [0.1, 0.9]

    evidence = lab.context(
        "Create an alpha brief",
        reranker=FakeReranker(),
        rerank_retention_fraction=0.5,
    )

    assert [chunk.source_name for chunk in evidence] == ["beta"]


@pytest.mark.anyio
async def test_local_lab_create_uses_production_evidence_batch_and_merge(
    tmp_path: Path,
) -> None:
    alpha = tmp_path / "alpha.md"
    beta = tmp_path / "beta.md"
    alpha.write_text("# Alpha\n\nAlpha knowledge.", encoding="utf-8")
    beta.write_text("# Alpha\n\nAlpha supporting knowledge.", encoding="utf-8")
    calls: list[list[str]] = []

    class FakeProvider(FakeChunkCardProvider):
        def __init__(self, **_: object) -> None:
            super().__init__()

        async def generate(self, **kwargs: object) -> GeneratedResult:
            if kwargs["route"] == AssistantRoute.CREATE_RETRIEVAL_FILTER:
                return _semantic_router_result()
            sources = kwargs["sources"]
            assert isinstance(sources, list)
            refs = [source.ref for source in sources]
            calls.append(refs)
            if refs[0].startswith("batch-"):
                source_refs = tuple(refs)
                content = "# Merged\n\nMerged local evidence."
            else:
                source_refs = (refs[0],)
                content = "# Draft\n\nDraft local evidence."
            return GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="create_note",
                    target_id=None,
                    name="Merged.md",
                    content=content,
                    tag_ids=(),
                    preview="create",
                    reason="test",
                    source_refs=source_refs,
                ),
            )

    lab = LocalKnowledgeLab(encoder=FakeEmbeddingEncoder(), card_provider=FakeProvider())
    await lab.ingest([alpha, beta])

    proposal = await run_note_action(
        lab=lab,
        route=AssistantRoute.CREATE_NOTE,
        prompt="Create an alpha brief",
        provider=FakeProvider(),
        output_dir=tmp_path / "output",
        notes_dir=tmp_path / "notes",
        create_evidence_batch_characters=1,
    )

    assert proposal.name == "note_proposal.json"
    assert calls[-1] == ["batch-1", "batch-2"]


def test_local_lab_uses_production_sequential_card_providers_by_default(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        groq_api_key="test-key",
        gemini_api_key="gemini-test-key",
        nvidia_nim_api_key="nvidia-test-key",
        openrouter_api_key="openrouter-test-key",
        assistant_model_context_windows={"groq:openai/gpt-oss-20b": 8_192},
    )
    args = type("Args", (), {"provider": "groq"})()

    card_provider, proposal_provider = _lab_providers(args, settings, tmp_path / "quota.json")

    assert isinstance(card_provider, SequentialChunkCardProvider)
    assert len(card_provider.providers) == 7
    assert isinstance(card_provider.providers[-1].provider, GroqChunkCardProvider)
    assert isinstance(proposal_provider, BestFitGenerativeAiProvider)
    assert [provider.provider_name for provider in proposal_provider.providers] == [
        *["groq"] * len(settings.groq_models),
        *["nvidia_nim"] * len(settings.nvidia_ingestion_models),
        *["openrouter"] * len(settings.openrouter_ingestion_models),
        *["gemini"] * len(settings.gemini_ingestion_models),
    ]
    assert proposal_provider.providers[0].context_window_tokens == 8_192


@pytest.mark.anyio
async def test_local_lab_dispatches_all_configured_keys_to_langchain_without_auditing_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Response:
        content = json.dumps(
            {
                "kind": "proposal",
                "answer": None,
                "citations": [],
                "proposal": {
                    "operation": "create_note",
                    "target_id": None,
                    "name": "Generated",
                    "content": "# Generated",
                    "tag_ids": [],
                    "preview": "Generated note.",
                    "reason": "Requested.",
                    "source_refs": [],
                    "patches": [],
                },
            }
        )
        response_metadata = {"token_usage": {"total_tokens": 1}}

    class Model:
        def __init__(self, *, fails: bool) -> None:
            self.fails = fails
            self.schema: object | None = None

        def with_structured_output(self, schema: object, **_: object) -> "Model":
            self.schema = schema
            return self

        async def ainvoke(self, _: object) -> dict[str, object]:
            if self.fails:
                raise RuntimeError("first provider unavailable")
            response = Response()
            value = json.loads(response.content)
            return {
                "raw": response,
                "parsed": self.schema.model_validate(value),  # type: ignore[union-attr]
                "parsing_error": None,
            }

    class Factory:
        def __init__(self, *, fails: bool) -> None:
            self.fails = fails
            self.keys: list[str] = []

        def create(self, *, config: LangChainModelConfig, api_key: str) -> Model:
            self.keys.append(api_key)
            return Model(fails=self.fails)

    first_factory = Factory(fails=True)
    fallback_factory = Factory(fails=False)
    first = LangChainGenerativeAiProvider(
        config=LangChainModelConfig(
            "nvidia_nim", "first", "https://first.test/v1", 5, 64, context_window_tokens=4_096
        ),
        factory=first_factory,  # type: ignore[arg-type]
    )
    fallback = LangChainGenerativeAiProvider(
        config=LangChainModelConfig(
            "groq", "fallback", "https://fallback.test/v1", 5, 64, context_window_tokens=4_096
        ),
        factory=fallback_factory,  # type: ignore[arg-type]
    )
    approval_file = tmp_path / "llm_api_content.json"
    monkeypatch.setattr("builtins.input", lambda _: "y")

    provider = LocalApprovedGenerativeAiProvider(
        BestFitGenerativeAiProvider([first, fallback]),
        approval_file,
        api_keys={"nvidia_nim": "nvidia-secret", "groq": "groq-secret"},
    )

    result = await provider.generate(
        prompt="Create a note",
        route=AssistantRoute.CREATE_NOTE,
        sources=[],
        instructions=[],
        safety_identifier="local-test",
    )

    assert result.proposal is not None
    assert first_factory.keys == ["nvidia-secret"]
    assert fallback_factory.keys == ["groq-secret"]
    approval = approval_file.read_text(encoding="utf-8")
    assert "nvidia-secret" not in approval
    assert "groq-secret" not in approval
    assert '"messages"' in approval
    response = approval_file.with_name("llm_api_response.json").read_text(encoding="utf-8")
    assert '"content"' in response
    transcript = approval_file.with_name("llm_api_transcript.jsonl").read_text(encoding="utf-8")
    assert '"event": "request"' in transcript
    assert '"event": "response"' in transcript


def test_configured_provider_keys_include_each_local_provider() -> None:
    settings = Settings(
        groq_api_key="groq-key",
        gemini_api_key="gemini-key",
        nvidia_nim_api_key="nvidia-key",
        openrouter_api_key="openrouter-key",
    )

    assert _configured_provider_keys(settings) == {
        "groq": "groq-key",
        "gemini": "gemini-key",
        "nvidia_nim": "nvidia-key",
        "openrouter": "openrouter-key",
    }


def test_local_lab_packs_nvidia_and_openrouter_without_gemini(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        groq_api_key="test-key",
        nvidia_nim_api_key="nvidia-test-key",
        openrouter_api_key="openrouter-test-key",
    )
    args = type("Args", (), {"provider": "groq"})()

    card_provider, _ = _lab_providers(args, settings, tmp_path / "quota.json")

    assert isinstance(card_provider, SequentialChunkCardProvider)
    assert card_provider.can_accept(estimated_input_tokens=44_880, chunk_count=1)
    assert not card_provider.can_accept(estimated_input_tokens=44_881, chunk_count=1)
    targets = [
        provider.target_input_tokens
        for provider in card_provider.providers
        if getattr(provider, "target_input_tokens", None) is not None
    ]
    assert targets == [45_000] * 4


@pytest.mark.anyio
async def test_local_lab_requires_approval_after_writing_llm_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approval_file = tmp_path / "llm_api_content.json"
    provider = FakeChunkCardProvider()
    monkeypatch.setattr("builtins.input", lambda _: "y")

    cards = await LocalApprovedChunkCardProvider(provider, approval_file).describe_chunks(
        chunks=[{"chunk_id": "one", "heading": "Alpha", "text": "Private content"}]
    )

    assert cards[0]["chunk_id"] == "one"
    content = approval_file.read_text(encoding="utf-8")
    assert "Private content" in content
    assert '"operation": "chunk_cards"' in content


def test_local_lab_records_chunk_card_packing_decisions(tmp_path: Path) -> None:
    class LimitedProvider(FakeChunkCardProvider):
        target_input_tokens = 10
        output_tokens_per_chunk = 2

        def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool:
            return estimated_input_tokens + chunk_count * self.output_tokens_per_chunk <= 10

    provider = LocalApprovedChunkCardProvider(LimitedProvider(), tmp_path / "llm_api_content.json")

    assert provider.can_accept(estimated_input_tokens=4, chunk_count=2)
    assert not provider.can_accept(estimated_input_tokens=9, chunk_count=1)

    packing = json.loads((tmp_path / "chunk_card_packing.json").read_text(encoding="utf-8"))
    assert packing["operation"] == "chunk_card_packing"
    accepted, rejected = packing["events"]
    assert accepted["timestamp"]
    assert rejected["timestamp"]
    assert {key: value for key, value in accepted.items() if key != "timestamp"} == {
        "provider": "fake_cards", "model": "test-cards", "chunk_count": 2,
        "estimated_input_tokens": 4, "reserved_output_tokens": 4,
        "total_reserved_tokens": 8, "target_input_tokens": 10,
        "tokens_per_minute": None, "quota_state": None, "accepted": True,
        "rejection_reasons": [],
    }
    assert {key: value for key, value in rejected.items() if key != "timestamp"} == {
        "provider": "fake_cards", "model": "test-cards", "chunk_count": 1,
        "estimated_input_tokens": 9, "reserved_output_tokens": 2,
        "total_reserved_tokens": 11, "target_input_tokens": 10,
        "tokens_per_minute": None, "quota_state": None, "accepted": False,
        "rejection_reasons": ["target_input_tokens_exceeded"],
    }


@pytest.mark.anyio
async def test_local_lab_records_card_response_error_without_logging_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingProvider(FakeChunkCardProvider):
        last_response = {"candidates": [{"content": "invalid card output"}]}

        async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
            raise RuntimeError("missing_chunk_card")

    approval_file = tmp_path / "llm_api_content.json"
    monkeypatch.setattr("builtins.input", lambda _: "y")

    with pytest.raises(RuntimeError, match="missing_chunk_card"):
        await LocalApprovedChunkCardProvider(FailingProvider(), approval_file).describe_chunks(
            chunks=[{"chunk_id": "one", "heading": "Alpha", "text": "Private content"}]
        )

    response = json.loads(approval_file.with_name("llm_api_response.json").read_text(encoding="utf-8"))
    assert response["validation"] == {
        "status": "error",
        "error": {"type": "RuntimeError", "code": "missing_chunk_card"},
    }
    assert response["response"] == FailingProvider.last_response


@pytest.mark.anyio
async def test_local_lab_records_the_exact_card_http_payload_before_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approval_file = tmp_path / "llm_api_content.json"
    monkeypatch.setattr("builtins.input", lambda _: "y")

    async def respond(request: httpx.Request) -> httpx.Response:
        recorded = json.loads(approval_file.read_text(encoding="utf-8"))
        assert recorded["request"] == json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "cards": [
                                        {
                                            "chunk_id": "one",
                                            "description": "Card",
                                            "importance": "core",
                                            "coverage_roles": [],
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ],
                "usage": {"total_tokens": 1},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    provider = GroqChunkCardProvider(
        api_key="test-key",
        models=["test-model"],
        base_url="https://example.test/v1",
        timeout_seconds=10,
        tokens_per_minute=100_000,
        tokens_per_day=1_000_000,
        requests_per_minute=100,
        requests_per_day=1_000,
        output_tokens_per_chunk=100,
        client=client,
    )

    cards = await LocalApprovedChunkCardProvider(provider, approval_file).describe_chunks(
        chunks=[{"chunk_id": "one", "heading": "Alpha", "text": "Private content"}]
    )
    await client.aclose()

    assert cards[0]["chunk_id"] == "one"
    response = json.loads(approval_file.with_name("llm_api_response.json").read_text(encoding="utf-8"))
    assert response["validation"] == {"status": "success"}
    assert response["response"]["choices"][0]["message"]["content"]


@pytest.mark.anyio
async def test_local_lab_records_packing_for_qa_create_and_update_requests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approval_file = tmp_path / "llm_api_content.json"
    monkeypatch.setattr("builtins.input", lambda _: "y")
    approvals: list[dict[str, object]] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        approvals.append(json.loads(approval_file.read_text(encoding="utf-8")))
        system_prompt = json.loads(request.content)["messages"][0]["content"]
        if 'Return kind="answer"' in system_prompt:
            content = {
                "kind": "answer",
                "answer": "Grounded answer",
                "citations": [],
                "proposal": None,
            }
        elif "note-update assistant" in system_prompt:
            content = {
                "kind": "proposal",
                "answer": None,
                "citations": [],
                "proposal": {
                    "operation": "update_note",
                    "target_id": "note",
                    "name": None,
                    "content": None,
                    "tag_ids": [],
                    "preview": "Updated note.",
                    "reason": "Requested.",
                    "source_refs": [],
                    "patches": [],
                },
            }
        else:
            content = {
                "kind": "proposal",
                "answer": None,
                "citations": [],
                "proposal": {
                    "operation": "create_note",
                    "target_id": None,
                    "name": "Generated.md",
                    "content": "# Generated",
                    "tag_ids": [],
                    "preview": "Generated note.",
                    "reason": "Requested.",
                    "source_refs": [],
                    "patches": [],
                },
            }
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(content)
                        }
                    }
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    provider = LocalApprovedGenerativeAiProvider(
        GroqChatProvider(
            api_key="test-key",
            models=["test-model"],
            base_url="https://example.test/v1",
            client=client,
        ),
        approval_file,
    )
    common = {
        "prompt": "Create a note",
        "route": AssistantRoute.CREATE_NOTE,
        "instructions": [],
        "safety_identifier": "local-test",
    }
    await provider.generate(
        **common,
        sources=[GroundingSource("chunk-1", "note", "drive", "Note", "r1", "Evidence")],
    )
    await provider.generate(
        **common,
        sources=[GroundingSource("batch-1", None, "generated", "Draft", "draft", "Draft")],
    )
    await provider.generate(
        **{**common, "route": AssistantRoute.ANSWER_FROM_NOTES},
        sources=[GroundingSource("chunk-qa", "note", "drive", "Note", "r1", "Evidence")],
    )
    await provider.generate(
        **{**common, "route": AssistantRoute.UPDATE_NOTE},
        sources=[GroundingSource("chunk-update", "note", "drive", "Note", "r1", "Evidence")],
    )
    await client.aclose()

    assert approvals[0]["chunk_count"] == 1
    assert "chunk_count" not in approvals[1]
    packing = json.loads(
        approval_file.with_name("chunk_card_packing.json").read_text(encoding="utf-8")
    )
    requests = [event for event in packing["events"] if event["event_type"] == "request"]
    assert [(event["operation"], event["chunk_count"]) for event in requests] == [
        ("create_note", 1),
        ("create_note", None),
        ("answer_from_notes", 1),
        ("update_note", 1),
    ]
    assert all(event["estimated_input_tokens"] > 0 for event in requests)


@pytest.mark.anyio
async def test_local_lab_retains_raw_note_response_when_fallback_approval_is_declined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approval_file = tmp_path / "llm_api_content.json"
    approvals = iter(("y", "n"))
    nvidia_response = {
        "choices": [{"message": {"content": "not valid proposal JSON"}}],
        "usage": {"total_tokens": 1},
    }

    async def nvidia_reply(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=nvidia_response)

    nvidia_client = httpx.AsyncClient(transport=httpx.MockTransport(nvidia_reply))
    fallback_client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: pytest.fail("fallback HTTP call must not run"))
    )
    nvidia = GroqChatProvider(
        api_key="nvidia-key",
        models=["nvidia-model"],
        base_url="https://nvidia.example/v1",
        provider_name="nvidia_nim",
        client=nvidia_client,
    )
    fallback = GroqChatProvider(
        api_key="fallback-key",
        models=["fallback-model"],
        base_url="https://fallback.example/v1",
        provider_name="fallback",
        client=fallback_client,
    )
    provider = LocalApprovedGenerativeAiProvider(
        BestFitGenerativeAiProvider([nvidia, fallback]), approval_file
    )

    def approve(_: str) -> str:
        decision = next(approvals)
        if decision == "n":
            audit = json.loads(
                approval_file.with_name("llm_api_response.json").read_text(encoding="utf-8")
            )
            assert audit["response"] == nvidia_response
            assert audit["validation"] == {
                "status": "error",
                "error": {"type": "GenerativeAiError"},
            }
            assert audit["attempts"] == [
                {
                    "provider": "nvidia_nim",
                    "model": "nvidia-model",
                    "response": nvidia_response,
                    "validation": {"status": "error", "error": {"type": "GenerativeAiError"}},
                }
            ]
        return decision

    monkeypatch.setattr("builtins.input", approve)

    with pytest.raises(LocalLlmApprovalRequired):
        await provider.generate(
            prompt="Create a note",
            route=AssistantRoute.CREATE_NOTE,
            sources=[],
            instructions=[],
            safety_identifier="local-test",
        )
    await nvidia_client.aclose()
    await fallback_client.aclose()

    audit = json.loads(approval_file.with_name("llm_api_response.json").read_text(encoding="utf-8"))
    assert audit["response"] == nvidia_response
    assert audit["validation"]["error"]["type"] == "LocalLlmApprovalRequired"
    assert audit["attempts"] == [
        {
            "provider": "nvidia_nim",
            "model": "nvidia-model",
            "response": nvidia_response,
            "validation": {"status": "error", "error": {"type": "GenerativeAiError"}},
        },
        {
            "provider": "fallback",
            "model": "fallback-model",
            "response": None,
            "validation": {
                "status": "error",
                "error": {"type": "LocalLlmApprovalRequired"},
            },
        },
    ]


@pytest.mark.anyio
async def test_local_lab_does_not_call_llm_when_approval_is_declined(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    approval_file = tmp_path / "llm_api_content.json"
    provider = FakeChunkCardProvider()
    monkeypatch.setattr("builtins.input", lambda _: "n")

    with pytest.raises(LocalLlmApprovalRequired):
        await LocalApprovedChunkCardProvider(provider, approval_file).describe_chunks(
            chunks=[{"chunk_id": "one", "heading": "Alpha", "text": "Private content"}]
        )

    assert provider.batches == []
    assert approval_file.is_file()


@pytest.mark.anyio
async def test_local_lab_requires_approval_for_each_sequential_provider_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingProvider(FakeChunkCardProvider):
        async def describe_chunks(
            self, *, chunks: list[dict[str, object]]
        ) -> list[dict[str, object]]:
            self.batches.append(chunks)
            raise RuntimeError("first provider unavailable")

    approvals: list[str] = []
    monkeypatch.setattr("builtins.input", lambda _: approvals.append("y") or "y")
    approval_file = tmp_path / "llm_api_content.json"
    provider = SequentialChunkCardProvider(
        [
            LocalApprovedChunkCardProvider(FailingProvider(), approval_file),
            LocalApprovedChunkCardProvider(FakeChunkCardProvider(), approval_file),
        ]
    )

    cards = await provider.describe_chunks(
        chunks=[{"chunk_id": "one", "heading": "Alpha", "text": "Private content"}]
    )

    assert cards[0]["chunk_id"] == "one"
    assert approvals == ["y", "y"]
