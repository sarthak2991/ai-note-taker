import asyncio
import logging
import sys
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from ai_kit.documents import MAX_DOCUMENT_BYTES, checksum
from sqlalchemy import func, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.db.models import (
    Attachment,
    Base,
    ChunkCard,
    ContentChunk,
    ContentEmbedding,
    ContentExtraction,
    ExtractionJob,
    Note,
    NoteVersion,
    User,
    Workspace,
)
from ai_notes.integrations.google_drive import DriveItem, GoogleDriveError
from ai_notes.integrations.groq_chunk_cards import ChunkCardQuotaError
from ai_notes.services.chunk_cards import CardContextBuilder, ChunkCardService, describe_chunk_cards
from ai_notes.services.best_fit_chunk_cards import BestFitChunkCardProvider
from ai_notes.services.ingestion import (
    DocumentConversionAuthenticationError,
    llamaparse_extractor_version,
    DocumentConversionError,
    DocumentConversionUnavailableError,
    IngestionService,
    IngestionCredentialError,
    LlamaParseDocumentConverter,
    SourceRevisionSupersededError,
    chunk_document,
    extract_native_text,
    extract_pdf_document,
)
from ai_notes.services.sequential_chunk_cards import SequentialChunkCardProvider
from ai_notes.integrations.groq_chunk_cards import ProviderAuthenticationError
from ai_notes.services.retrieval import ChunkEmbeddingService, RetrievalService
from ai_notes.worker import ExtractionWorker
import ai_notes.worker as worker_module


@pytest.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session
    await engine.dispose()


def test_markdown_extraction_preserves_heading_and_line_locator() -> None:
    document = extract_native_text(
        b"# Plan\n\nFirst item.\n\n## Risks\nSecond item.", mime_type="text/markdown"
    )

    assert [section.path for section in document.sections] == [("Plan",), ("Plan", "Risks")]
    assert document.sections[1].line_start == 6
    assert [chunk.text for chunk in chunk_document(document)] == ["First item.", "Second item."]


class FakeEmbeddingEncoder:
    def __init__(self) -> None:
        self.inputs: list[str] = []
        self.batch_sizes: list[int] = []

    def encode(self, text: str) -> tuple[float, ...]:
        self.inputs.append(text)
        return (1.0, float(len(text)))

    def encode_many(self, texts: list[str], *, batch_size: int = 8) -> tuple[tuple[float, ...], ...]:
        self.batch_sizes.append(batch_size)
        return tuple(self.encode(text) for text in texts)


class FakeChunkCardProvider:
    provider_name = "fake_cards"
    model = "test-cards"

    def estimate_input_tokens(self, *, chunks: list[dict[str, object]]) -> int:
        return max(1, len(chunks))

    def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool:
        return True

    async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        return [
            {
                "chunk_id": chunk["chunk_id"],
                "description": "Explains safe ingestion under the Roadmap heading.",
                "importance": "core",
                "coverage_roles": ["mechanism"],
            }
            for chunk in chunks
        ]


class RecordingChunkCardProvider(FakeChunkCardProvider):
    def __init__(self) -> None:
        self.batches: list[list[dict[str, object]]] = []

    async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        self.batches.append(chunks)
        return await super().describe_chunks(chunks=chunks)


class TwoChunkProvider(RecordingChunkCardProvider):
    def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool:
        return chunk_count <= 2


class FakeDocumentConverter:
    def __init__(self, markdown: str = "# Converted\n\nConverted content.") -> None:
        self.markdown = markdown
        self.calls: list[tuple[bytes, str, str]] = []

    def convert(self, *, raw: bytes, filename: str, mime_type: str) -> str:
        self.calls.append((raw, filename, mime_type))
        return self.markdown


class UnavailableDocumentConverter:
    def convert(self, *, raw: bytes, filename: str, mime_type: str) -> str:
        raise DocumentConversionUnavailableError("llamaparse_unavailable")


def test_llamaparse_rejects_documents_larger_than_upload_limit() -> None:
    with pytest.raises(DocumentConversionError, match="document_too_large"):
        LlamaParseDocumentConverter(api_key="test-key").convert(
            raw=b"x" * (MAX_DOCUMENT_BYTES + 1),
            filename="large.pdf",
            mime_type="application/pdf",
        )


def test_llamaparse_builds_a_v2_client(monkeypatch: pytest.MonkeyPatch) -> None:
    options: dict[str, object] = {}

    class FakeLlamaCloud:
        def __init__(self, **kwargs: object) -> None:
            options.update(kwargs)

    monkeypatch.setitem(sys.modules, "llama_cloud", SimpleNamespace(LlamaCloud=FakeLlamaCloud))

    LlamaParseDocumentConverter(api_key="test-key", language="en")._build_parser()

    assert options == {
        "api_key": "test-key",
    }


def test_llamaparse_authentication_failure_is_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    class Parser:
        class Parsing:
            def parse(self, **_: object) -> SimpleNamespace:
                error = RuntimeError("unauthorized")
                error.status_code = 401  # type: ignore[attr-defined]
                raise error

        def __init__(self) -> None:
            self.parsing = self.Parsing()

    monkeypatch.setattr(LlamaParseDocumentConverter, "_build_parser", lambda _: Parser())

    with pytest.raises(DocumentConversionAuthenticationError):
        LlamaParseDocumentConverter(api_key="bad-key").convert(
            raw=b"pdf", filename="source.pdf", mime_type="application/pdf"
        )


def test_llamaparse_reuses_parser_and_returns_markdown(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDocument:
        text = "# Converted\n\n$E=mc^2$"
        success = True
        markdown = text

    class FakeParser:
        class Parsing:
            def __init__(self, owner: "FakeParser") -> None:
                self.owner = owner

            def parse(self, **kwargs: object) -> SimpleNamespace:
                self.owner.sources.append(str(kwargs["upload_file"]))
                return SimpleNamespace(
                    markdown_full=None,
                    markdown=SimpleNamespace(pages=[FakeDocument()]),
                )

        def __init__(self) -> None:
            self.sources: list[str] = []
            self.parsing = self.Parsing(self)

        def load_data(self, source: str) -> list[FakeDocument]:
            self.sources.append(source)
            return [FakeDocument()]

    parser = FakeParser()
    builds = 0

    def build_parser(_: LlamaParseDocumentConverter) -> FakeParser:
        nonlocal builds
        builds += 1
        return parser

    monkeypatch.setattr(LlamaParseDocumentConverter, "_build_parser", build_parser)
    converter = LlamaParseDocumentConverter(api_key="test-key")

    converter.convert(raw=b"first", filename="first.pdf", mime_type="application/pdf")
    markdown = converter.convert(raw=b"second", filename="second.pdf", mime_type="application/pdf")

    assert builds == 1
    assert len(parser.sources) == 2
    assert markdown == "# Converted\n\n$E=mc^2$"


def test_llamaparse_passes_selected_tier_to_v2_parser(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []

    class Parser:
        class Parsing:
            def parse(self, **kwargs: object) -> SimpleNamespace:
                calls.append(kwargs["tier"])
                return SimpleNamespace(markdown_full="# Converted", markdown=None)

        def __init__(self) -> None:
            self.parsing = self.Parsing()

    monkeypatch.setattr(LlamaParseDocumentConverter, "_build_parser", lambda _: Parser())
    converter = LlamaParseDocumentConverter(api_key="test-key", tier="agentic")

    converter.convert(raw=b"pdf", filename="source.pdf", mime_type="application/pdf")

    assert converter.tier == "agentic"
    assert calls == ["agentic"]


class FakeWorkerOnboarding:
    async def get_drive_access_token(self, session: AsyncSession, *, user: User) -> str:
        return "worker-token"


class FakeWorkerDrive:
    def __init__(
        self,
        *,
        raw: bytes,
        revision_id: str | None = "revision-1",
        fails: bool = False,
        mime_type: str = "text/markdown",
        modified_at: datetime | None = None,
        trashed: bool = False,
        error: GoogleDriveError | None = None,
    ) -> None:
        self.raw = raw
        self.revision_id = revision_id
        self.fails = fails
        self.mime_type = mime_type
        self.modified_at = modified_at
        self.trashed = trashed
        self.error = error
        self.item_reads = 0
        self.download_reads = 0

    async def get_item(self, token: str, file_id: str) -> DriveItem:
        self.item_reads += 1
        if self.fails or self.error is not None:
            raise self.error or GoogleDriveError("unavailable")
        return DriveItem(
            id=file_id,
            name="source.md",
            mime_type=self.mime_type,
            parent_ids=(),
            trashed=self.trashed,
            modified_at=self.modified_at,
            revision_id=self.revision_id,
        )

    async def download(self, token: str, file_id: str) -> bytes:
        self.download_reads += 1
        return self.raw


class DatabaseRevisionChangingIngestion(IngestionService):
    async def index_job(self, session: AsyncSession, **kwargs: object) -> ContentExtraction:
        extraction = await super().index_job(session, **kwargs)  # type: ignore[arg-type]
        job = kwargs["job"]
        assert isinstance(job, ExtractionJob) and job.note_version_id is not None
        version = await session.get(NoteVersion, job.note_version_id)
        assert version is not None
        session.add(NoteVersion(note_id=version.note_id, drive_revision_id="revision-2"))
        await session.flush()
        return extraction


class SameContentRevisionChangingIngestion(IngestionService):
    async def index_job(self, session: AsyncSession, **kwargs: object) -> ContentExtraction:
        extraction = await super().index_job(session, **kwargs)  # type: ignore[arg-type]
        job = kwargs["job"]
        assert isinstance(job, ExtractionJob) and job.note_version_id is not None
        version = await session.get(NoteVersion, job.note_version_id)
        assert version is not None
        session.add(
            NoteVersion(
                note_id=version.note_id,
                drive_revision_id="revision-2",
                content_checksum=job.source_checksum,
            )
        )
        await session.flush()
        return extraction


async def _worker_job(db_session: AsyncSession) -> ExtractionJob:
    user = User(google_subject="worker-user", email="worker@example.com")
    workspace = Workspace(name="Worker")
    db_session.add_all((user, workspace))
    await db_session.flush()
    note = Note(
        workspace_id=workspace.id,
        drive_file_id="drive-worker",
        created_by_user_id=user.id,
        is_app_created=False,
    )
    db_session.add(note)
    await db_session.flush()
    version = NoteVersion(note_id=note.id, drive_revision_id="revision-1")
    db_session.add(version)
    await db_session.flush()
    job = await IngestionService().enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=version.id,
        attachment_id=None,
        source_revision_id="revision-1",
        mime_type="text/markdown",
    )
    await db_session.commit()
    return job


async def _worker_attachment_job(db_session: AsyncSession) -> tuple[Attachment, ExtractionJob]:
    user = User(google_subject="attachment-worker-user", email="attachment-worker@example.com")
    workspace = Workspace(name="Attachment Worker")
    db_session.add_all((user, workspace))
    await db_session.flush()
    attachment = Attachment(
        workspace_id=workspace.id,
        drive_file_id="drive-worker-attachment",
        created_by_user_id=user.id,
        drive_mime_type="text/markdown",
        content_checksum="queued-checksum",
    )
    db_session.add(attachment)
    await db_session.flush()
    job = await IngestionService().enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=None,
        attachment_id=attachment.id,
        source_revision_id="attachment-revision-1",
        mime_type="text/markdown",
        source_checksum="queued-checksum",
    )
    await db_session.commit()
    return attachment, job


def _assert_supersession_log(
    caplog: pytest.LogCaptureFixture, *, stage: str, reason: str
) -> None:
    assert f"stage={stage} reason={reason}" in caplog.text


@pytest.mark.anyio
async def test_worker_database_revision_check_reports_missing_note_version(
    db_session: AsyncSession,
) -> None:
    job = await _worker_job(db_session)
    version = await db_session.get(NoteVersion, job.note_version_id)
    assert version is not None
    await db_session.delete(version)
    await db_session.flush()

    with pytest.raises(SourceRevisionSupersededError) as caught:
        await ExtractionWorker._ensure_database_revision(db_session, job, stage="preflight")

    assert caught.value.reason == "note_version_missing"


@pytest.mark.anyio
async def test_worker_database_revision_check_reports_missing_current_note_version(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job = await _worker_job(db_session)

    async def no_current_version(*_: object, **__: object) -> None:
        return None

    monkeypatch.setattr(db_session, "scalar", no_current_version)
    with pytest.raises(SourceRevisionSupersededError) as caught:
        await ExtractionWorker._ensure_database_revision(db_session, job, stage="preflight")

    assert caught.value.reason == "current_note_version_missing"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("condition", "reason"),
    [
        ("attachment_missing", "attachment_missing"),
        ("current_job_missing", "current_attachment_job_missing"),
        ("attachment_checksum_mismatch", "attachment_checksum_mismatch"),
        ("current_job_checksum_mismatch", "newer_attachment_job_checksum_changed"),
    ],
)
async def test_worker_database_revision_check_reports_precise_attachment_cause(
    db_session: AsyncSession,
    condition: str,
    reason: str,
) -> None:
    attachment, job = await _worker_attachment_job(db_session)
    if condition == "attachment_missing":
        await db_session.delete(attachment)
        await db_session.flush()
    elif condition == "current_job_missing":
        await db_session.delete(job)
        await db_session.flush()
    elif condition == "attachment_checksum_mismatch":
        attachment.content_checksum = "different-checksum"
        await db_session.flush()
    else:
        current_job = await IngestionService().enqueue(
            db_session,
            workspace_id=job.workspace_id,
            note_version_id=None,
            attachment_id=attachment.id,
            source_revision_id="attachment-revision-2",
            mime_type="text/markdown",
            source_checksum="different-checksum",
        )
        current_job.created_at = datetime.now(UTC) + timedelta(seconds=1)
        await db_session.flush()

    with pytest.raises(SourceRevisionSupersededError) as caught:
        await ExtractionWorker._ensure_database_revision(db_session, job, stage="preflight")

    assert caught.value.reason == reason


@pytest.mark.anyio
async def test_worker_claims_and_indexes_pending_job(db_session: AsyncSession) -> None:
    job = await _worker_job(db_session)
    drive = FakeWorkerDrive(raw=b"# Worker\n\nIndexed asynchronously.")
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=drive,  # type: ignore[arg-type]
    )

    assert await worker.run_once() is True
    await db_session.refresh(job)
    extraction = await db_session.scalar(
        select(ContentExtraction).where(ContentExtraction.note_version_id == job.note_version_id)
    )
    assert job.status == "indexed"
    assert job.attempt_count == 1
    assert extraction is not None
    assert extraction.extracted_text == "# Worker Indexed asynchronously."
    assert drive.item_reads == 1


@pytest.mark.anyio
async def test_worker_generates_imported_document_cards_with_source_owner_provider(
    db_session: AsyncSession,
) -> None:
    job = await _worker_job(db_session)
    provider = RecordingChunkCardProvider()
    factory_calls: list[tuple[str, str]] = []

    async def chunk_cards_for_user(
        session: AsyncSession, user: User, workspace_id: str
    ) -> ChunkCardService:
        factory_calls.append((user.email, workspace_id))
        return ChunkCardService(provider=SequentialChunkCardProvider([provider]))

    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        chunk_card_service_factory=chunk_cards_for_user,
        drive=FakeWorkerDrive(raw=b"# Imported\n\nGenerate a card for this document."),  # type: ignore[arg-type]
    )

    assert await worker.run_once() is True
    cards = (await db_session.scalars(select(ChunkCard))).all()
    assert factory_calls == [("worker@example.com", job.workspace_id)]
    assert len(provider.batches) == 1
    assert len(cards) == 1
    assert cards[0].model_name == "fake_cards"


@pytest.mark.anyio
async def test_worker_persists_actual_provider_after_incomplete_provider_fallback(
    db_session: AsyncSession,
) -> None:
    job = await _worker_job(db_session)

    class IncompleteCardProvider(FakeChunkCardProvider):
        provider_name = "incomplete"

        async def describe_chunks(
            self, *, chunks: list[dict[str, object]]
        ) -> list[dict[str, object]]:
            return [
                {
                    "chunk_id": "unrelated",
                    "description": "Wrong chunk response",
                    "importance": "core",
                    "coverage_roles": ["fact"],
                }
            ]

    fallback = FakeChunkCardProvider()
    fallback.provider_name = "fallback"

    async def chunk_cards_for_user(
        session: AsyncSession, user: User, workspace_id: str
    ) -> ChunkCardService:
        return ChunkCardService(
            provider=BestFitChunkCardProvider([IncompleteCardProvider(), fallback])
        )

    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        chunk_card_service_factory=chunk_cards_for_user,
        drive=FakeWorkerDrive(raw=b"# Imported\n\nFallback provider card."),  # type: ignore[arg-type]
    )

    assert await worker.run_once() is True
    await db_session.refresh(job)
    cards = (await db_session.scalars(select(ChunkCard))).all()

    assert job.status == "indexed"
    assert len(cards) == 1
    assert cards[0].model_name == "fallback"
    assert cards[0].model_revision == "test-cards"


@pytest.mark.anyio
async def test_worker_checks_duplicate_current_revision_source_checksum(
    db_session: AsyncSession,
) -> None:
    job = await _worker_job(db_session)
    drive = FakeWorkerDrive(raw=b"# Worker\n\nIndexed asynchronously.")
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=drive,  # type: ignore[arg-type]
    )

    assert await worker.run_once() is True
    await db_session.refresh(job)
    job.status, job.claimed_at = "pending", None
    job.available_at = datetime.now(UTC)
    await db_session.commit()

    assert await worker.run_once() is True
    await db_session.refresh(job)
    extraction_count = await db_session.scalar(
        select(func.count())
        .select_from(ContentExtraction)
        .where(ContentExtraction.note_version_id == job.note_version_id)
    )

    assert job.status == "indexed"
    assert drive.item_reads == 2
    assert drive.download_reads == 4
    assert extraction_count == 1


@pytest.mark.anyio
async def test_worker_uses_modified_time_when_drive_revision_is_missing(
    db_session: AsyncSession,
) -> None:
    job = await _worker_job(db_session)
    modified_at = datetime(2026, 12, 5, 10, 30, tzinfo=UTC)
    revision = modified_at.isoformat()
    version = await db_session.get(NoteVersion, job.note_version_id)
    assert version is not None
    version.drive_revision_id = revision
    job.source_revision_id = revision
    await db_session.commit()

    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=FakeWorkerDrive(
            raw=b"# Worker\n\nUses modified time.",
            revision_id=None,
            modified_at=modified_at,
        ),  # type: ignore[arg-type]
    )

    assert await worker.run_once() is True
    await db_session.refresh(job)
    assert job.status == "indexed"


@pytest.mark.anyio
async def test_worker_retries_transient_drive_failure(db_session: AsyncSession) -> None:
    job = await _worker_job(db_session)
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=FakeWorkerDrive(raw=b"", fails=True),  # type: ignore[arg-type]
    )

    assert await worker.run_once() is True
    await db_session.refresh(job)
    assert job.status == "failed_retryable"
    assert job.error_code == "drive_unavailable"
    assert job.attempt_count == 1


@pytest.mark.anyio
async def test_worker_resumes_checkpoint_and_verifies_source_checksum(
    db_session: AsyncSession,
) -> None:
    job = await _worker_job(db_session)

    class FailOnceProvider(FakeChunkCardProvider):
        def __init__(self) -> None:
            self.calls = 0

        async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("temporary card provider failure")
            return await super().describe_chunks(chunks=chunks)

    provider = FailOnceProvider()
    drive = FakeWorkerDrive(raw=b"# Worker\n\nCheckpoint this document.")
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(chunk_cards=ChunkCardService(provider=provider)),
        drive=drive,  # type: ignore[arg-type]
    )

    assert await worker.run_once() is True
    await db_session.refresh(job)
    assert job.status == "failed_retryable"
    assert drive.download_reads == 1

    job.available_at = datetime.now(UTC)
    await db_session.commit()
    assert await worker.run_once() is True
    await db_session.refresh(job)

    assert job.status == "indexed"
    assert drive.download_reads == 3
    assert provider.calls == 2


@pytest.mark.anyio
async def test_worker_uses_long_idle_poll_for_deferred_jobs(db_session: AsyncSession) -> None:
    job = await _worker_job(db_session)
    job.status = "waiting_ai_quota"
    job.available_at = datetime.now(UTC) + timedelta(seconds=900)
    await db_session.commit()
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=FakeWorkerDrive(raw=b""),  # type: ignore[arg-type]
    )

    assert await worker._idle_sleep_seconds() == 300


@pytest.mark.anyio
async def test_worker_does_not_retry_bad_request_drive_failure(db_session: AsyncSession) -> None:
    job = await _worker_job(db_session)

    class BadRequestDrive(FakeWorkerDrive):
        async def get_item(self, token: str, file_id: str) -> DriveItem:
            raise GoogleDriveError("Google Drive operation failed (400).")

    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=BadRequestDrive(raw=b""),  # type: ignore[arg-type]
    )

    assert await worker.run_once() is True
    await db_session.refresh(job)
    assert job.status == "failed_permanent"
    assert job.error_code == "request_not_retryable"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("drive_options", "reason"),
    [
        ({"trashed": True}, "source_trashed"),
        ({"mime_type": "application/pdf"}, "mime_type_changed"),
    ],
)
async def test_worker_logs_observed_drive_metadata_supersession_reason(
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
    drive_options: dict[str, object],
    reason: str,
) -> None:
    job = await _worker_job(db_session)
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=FakeWorkerDrive(raw=b"", **drive_options),  # type: ignore[arg-type]
    )

    with caplog.at_level(logging.INFO, logger=worker_module.__name__):
        assert await worker.run_once() is True

    await db_session.refresh(job)
    assert job.status == "superseded"
    _assert_supersession_log(caplog, stage="metadata_lookup", reason=reason)


@pytest.mark.anyio
async def test_worker_distinguishes_bytes_changed_before_publication(
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job = await _worker_job(db_session)
    queued_raw = b"# Worker\n\nQueued source bytes."
    version = await db_session.get(NoteVersion, job.note_version_id)
    assert version is not None
    version.content_checksum = checksum(queued_raw)
    job.source_checksum = checksum(queued_raw)
    await db_session.commit()

    class ChangesAfterFirstDownload(FakeWorkerDrive):
        async def download(self, token: str, file_id: str) -> bytes:
            self.download_reads += 1
            if self.download_reads == 1:
                return queued_raw
            return b"# Worker\n\nBytes changed while processing."

    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=ChangesAfterFirstDownload(raw=queued_raw),  # type: ignore[arg-type]
    )

    with caplog.at_level(logging.INFO, logger=worker_module.__name__):
        assert await worker.run_once() is True

    await db_session.refresh(job)
    assert job.status == "superseded"
    _assert_supersession_log(
        caplog, stage="finalize", reason="source_changed_during_processing"
    )


@pytest.mark.anyio
async def test_worker_does_not_assume_drive_404_means_source_was_deleted(
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job = await _worker_job(db_session)
    drive = FakeWorkerDrive(
        raw=b"",
        error=GoogleDriveError("Google Drive operation failed (404)."),
    )
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=drive,  # type: ignore[arg-type]
    )

    with caplog.at_level(logging.INFO, logger=worker_module.__name__):
        assert await worker.run_once() is True

    await db_session.refresh(job)
    assert job.status == "superseded"
    assert "source_deleted" not in caplog.text
    _assert_supersession_log(
        caplog, stage="metadata_lookup", reason="source_not_found_or_inaccessible"
    )


@pytest.mark.anyio
@pytest.mark.parametrize(("failure_read", "stage"), [(1, "download"), (2, "final_download")])
async def test_worker_logs_404_at_content_fetch_stage(
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
    failure_read: int,
    stage: str,
) -> None:
    job = await _worker_job(db_session)

    class MissingDuringFetch(FakeWorkerDrive):
        async def download(self, token: str, file_id: str) -> bytes:
            self.download_reads += 1
            if self.download_reads == failure_read:
                raise GoogleDriveError("Google Drive operation failed (404).")
            return b"# Worker\n\nCurrent source bytes."

    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=MissingDuringFetch(raw=b"# Worker\n\nCurrent source bytes."),  # type: ignore[arg-type]
    )

    with caplog.at_level(logging.INFO, logger=worker_module.__name__):
        assert await worker.run_once() is True

    await db_session.refresh(job)
    assert job.status == "superseded"
    _assert_supersession_log(caplog, stage=stage, reason="source_not_found_or_inaccessible")


@pytest.mark.anyio
async def test_worker_fails_imported_ingestion_when_provider_key_is_missing(
    db_session: AsyncSession,
) -> None:
    job = await _worker_job(db_session)

    async def no_cards(
        session: AsyncSession, user: User, workspace_id: str
    ) -> ChunkCardService | None:
        return None

    drive = FakeWorkerDrive(raw=b"# Worker\n\nCards required.")
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        chunk_card_service_factory=no_cards,
        drive=drive,  # type: ignore[arg-type]
    )

    assert await worker.run_once() is True
    await db_session.refresh(job)
    assert job.status == "failed_permanent"
    assert job.error_code == "missing_provider_key"
    assert drive.download_reads == 1


@pytest.mark.anyio
async def test_worker_fails_pdf_ingestion_when_llamaparse_key_is_missing(
    db_session: AsyncSession,
) -> None:
    job = await _worker_job(db_session)
    job.mime_type = "application/pdf"
    await db_session.commit()

    async def no_converter(
        session: AsyncSession, user: User, workspace_id: str, job: ExtractionJob
    ) -> object:
        raise IngestionCredentialError("missing_llamaparse_key")

    drive = FakeWorkerDrive(raw=b"pdf", mime_type="application/pdf")
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        document_converter_factory=no_converter,  # type: ignore[arg-type]
        drive=drive,  # type: ignore[arg-type]
    )

    assert await worker.run_once() is True
    await db_session.refresh(job)
    assert job.status == "failed_permanent"
    assert job.error_code == "missing_llamaparse_key"
    assert drive.download_reads == 1


@pytest.mark.anyio
async def test_worker_does_not_retry_provider_authentication_failure(
    db_session: AsyncSession,
) -> None:
    job = await _worker_job(db_session)

    class AuthenticationFailProvider(FakeChunkCardProvider):
        async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
            raise ProviderAuthenticationError("groq", 401)

    drive = FakeWorkerDrive(raw=b"# Worker\n\nProvider auth failure.")
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(
            chunk_cards=ChunkCardService(provider=AuthenticationFailProvider())
        ),
        drive=drive,  # type: ignore[arg-type]
    )

    assert await worker.run_once() is True
    await db_session.refresh(job)
    assert job.status == "failed_permanent"
    assert job.error_code == "provider_authentication_failed"
    assert job.attempt_count == 1


@pytest.mark.anyio
async def test_worker_loop_survives_poll_failure_and_applies_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    sleeps: list[float] = []

    class LoopWorker(ExtractionWorker):
        async def run_once(self) -> bool:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("database unavailable")
            self.stop()
            return False

    worker = LoopWorker(
        sessions=None,  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=object(),  # type: ignore[arg-type]
    )

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(worker_module.asyncio, "sleep", fake_sleep)
    await worker.run_forever()

    assert calls == 2
    assert sleeps == [1]


@pytest.mark.anyio
async def test_worker_waits_for_wake_queue_when_idle() -> None:
    waits: list[float] = []

    class WakeQueue:
        async def open(self) -> None:
            return None

        async def wait(self, timeout_seconds: float) -> None:
            waits.append(timeout_seconds)
            worker.stop()

        async def close(self) -> None:
            return None

    class IdleWorker(ExtractionWorker):
        async def run_once(self) -> bool:
            return False

        async def _idle_sleep_seconds(self) -> float:
            return 42.0

    worker = IdleWorker(
        sessions=None,  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=object(),  # type: ignore[arg-type]
        wake_queue=WakeQueue(),
    )

    await worker.run_forever()

    assert waits == [42.0]


@pytest.mark.anyio
async def test_worker_loop_does_not_swallow_cancellation() -> None:
    class CancelledWorker(ExtractionWorker):
        async def run_once(self) -> bool:
            raise asyncio.CancelledError

    worker = CancelledWorker(
        sessions=None,  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=object(),  # type: ignore[arg-type]
    )

    with pytest.raises(asyncio.CancelledError):
        await worker.run_forever()


@pytest.mark.anyio
async def test_worker_source_lookup_failure_is_retried_without_escaping() -> None:
    job = SimpleNamespace(
        id="job-1",
        workspace_id="workspace-1",
        status="extracting",
        attempt_count=1,
        available_at=None,
        claimed_at=datetime.now(UTC),
        completed_at=None,
        error_code=None,
    )

    class Session:
        async def __aenter__(self) -> "Session":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def get(self, model: object, _: str) -> object | None:
            return job if model is ExtractionJob else None

        async def commit(self) -> None:
            return None

    class SourceFailingWorker(ExtractionWorker):
        async def _source(self, session: object, job: object) -> None:
            raise RuntimeError("database unavailable")

    worker = SourceFailingWorker(
        sessions=lambda: Session(),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=object(),  # type: ignore[arg-type]
    )

    await worker._process(job.id)

    assert job.status == "failed_retryable"
    assert job.error_code == "worker_unexpected_error"


@pytest.mark.anyio
async def test_worker_rolls_back_when_database_revision_changes_before_commit(
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job = await _worker_job(db_session)
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=DatabaseRevisionChangingIngestion(),
        drive=FakeWorkerDrive(raw=b"# Worker\n\nDo not index this."),  # type: ignore[arg-type]
    )

    with caplog.at_level(logging.INFO, logger=worker_module.__name__):
        assert await worker.run_once() is True
    await db_session.refresh(job)
    extraction = await db_session.scalar(
        select(ContentExtraction).where(ContentExtraction.note_version_id == job.note_version_id)
    )

    assert job.status == "superseded"
    assert job.error_code == "source_content_changed"
    assert extraction is None
    _assert_supersession_log(
        caplog, stage="finalize", reason="newer_note_version_checksum_changed"
    )


@pytest.mark.anyio
async def test_worker_publishes_same_content_after_drive_revision_changes(
    db_session: AsyncSession,
) -> None:
    job = await _worker_job(db_session)
    raw = b"# Worker\n\nSame source bytes."
    version = await db_session.get(NoteVersion, job.note_version_id)
    assert version is not None
    version.content_checksum = checksum(raw)
    job.source_checksum = checksum(raw)
    await db_session.commit()
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=SameContentRevisionChangingIngestion(),
        drive=FakeWorkerDrive(raw=raw, revision_id="revision-2"),  # type: ignore[arg-type]
    )

    assert await worker.run_once() is True
    await db_session.refresh(job)
    latest = await db_session.scalar(
        select(NoteVersion)
        .where(NoteVersion.note_id == version.note_id)
        .order_by(NoteVersion.created_at.desc(), NoteVersion.id.desc())
        .limit(1)
    )
    assert job.status == "indexed"
    assert latest is not None and latest.drive_revision_id == "revision-2"
    assert latest.content_extraction_id is not None


@pytest.mark.anyio
async def test_legacy_job_indexes_bytes_despite_drive_revision_change(
    db_session: AsyncSession,
) -> None:
    job = await _worker_job(db_session)
    raw = b"# Worker\n\nLegacy queued source bytes."
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=FakeWorkerDrive(raw=raw, revision_id="revision-2"),  # type: ignore[arg-type]
    )

    assert await worker.run_once() is True
    await db_session.refresh(job)
    version = await db_session.get(NoteVersion, job.note_version_id)

    assert job.status == "indexed"
    assert job.source_checksum == checksum(raw)
    assert version is not None and version.content_extraction_id is not None


@pytest.mark.anyio
async def test_worker_rejects_changed_content_with_unchanged_drive_revision(
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
) -> None:
    job = await _worker_job(db_session)
    version = await db_session.get(NoteVersion, job.note_version_id)
    assert version is not None
    expected_raw = b"# Worker\n\nExpected source content."
    version.content_checksum = checksum(expected_raw)
    job.source_checksum = checksum(expected_raw)
    await db_session.commit()
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        # The Drive revision token is unchanged, but the fetched bytes are not
        # the content snapshot that was checksummed when this job was queued.
        drive=FakeWorkerDrive(
            raw=b"# Worker\n\nDifferent source content.", revision_id="revision-1"
        ),  # type: ignore[arg-type]
    )

    with caplog.at_level(logging.INFO, logger=worker_module.__name__):
        assert await worker.run_once() is True
    await db_session.refresh(job)
    extraction = await db_session.scalar(
        select(ContentExtraction).where(ContentExtraction.note_version_id == job.note_version_id)
    )

    assert job.status == "superseded"
    assert job.error_code == "source_content_changed"
    assert extraction is None
    _assert_supersession_log(
        caplog, stage="checksum", reason="source_checksum_mismatch"
    )


@pytest.mark.anyio
async def test_same_content_new_revision_reuses_indexed_chunks_and_retrieval(
    db_session: AsyncSession,
) -> None:
    first_job = await _worker_job(db_session)
    raw = b"# Stable\n\nKeep this indexed evidence available."

    class CountingIngestionService(IngestionService):
        def __init__(self) -> None:
            super().__init__()
            self.extraction_calls = 0

        async def _create_extraction_and_chunks(self, *args: object, **kwargs: object):
            self.extraction_calls += 1
            return await super()._create_extraction_and_chunks(
                *args, **kwargs  # type: ignore[arg-type]
            )

    ingestion = CountingIngestionService()
    await ingestion.index_job(db_session, job=first_job, raw=raw, filename="stable.md")
    first_version = await db_session.get(NoteVersion, first_job.note_version_id)
    assert first_version is not None
    note = await db_session.get(Note, first_version.note_id)
    assert note is not None
    next_version = NoteVersion(note_id=note.id, drive_revision_id="revision-2")
    db_session.add(next_version)
    await db_session.flush()
    next_job = await ingestion.enqueue(
        db_session,
        workspace_id=first_job.workspace_id,
        note_version_id=next_version.id,
        attachment_id=None,
        source_revision_id="revision-2",
        mime_type="text/markdown",
    )
    await db_session.commit()
    retrieval = RetrievalService(
        encoder=FakeEmbeddingEncoder(), model_name="none", model_revision="none"
    )
    before_checksum_verification = await retrieval.retrieve(
        db_session,
        workspace_id=first_job.workspace_id,
        prompt="indexed evidence",
        revisions_by_note_id={note.id: "revision-2"},
    )

    reused = await ingestion.index_job(db_session, job=next_job, raw=raw, filename="stable.md")

    chunks = list(
        await db_session.scalars(
            select(ContentChunk)
            .where(ContentChunk.content_extraction_id == reused.id)
            .order_by(ContentChunk.ordinal)
        )
    )
    results = await retrieval.retrieve(
        db_session,
        workspace_id=first_job.workspace_id,
        prompt="indexed evidence",
        revisions_by_note_id={note.id: "revision-2"},
    )

    assert before_checksum_verification == []
    assert ingestion.extraction_calls == 1
    assert reused.source_checksum == checksum(raw)
    assert reused.status == "indexed"
    assert [chunk.text for chunk in chunks] == ["Keep this indexed evidence available."]
    assert [result.text for result in results] == ["Keep this indexed evidence available."]


def test_pdf_extractor_rejects_image_sources() -> None:
    with pytest.raises(DocumentConversionError, match="unsupported_mime_type"):
        extract_pdf_document(
            b"image-bytes",
            mime_type="image/png",
            filename="receipt.png",
            converter=FakeDocumentConverter(),
        )


@pytest.mark.anyio
async def test_native_ingestion_is_idempotent_and_persists_citation_chunks(
    db_session: AsyncSession,
) -> None:
    user = User(
        google_subject="ingestion-user", email="ingestion@example.com", display_name="Ingestion"
    )
    workspace = Workspace(name="Ingestion")
    db_session.add_all((user, workspace))
    await db_session.flush()
    note = Note(
        workspace_id=workspace.id,
        drive_file_id="drive-1",
        created_by_user_id=user.id,
        is_app_created=True,
    )
    db_session.add(note)
    await db_session.flush()
    version = NoteVersion(note_id=note.id, drive_revision_id="revision-1")
    db_session.add(version)
    await db_session.flush()
    encoder = FakeEmbeddingEncoder()
    service = IngestionService(
        embeddings=ChunkEmbeddingService(
            encoder=encoder, model_name="test-model", model_revision="test-v1"
        ),
        chunk_cards=ChunkCardService(provider=FakeChunkCardProvider()),
    )
    job = await service.enqueue(
        session=db_session,
        workspace_id=workspace.id,
        note_version_id=version.id,
        attachment_id=None,
        source_revision_id="revision-1",
        mime_type="text/markdown",
    )
    assert (
        await service.enqueue(
            session=db_session,
            workspace_id=workspace.id,
            note_version_id=version.id,
            attachment_id=None,
            source_revision_id="revision-1",
            mime_type="text/markdown",
        )
        is job
    )

    extraction = await service.index_native_job(
        db_session,
        job=job,
        raw=b"<doc id='roadmap'>\n# Roadmap\n\nShip\t ingestion\n safely.\n</doc>",
    )
    await db_session.commit()
    chunks = list(
        await db_session.scalars(
            select(ContentChunk).where(ContentChunk.content_extraction_id == extraction.id)
        )
    )

    assert job.status == extraction.status == "indexed"
    assert len(chunks) == 1
    assert chunks[0].section_path == ["Roadmap"]
    assert chunks[0].line_start == 3
    assert extraction.extracted_text == "# Roadmap Ship ingestion safely."
    assert chunks[0].text == "Ship ingestion safely."
    assert chunks[0].search_text == "Ship ingestion safely."
    assert encoder.inputs == ["Ship ingestion safely."]
    assert encoder.batch_sizes == [8]
    embedding = await db_session.scalar(
        select(ContentEmbedding).where(ContentEmbedding.content_chunk_id == chunks[0].id)
    )
    assert embedding is not None
    assert embedding.status == "indexed"
    assert embedding.vector_data == [1.0, float(len(chunks[0].search_text))]
    card = await db_session.scalar(
        select(ChunkCard).where(ChunkCard.content_chunk_id == chunks[0].id)
    )
    assert card is None
    assert await db_session.scalar(
        select(ContentExtraction).where(ContentExtraction.id == extraction.id)
    )
    assert len(list(await db_session.scalars(select(ExtractionJob)))) == 1


@pytest.mark.anyio
async def test_synced_note_builds_cards_without_derived_grouping(db_session: AsyncSession) -> None:
    user = User(google_subject="synced-user", email="synced@example.com")
    workspace = Workspace(name="Synced")
    db_session.add_all((user, workspace))
    await db_session.flush()
    note = Note(
        workspace_id=workspace.id,
        drive_file_id="external-google-doc",
        created_by_user_id=user.id,
        is_app_created=False,
    )
    db_session.add(note)
    await db_session.flush()
    version = NoteVersion(note_id=note.id, drive_revision_id="external-v1")
    db_session.add(version)
    await db_session.flush()
    service = IngestionService(
        embeddings=ChunkEmbeddingService(
            encoder=FakeEmbeddingEncoder(), model_name="test-model", model_revision="test-v1"
        ),
        chunk_cards=ChunkCardService(provider=FakeChunkCardProvider()),
    )
    job = await service.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=version.id,
        attachment_id=None,
        source_revision_id=version.drive_revision_id,
        mime_type="application/vnd.google-apps.document",
    )

    extraction = await service.index_native_job(
        db_session, job=job, raw=b"# Imported plan\n\nExternal knowledge."
    )

    chunk = await db_session.scalar(
        select(ContentChunk).where(ContentChunk.content_extraction_id == extraction.id)
    )
    assert chunk is not None
    card = await db_session.scalar(select(ChunkCard).where(ChunkCard.content_chunk_id == chunk.id))
    assert card is not None
    assert card.description_vector_data is None
    assert card.description_embedding_model_name is None
    assert card.description_embedding_model_revision is None


class SemanticDescriptionEncoder:
    def encode(self, text: str) -> tuple[float, ...]:
        if "Automobiles" in text or "Vehicles" in text:
            return (0.0, 1.0)
        if "First" in text:
            return (1.0, 0.0)
        return (0.7, 0.714142842854285)


class SemanticDescriptionProvider:
    provider_name = "fake_cards"
    model = "semantic-test"

    async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        return [
            {
                "chunk_id": chunk["chunk_id"],
                "description": (
                    "Automobiles need motors."
                    if chunk["heading"] == "First"
                    else "Vehicles use engines."
                ),
                "importance": "core",
                "coverage_roles": ["mechanism"],
            }
            for chunk in chunks
        ]


@pytest.mark.anyio
async def test_chunk_cards_store_semantic_descriptions_without_derived_grouping(
    db_session: AsyncSession,
) -> None:
    user = User(google_subject="semantic-card-user", email="semantic-card@example.com")
    workspace = Workspace(name="Semantic cards")
    db_session.add_all((user, workspace))
    await db_session.flush()
    note = Note(
        workspace_id=workspace.id,
        drive_file_id="semantic-card-note",
        created_by_user_id=user.id,
        is_app_created=False,
    )
    db_session.add(note)
    await db_session.flush()
    version = NoteVersion(note_id=note.id, drive_revision_id="semantic-card-v1")
    db_session.add(version)
    await db_session.flush()
    encoder = SemanticDescriptionEncoder()
    service = IngestionService(
        embeddings=ChunkEmbeddingService(
            encoder=encoder, model_name="semantic-model", model_revision="semantic-v1"
        ),
        chunk_cards=ChunkCardService(provider=SemanticDescriptionProvider()),
    )
    job = await service.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=version.id,
        attachment_id=None,
        source_revision_id=version.drive_revision_id,
        mime_type="application/vnd.google-apps.document",
    )

    extraction = await service.index_native_job(
        db_session,
        job=job,
        raw=b"# First\n\nFirst evidence.\n\n# Second\n\nSecond evidence.",
    )

    cards = list(
        await db_session.scalars(
            select(ChunkCard).join(ContentChunk).where(
                ContentChunk.content_extraction_id == extraction.id
            )
        )
    )
    assert [card.description for card in cards] == [
        "Automobiles need motors.",
        "Vehicles use engines.",
    ]


@pytest.mark.anyio
async def test_chunk_cards_keep_only_each_chunk_section_path(
    db_session: AsyncSession,
) -> None:
    user = User(google_subject="outline-user", email="outline@example.com")
    workspace = Workspace(name="Outline")
    db_session.add_all((user, workspace))
    await db_session.flush()
    attachment = Attachment(
        workspace_id=workspace.id, drive_file_id="outline-drive", created_by_user_id=user.id
    )
    db_session.add(attachment)
    await db_session.flush()
    provider = RecordingChunkCardProvider()
    service = IngestionService(
        chunk_cards=ChunkCardService(provider=provider, batch_size=8),
        document_converter=FakeDocumentConverter(
            markdown="# Plan\n\nOne.\n\n## Risks\nTwo.\n\n## Delivery\nThree."
        ),
    )
    job = await service.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=None,
        attachment_id=attachment.id,
        source_revision_id="outline-v1",
        mime_type="application/pdf",
    )
    await service.index_job(
        db_session,
        job=job,
        raw=b"pdf",
        filename="outline.pdf",
    )

    assert len(provider.batches) == 1
    batch = provider.batches[0]
    assert all("document_outline" not in chunk for chunk in batch)
    assert [chunk["heading"] for chunk in batch] == ["Plan", "Plan > Risks", "Plan > Delivery"]
    cards = list(await db_session.scalars(select(ChunkCard)))
    assert {card.document_title for card in cards} == {"outline — Plan"}
    assert {tuple(card.document_title_candidates or ()) for card in cards} == {("outline", "Plan")}
    assert {card.section_topic for card in cards} == {"Plan", "Plan > Risks", "Plan > Delivery"}


@pytest.mark.anyio
async def test_chunk_cards_dynamically_pack_more_than_six_when_budget_allows() -> None:
    class DynamicBudgetProvider(RecordingChunkCardProvider):
        def estimate_input_tokens(self, *, chunks: list[dict[str, object]]) -> int:
            return len(chunks) * 10

        def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool:
            return estimated_input_tokens <= 70

    provider = DynamicBudgetProvider()
    chunks = [
        {"chunk_id": f"chunk-{index}", "heading": "Plan", "text": "detail"}
        for index in range(7)
    ]

    cards = await describe_chunk_cards(provider, chunks=chunks)

    assert len(cards) == 7
    assert [len(batch) for batch in provider.batches] == [7]


@pytest.mark.anyio
async def test_chunk_cards_split_oversized_section_at_chunk_boundaries(
    db_session: AsyncSession,
) -> None:
    user = User(google_subject="split-user", email="split@example.com")
    workspace = Workspace(name="Split")
    db_session.add_all((user, workspace))
    await db_session.flush()
    attachment = Attachment(
        workspace_id=workspace.id, drive_file_id="split-drive", created_by_user_id=user.id
    )
    db_session.add(attachment)
    await db_session.flush()
    provider = TwoChunkProvider()
    service = IngestionService(
        chunk_cards=ChunkCardService(provider=provider, batch_size=24),
        document_converter=FakeDocumentConverter(markdown="# Large\n\n" + "detail " * 800),
    )
    job = await service.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=None,
        attachment_id=attachment.id,
        source_revision_id="split-v1",
        mime_type="application/pdf",
    )
    await service.index_job(
        db_session,
        job=job,
        raw=b"pdf",
        filename="split.pdf",
    )

    assert len(provider.batches) >= 2
    assert all(len(batch) <= 2 for batch in provider.batches)
    assert all(chunk["heading"] == "Large" for batch in provider.batches for chunk in batch)


@pytest.mark.anyio
async def test_worker_defers_groq_quota_without_consuming_an_attempt(
    db_session: AsyncSession,
) -> None:
    job = await _worker_job(db_session)

    class QuotaIngestion:
        async def index_job(self, *args: object, **kwargs: object) -> None:
            raise ChunkCardQuotaError(30)

    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=QuotaIngestion(),  # type: ignore[arg-type]
        drive=FakeWorkerDrive(raw=b"# Quota\n\nDeferred."),  # type: ignore[arg-type]
    )
    assert await worker.run_once() is True
    await db_session.refresh(job)
    assert job.status == "waiting_ai_quota"
    assert job.error_code == "groq_ingestion_quota_unavailable"
    assert job.attempt_count == 0


@pytest.mark.anyio
async def test_llamaparse_pdf_ingestion_persists_markdown_chunks(
    db_session: AsyncSession,
) -> None:
    user = User(google_subject="pdf-user", email="pdf@example.com")
    workspace = Workspace(name="PDFs")
    db_session.add_all((user, workspace))
    await db_session.flush()
    attachment = Attachment(
        workspace_id=workspace.id,
        drive_file_id="drive-pdf-1",
        created_by_user_id=user.id,
    )
    db_session.add(attachment)
    await db_session.flush()
    converter = FakeDocumentConverter("# Invoice\n\nPayment is due Friday.")
    service = IngestionService(document_converter=converter)
    job = await service.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=None,
        attachment_id=attachment.id,
        source_revision_id="pdf-revision-1",
        mime_type="application/pdf",
    )

    extraction = await service.index_job(
        db_session,
        job=job,
        raw=b"pdf-bytes",
        filename="invoice.pdf",
    )
    await db_session.commit()
    chunks = list(
        await db_session.scalars(
            select(ContentChunk).where(ContentChunk.content_extraction_id == extraction.id)
        )
    )

    assert job.extractor_version == llamaparse_extractor_version("fast")
    assert extraction.extractor_version == job.extractor_version
    assert job.status == extraction.status == "indexed"
    assert job.source_checksum == checksum(b"pdf-bytes")
    assert attachment.content_checksum == checksum(b"pdf-bytes")
    assert extraction.source_checksum == checksum(b"pdf-bytes")
    assert chunks[0].section_path == ["Invoice"]
    assert chunks[0].text == "Payment is due Friday."
    assert chunks[0].page_start is None
    assert converter.calls == [(b"pdf-bytes", "invoice.pdf", "application/pdf")]


@pytest.mark.anyio
async def test_llamaparse_unavailable_marks_job_retryable(db_session: AsyncSession) -> None:
    user = User(google_subject="pdf-user", email="pdf@example.com")
    workspace = Workspace(name="PDFs")
    db_session.add_all((user, workspace))
    await db_session.flush()
    attachment = Attachment(
        workspace_id=workspace.id,
        drive_file_id="drive-pdf-1",
        created_by_user_id=user.id,
    )
    db_session.add(attachment)
    await db_session.flush()
    service = IngestionService(document_converter=UnavailableDocumentConverter())
    job = await service.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=None,
        attachment_id=attachment.id,
        source_revision_id="pdf-revision-1",
        mime_type="application/pdf",
    )

    with pytest.raises(DocumentConversionUnavailableError):
        await service.index_job(db_session, job=job, raw=b"pdf-bytes", filename="scan.pdf")

    assert job.status == "failed_retryable"
    assert job.error_code == "llamaparse_unavailable"


@pytest.mark.anyio
async def test_hybrid_retrieval_returns_only_the_requested_current_note_revision(
    db_session: AsyncSession,
) -> None:
    user = User(google_subject="retrieval-user", email="retrieval@example.com")
    workspace = Workspace(name="Retrieval")
    db_session.add_all((user, workspace))
    await db_session.flush()
    note = Note(
        workspace_id=workspace.id,
        drive_file_id="drive-retrieval",
        created_by_user_id=user.id,
    )
    db_session.add(note)
    await db_session.flush()
    version = NoteVersion(note_id=note.id, drive_revision_id="revision-current")
    db_session.add(version)
    await db_session.flush()
    encoder = FakeEmbeddingEncoder()
    ingestion = IngestionService(
        embeddings=ChunkEmbeddingService(
            encoder=encoder, model_name="test-model", model_revision="test-v1"
        )
    )
    job = await ingestion.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=version.id,
        attachment_id=None,
        source_revision_id=version.drive_revision_id,
        mime_type="text/markdown",
    )
    await ingestion.index_native_job(
        db_session, job=job, raw=b"# Deployment\n\nRotate the production API token."
    )
    await db_session.commit()

    results = await RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    ).retrieve(
        db_session,
        workspace_id=workspace.id,
        prompt="Which production token needs rotation?",
        revisions_by_note_id={note.id: "revision-current"},
    )

    assert len(results) == 1
    assert results[0].note_id == note.id

    note.drive_trashed = True
    assert await RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    ).retrieve(
        db_session,
        workspace_id=workspace.id,
        prompt="Which credential needs rotation?",
        revisions_by_note_id={note.id: version.drive_revision_id},
    ) == []
    note.drive_trashed = False
    note.deleted_at = datetime.now(UTC)
    assert await RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    ).retrieve(
        db_session,
        workspace_id=workspace.id,
        prompt="Which credential needs rotation?",
        revisions_by_note_id={note.id: version.drive_revision_id},
    ) == []
    assert results[0].section_path == ("Deployment",)
    assert results[0].text == "Rotate the production API token."


@pytest.mark.anyio
async def test_hybrid_retrieval_applies_post_rrf_cosine_gate_after_ranking(
    db_session: AsyncSession,
) -> None:
    class ThresholdEncoder:
        def encode(self, text: str) -> tuple[float, float]:
            normalized = text.casefold()
            if normalized == "find alpha":
                return (1.0, 0.0)
            if "alpha evidence" in normalized:
                return (1.0, 0.0)
            if "boundary evidence" in normalized:
                return (0.6, 0.8)
            if "below evidence" in normalized:
                return (0.59, (1 - 0.59**2) ** 0.5)
            return (0.0, 1.0)

    user = User(google_subject="post-rrf-user", email="post-rrf@example.com")
    workspace = Workspace(name="Post-RRF")
    db_session.add_all((user, workspace))
    await db_session.flush()
    note = Note(
        workspace_id=workspace.id,
        drive_file_id="post-rrf-note",
        created_by_user_id=user.id,
    )
    db_session.add(note)
    await db_session.flush()
    version = NoteVersion(note_id=note.id, drive_revision_id="post-rrf-v1")
    db_session.add(version)
    await db_session.flush()
    encoder = ThresholdEncoder()
    ingestion = IngestionService(
        embeddings=ChunkEmbeddingService(
            encoder=encoder, model_name="test-model", model_revision="test-v1"
        )
    )
    job = await ingestion.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=version.id,
        attachment_id=None,
        source_revision_id=version.drive_revision_id,
        mime_type="text/markdown",
    )
    await ingestion.index_native_job(
        db_session,
        job=job,
        raw=(
            b"# Relevant\n\nAlpha evidence.\n\n"
            b"# Boundary\n\nBoundary evidence.\n\n"
            b"# Below\n\nBelow evidence.\n\n"
            b"# Noise\n\nUnrelated evidence."
        ),
    )
    await db_session.commit()

    retrieval = RetrievalService(encoder=encoder, model_name="test-model", model_revision="test-v1")
    baseline = await retrieval.retrieve(
        db_session,
        workspace_id=workspace.id,
        prompt="Find alpha",
        revisions_by_note_id={note.id: version.drive_revision_id},
        limit=8,
    )
    filtered = await retrieval.retrieve(
        db_session,
        workspace_id=workspace.id,
        prompt="Find alpha",
        revisions_by_note_id={note.id: version.drive_revision_id},
        limit=8,
        post_rrf_cosine_threshold=0.60,
    )

    assert len(baseline) == 4
    assert [chunk.section_path for chunk in filtered] == [("Relevant",), ("Boundary",)]


@pytest.mark.anyio
async def test_sqlite_retrieval_uses_lexical_fallback_when_postgres_fts_is_unavailable(
    db_session: AsyncSession,
) -> None:
    """SQLite development/test databases retain the deterministic lexical fallback."""
    user = User(google_subject="sqlite-fts", email="sqlite-fts@example.com")
    workspace = Workspace(name="SQLite FTS fallback")
    db_session.add_all((user, workspace))
    await db_session.flush()
    note = Note(
        workspace_id=workspace.id,
        drive_file_id="sqlite-fts-note",
        created_by_user_id=user.id,
    )
    db_session.add(note)
    await db_session.flush()
    version = NoteVersion(note_id=note.id, drive_revision_id="sqlite-fts-v1")
    db_session.add(version)
    await db_session.flush()
    encoder = FakeEmbeddingEncoder()
    ingestion = IngestionService(
        embeddings=ChunkEmbeddingService(
            encoder=encoder, model_name="test-model", model_revision="test-v1"
        )
    )
    job = await ingestion.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=version.id,
        attachment_id=None,
        source_revision_id=version.drive_revision_id,
        mime_type="text/markdown",
    )
    await ingestion.index_native_job(
        db_session, job=job, raw=b"# Launch\n\nRotate the production database credential."
    )
    await db_session.commit()

    results = await RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    ).retrieve(
        db_session,
        workspace_id=workspace.id,
        prompt="Which credential needs rotation?",
        revisions_by_note_id={note.id: version.drive_revision_id},
    )

    assert len(results) == 1
    assert results[0].note_id == note.id


@pytest.mark.anyio
async def test_workspace_retrieval_excludes_stale_note_revisions(
    db_session: AsyncSession,
) -> None:
    user = User(google_subject="workspace-retrieval", email="workspace@example.com")
    workspace = Workspace(name="Workspace retrieval")
    db_session.add_all((user, workspace))
    await db_session.flush()
    fresh_note = Note(
        workspace_id=workspace.id,
        drive_file_id="drive-fresh",
        created_by_user_id=user.id,
    )
    stale_note = Note(
        workspace_id=workspace.id,
        drive_file_id="drive-stale",
        created_by_user_id=user.id,
    )
    db_session.add_all((fresh_note, stale_note))
    await db_session.flush()
    fresh_version = NoteVersion(note_id=fresh_note.id, drive_revision_id="fresh-revision")
    stale_version = NoteVersion(note_id=stale_note.id, drive_revision_id="stale-revision")
    db_session.add_all((fresh_version, stale_version))
    await db_session.flush()
    encoder = FakeEmbeddingEncoder()
    ingestion = IngestionService(
        embeddings=ChunkEmbeddingService(
            encoder=encoder, model_name="test-model", model_revision="test-v1"
        )
    )
    for version, text in (
        (fresh_version, b"# Roadmap\n\nShip workspace search safely."),
        (stale_version, b"# Old roadmap\n\nDo not use stale retrieval content."),
    ):
        job = await ingestion.enqueue(
            db_session,
            workspace_id=workspace.id,
            note_version_id=version.id,
            attachment_id=None,
            source_revision_id=version.drive_revision_id,
            mime_type="text/markdown",
        )
        await ingestion.index_native_job(db_session, job=job, raw=text)
    db_session.add(NoteVersion(note_id=stale_note.id, drive_revision_id="new-revision"))
    await db_session.commit()

    results = await RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    ).retrieve_workspace(
        db_session,
        workspace_id=workspace.id,
        prompt="What is the workspace roadmap?",
    )

    assert [result.note_id for result in results] == [fresh_note.id]
    assert results[0].revision_id == "fresh-revision"

    fresh_note.drive_trashed = True
    assert await RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    ).retrieve_workspace(
        db_session,
        workspace_id=workspace.id,
        prompt="What is the workspace roadmap?",
    ) == []
    fresh_note.drive_trashed = False
    fresh_note.deleted_at = datetime.now(UTC)
    assert await RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    ).retrieve_workspace(
        db_session,
        workspace_id=workspace.id,
        prompt="What is the workspace roadmap?",
    ) == []


@pytest.mark.anyio
async def test_update_candidate_retrieval_respects_personal_folder_and_global_scopes(
    db_session: AsyncSession,
) -> None:
    first = User(google_subject="scope-first", email="first@example.com")
    second = User(google_subject="scope-second", email="second@example.com")
    workspace = Workspace(name="Scoped retrieval")
    db_session.add_all((first, second, workspace))
    await db_session.flush()
    notes = [
        Note(
            workspace_id=workspace.id,
            drive_file_id="personal-first",
            created_by_user_id=first.id,
            knowledge_scope="personal",
            scope_folder_id="personal-first-folder",
        ),
        Note(
            workspace_id=workspace.id,
            drive_file_id="personal-second",
            created_by_user_id=second.id,
            knowledge_scope="personal",
            scope_folder_id="personal-second-folder",
        ),
        Note(
            workspace_id=workspace.id,
            drive_file_id="folder-a",
            created_by_user_id=first.id,
            knowledge_scope="folder",
            scope_folder_id="folder-a",
        ),
        Note(
            workspace_id=workspace.id,
            drive_file_id="folder-b",
            created_by_user_id=second.id,
            knowledge_scope="folder",
            scope_folder_id="folder-b",
        ),
        Note(
            workspace_id=workspace.id,
            drive_file_id="global",
            created_by_user_id=first.id,
            knowledge_scope="global",
            scope_folder_id="global-folder",
        ),
    ]
    db_session.add_all(notes)
    await db_session.flush()
    encoder = FakeEmbeddingEncoder()
    ingestion = IngestionService(
        embeddings=ChunkEmbeddingService(
            encoder=encoder, model_name="test-model", model_revision="test-v1"
        )
    )
    for index, note in enumerate(notes):
        version = NoteVersion(note_id=note.id, drive_revision_id=f"scope-revision-{index}")
        db_session.add(version)
        await db_session.flush()
        job = await ingestion.enqueue(
            db_session,
            workspace_id=workspace.id,
            note_version_id=version.id,
            attachment_id=None,
            source_revision_id=version.drive_revision_id,
            mime_type="text/markdown",
        )
        await ingestion.index_native_job(
            db_session, job=job, raw=b"# Policy\n\nShared launch policy."
        )
    await db_session.commit()
    retrieval = RetrievalService(encoder=encoder, model_name="test-model", model_revision="test-v1")

    personal = await retrieval.retrieve_workspace(
        db_session,
        workspace_id=workspace.id,
        prompt="launch policy",
        viewer_user_id=first.id,
        candidate_scope="personal",
        note_only=True,
    )
    folder = await retrieval.retrieve_workspace(
        db_session,
        workspace_id=workspace.id,
        prompt="launch policy",
        viewer_user_id=first.id,
        candidate_scope="folder",
        scope_folder_id="folder-a",
        note_only=True,
    )

    assert {result.note_id for result in personal} == {notes[0].id}
    assert {result.note_id for result in folder} == {notes[2].id, notes[4].id}


@pytest.mark.anyio
async def test_hybrid_retrieval_returns_only_the_requested_attachment_revision(
    db_session: AsyncSession,
) -> None:
    user = User(google_subject="attachment-retrieval", email="attachment@example.com")
    workspace = Workspace(name="Attachment retrieval")
    db_session.add_all((user, workspace))
    await db_session.flush()
    attachment = Attachment(
        workspace_id=workspace.id,
        drive_file_id="drive-image-2",
        created_by_user_id=user.id,
    )
    db_session.add(attachment)
    await db_session.flush()
    encoder = FakeEmbeddingEncoder()
    ingestion = IngestionService(
        embeddings=ChunkEmbeddingService(
            encoder=encoder, model_name="test-model", model_revision="test-v1"
        )
    )
    job = await ingestion.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=None,
        attachment_id=attachment.id,
        source_revision_id="image-revision-current",
        mime_type="text/markdown",
    )
    await ingestion.index_native_job(
        db_session, job=job, raw=b"# Receipt\n\nThe camera was purchased on Friday."
    )
    await db_session.commit()

    results = await RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    ).retrieve(
        db_session,
        workspace_id=workspace.id,
        prompt="When was the camera purchased?",
        revisions_by_note_id={},
        revisions_by_attachment_id={attachment.id: "image-revision-current"},
    )

    assert len(results) == 1
    assert results[0].attachment_id == attachment.id
    assert results[0].source_type == "attachment"
    assert results[0].note_id is None

    attachment.drive_trashed = True
    assert await RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    ).retrieve(
        db_session,
        workspace_id=workspace.id,
        prompt="When was the camera purchased?",
        revisions_by_note_id={},
        revisions_by_attachment_id={attachment.id: "image-revision-current"},
    ) == []
    attachment.drive_trashed = False
    attachment.deleted_at = datetime.now(UTC)
    assert await RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    ).retrieve(
        db_session,
        workspace_id=workspace.id,
        prompt="When was the camera purchased?",
        revisions_by_note_id={},
        revisions_by_attachment_id={attachment.id: "image-revision-current"},
    ) == []


@pytest.mark.anyio
async def test_workspace_attachment_retrieval_sql_joins_extraction_job_before_reference(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = User(google_subject="workspace-attachment", email="workspace-attachment@example.com")
    workspace = Workspace(name="Workspace attachment retrieval")
    db_session.add_all((user, workspace))
    await db_session.flush()
    attachment = Attachment(
        workspace_id=workspace.id,
        drive_file_id="drive-workspace-attachment",
        created_by_user_id=user.id,
    )
    db_session.add(attachment)
    await db_session.flush()
    encoder = FakeEmbeddingEncoder()
    ingestion = IngestionService(
        embeddings=ChunkEmbeddingService(
            encoder=encoder, model_name="test-model", model_revision="test-v1"
        )
    )
    job = await ingestion.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=None,
        attachment_id=attachment.id,
        source_revision_id="current-revision",
        mime_type="text/markdown",
    )
    await ingestion.index_native_job(
        db_session, job=job, raw=b"# Purchase\n\nThe camera was purchased on Friday."
    )
    await db_session.commit()

    compiled_queries: list[str] = []
    original_execute = db_session.execute

    async def capture_execute(statement: object, *args: object, **kwargs: object) -> object:
        compiled = str(statement.compile(dialect=postgresql.dialect()))  # type: ignore[attr-defined]
        if "extraction_jobs" in compiled:
            compiled_queries.append(compiled)
        return await original_execute(statement, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(db_session, "execute", capture_execute)
    results = await RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    ).retrieve_workspace(
        db_session,
        workspace_id=workspace.id,
        prompt="When was the camera purchased?",
        viewer_user_id=user.id,
    )

    attachment_queries = [
        query
        for query in compiled_queries
        if "JOIN attachments ON" in query and "JOIN content_extractions ON" in query
    ]
    assert attachment_queries
    attachment_sql = attachment_queries[0]
    extraction_job_join = attachment_sql.index("JOIN extraction_jobs ON")
    latest_job_reference = attachment_sql.index("AND extraction_jobs.created_at =")
    assert extraction_job_join < latest_job_reference
    assert len(results) == 1
    assert results[0].attachment_id == attachment.id
    assert results[0].source_type == "attachment"


@pytest.mark.anyio
async def test_workspace_retrieval_hides_attachment_when_newer_revision_is_not_indexed(
    db_session: AsyncSession,
) -> None:
    user = User(google_subject="stale-attachment", email="stale-attachment@example.com")
    workspace = Workspace(name="Stale attachment")
    db_session.add_all((user, workspace))
    await db_session.flush()
    attachment = Attachment(
        workspace_id=workspace.id,
        drive_file_id="drive-stale-attachment",
        created_by_user_id=user.id,
    )
    db_session.add(attachment)
    await db_session.flush()
    encoder = FakeEmbeddingEncoder()
    ingestion = IngestionService(
        embeddings=ChunkEmbeddingService(
            encoder=encoder, model_name="test-model", model_revision="test-v1"
        )
    )
    indexed_job = await ingestion.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=None,
        attachment_id=attachment.id,
        source_revision_id="old-revision",
        mime_type="text/markdown",
    )
    await ingestion.index_native_job(db_session, job=indexed_job, raw=b"Old searchable content")
    current_job = await ingestion.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=None,
        attachment_id=attachment.id,
        source_revision_id="current-revision",
        mime_type="text/markdown",
    )
    current_job.status = "failed_retryable"
    await db_session.commit()

    results = await RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    ).retrieve_workspace(
        db_session,
        workspace_id=workspace.id,
        prompt="searchable",
    )

    assert results == []


@pytest.mark.anyio
async def test_workspace_retrieval_uses_verified_attachment_during_metadata_only_job(
    db_session: AsyncSession,
) -> None:
    user = User(google_subject="same-attachment", email="same-attachment@example.com")
    workspace = Workspace(name="Same attachment")
    db_session.add_all((user, workspace))
    await db_session.flush()
    attachment = Attachment(
        workspace_id=workspace.id,
        drive_file_id="drive-same-attachment",
        created_by_user_id=user.id,
    )
    db_session.add(attachment)
    await db_session.flush()
    encoder = FakeEmbeddingEncoder()
    ingestion = IngestionService(
        embeddings=ChunkEmbeddingService(
            encoder=encoder, model_name="test-model", model_revision="test-v1"
        )
    )
    raw = b"# Verified\n\nThe same content remains searchable."
    first = await ingestion.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=None,
        attachment_id=attachment.id,
        source_revision_id="revision-1",
        mime_type="text/markdown",
        source_checksum=checksum(raw),
    )
    await ingestion.index_native_job(db_session, job=first, raw=raw)
    newer = await ingestion.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=None,
        attachment_id=attachment.id,
        source_revision_id="revision-2",
        mime_type="text/markdown",
        source_checksum=checksum(raw),
    )
    assert newer.status == "pending"
    attachment.content_revision_id = "revision-2"
    await db_session.commit()

    results = await RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    ).retrieve_workspace(db_session, workspace_id=workspace.id, prompt="searchable")

    assert len(results) == 1
    assert results[0].attachment_id == attachment.id


@pytest.mark.anyio
async def test_attachment_cards_survive_metadata_only_revision(db_session: AsyncSession) -> None:
    user = User(google_subject="card-reuse", email="card-reuse@example.com")
    workspace = Workspace(name="Card reuse")
    db_session.add_all((user, workspace))
    await db_session.flush()
    attachment = Attachment(
        workspace_id=workspace.id,
        drive_file_id="drive-card-reuse",
        created_by_user_id=user.id,
    )
    db_session.add(attachment)
    await db_session.flush()
    raw = b"# Target sum\n\nCount combinations that reach the target."
    service = IngestionService(chunk_cards=ChunkCardService(provider=FakeChunkCardProvider()))
    job = await service.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=None,
        attachment_id=attachment.id,
        source_revision_id="revision-1",
        mime_type="text/markdown",
    )
    await service.index_native_job(db_session, job=job, raw=raw)
    reused = await service.reuse_verified_content(
        db_session,
        workspace_id=workspace.id,
        note_version_id=None,
        attachment_id=attachment.id,
        source_revision_id="revision-2",
        mime_type="text/markdown",
        extractor_version="native-text-v1",
        raw=raw,
    )
    assert reused
    rows = await CardContextBuilder(provider_name="fake_cards", model="test-cards")._rows(
        db_session, workspace.id, {}, {attachment.id: "revision-2"}
    )
    assert len(rows) == 1
    assert rows[0][5] == "revision-2"
