from collections.abc import AsyncIterator

import pytest
from ai_kit.documents import (
    DOCLING_CPU_THREADS,
    MAX_DOCUMENT_BYTES,
    OCR_BATCH_SIZE,
    PDF_PAGE_RANGE_SIZE,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.db.models import (
    Attachment,
    Base,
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
from ai_notes.services.ingestion import (
    DOCLING_EXTRACTOR_VERSION,
    DoclingDocumentConverter,
    DocumentConversionError,
    DocumentConversionUnavailableError,
    IngestionService,
    chunk_document,
    extract_docling_document,
    extract_native_text,
)
from ai_notes.services.retrieval import ChunkEmbeddingService, RetrievalService
from ai_notes.worker import ExtractionWorker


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
    def encode(self, text: str) -> tuple[float, ...]:
        return (1.0, float(len(text)))


class FakeDoclingConverter:
    def __init__(self, markdown: str = "# Converted\n\nConverted content.") -> None:
        self.markdown = markdown
        self.calls: list[tuple[bytes, str, str]] = []

    def convert(self, *, raw: bytes, filename: str, mime_type: str) -> str:
        self.calls.append((raw, filename, mime_type))
        return self.markdown


class UnavailableDoclingConverter:
    def convert(self, *, raw: bytes, filename: str, mime_type: str) -> str:
        raise DocumentConversionUnavailableError("docling_unavailable")


def test_docling_pdf_pipeline_uses_bounded_ocr_without_table_extraction() -> None:
    from docling.datamodel.base_models import InputFormat

    converter = DoclingDocumentConverter._build_converter()
    options = converter.format_to_options[InputFormat.PDF].pipeline_options

    assert options.do_ocr is True
    assert options.do_table_structure is False
    assert options.do_formula_enrichment is True
    assert options.do_picture_classification is False
    assert options.do_picture_description is False
    assert options.do_chart_extraction is False
    assert options.generate_page_images is False
    assert options.generate_picture_images is False
    assert options.accelerator_options.device.value == "cpu"
    assert options.accelerator_options.num_threads == DOCLING_CPU_THREADS
    assert options.document_timeout is None
    assert options.ocr_batch_size == OCR_BATCH_SIZE
    assert options.layout_batch_size == OCR_BATCH_SIZE
    assert options.queue_max_size == OCR_BATCH_SIZE


def test_docling_rejects_documents_larger_than_upload_limit() -> None:
    with pytest.raises(DocumentConversionError, match="document_too_large"):
        DoclingDocumentConverter().convert(
            raw=b"x" * (MAX_DOCUMENT_BYTES + 1),
            filename="large.pdf",
            mime_type="application/pdf",
        )


def test_docling_splits_large_pdfs_into_sequential_page_ranges() -> None:
    assert PDF_PAGE_RANGE_SIZE == 25
    assert DoclingDocumentConverter._pdf_page_ranges(0) == ()
    assert DoclingDocumentConverter._pdf_page_ranges(1) == ((1, 1),)
    assert DoclingDocumentConverter._pdf_page_ranges(127) == (
        (1, 25),
        (26, 50),
        (51, 75),
        (76, 100),
        (101, 125),
        (126, 127),
    )


def test_docling_converts_each_pdf_page_range_sequentially(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDocument:
        def export_to_markdown(self) -> str:
            return "converted range"

    class FakeResult:
        document = FakeDocument()

    class FakeConverter:
        def __init__(self) -> None:
            self.page_ranges: list[tuple[int, int]] = []

        def convert(self, *_: object, page_range: tuple[int, int], **__: object) -> FakeResult:
            self.page_ranges.append(page_range)
            return FakeResult()

    fake_converter = FakeConverter()
    monkeypatch.setattr(DoclingDocumentConverter, "_pdf_page_count", staticmethod(lambda _: 51))
    monkeypatch.setattr(
        DoclingDocumentConverter, "_build_converter", staticmethod(lambda: fake_converter)
    )

    markdown = DoclingDocumentConverter().convert(
        raw=b"pdf-bytes", filename="large.pdf", mime_type="application/pdf"
    )

    assert fake_converter.page_ranges == [(1, 25), (26, 50), (51, 51)]
    assert markdown == "converted range\n\nconverted range\n\nconverted range"


def test_docling_reuses_pipeline_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeDocument:
        def export_to_markdown(self) -> str:
            return "converted"

    class FakeResult:
        document = FakeDocument()

    class FakeConverter:
        def convert(self, *_: object, **__: object) -> FakeResult:
            return FakeResult()

    builds = 0

    def build_converter() -> FakeConverter:
        nonlocal builds
        builds += 1
        return FakeConverter()

    monkeypatch.setattr(DoclingDocumentConverter, "_pdf_page_count", staticmethod(lambda _: 1))
    monkeypatch.setattr(DoclingDocumentConverter, "_build_converter", staticmethod(build_converter))
    converter = DoclingDocumentConverter(reuse_pipeline=True)

    converter.convert(raw=b"first", filename="first.pdf", mime_type="application/pdf")
    converter.convert(raw=b"second", filename="second.pdf", mime_type="application/pdf")

    assert builds == 1


class FakeWorkerOnboarding:
    async def get_drive_access_token(self, session: AsyncSession, *, user: User) -> str:
        return "worker-token"


class FakeWorkerDrive:
    def __init__(self, *, raw: bytes, revision_id: str = "revision-1", fails: bool = False) -> None:
        self.raw = raw
        self.revision_id = revision_id
        self.fails = fails

    async def get_item(self, token: str, file_id: str) -> DriveItem:
        if self.fails:
            raise GoogleDriveError("unavailable")
        return DriveItem(
            id=file_id,
            name="source.md",
            mime_type="text/markdown",
            parent_ids=(),
            trashed=False,
            modified_at=None,
            revision_id=self.revision_id,
        )

    async def download(self, token: str, file_id: str) -> bytes:
        return self.raw


async def _worker_job(db_session: AsyncSession) -> ExtractionJob:
    user = User(google_subject="worker-user", email="worker@example.com")
    workspace = Workspace(name="Worker")
    db_session.add_all((user, workspace))
    await db_session.flush()
    note = Note(workspace_id=workspace.id, drive_file_id="drive-worker", created_by_user_id=user.id)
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


@pytest.mark.anyio
async def test_worker_claims_and_indexes_pending_job(db_session: AsyncSession) -> None:
    job = await _worker_job(db_session)
    worker = ExtractionWorker(
        sessions=async_sessionmaker(db_session.bind, expire_on_commit=False),  # type: ignore[arg-type]
        onboarding=FakeWorkerOnboarding(),  # type: ignore[arg-type]
        ingestion=IngestionService(),
        drive=FakeWorkerDrive(raw=b"# Worker\n\nIndexed asynchronously."),  # type: ignore[arg-type]
    )

    assert await worker.run_once() is True
    await db_session.refresh(job)
    extraction = await db_session.scalar(
        select(ContentExtraction).where(ContentExtraction.note_version_id == job.note_version_id)
    )
    assert job.status == "indexed"
    assert job.attempt_count == 1
    assert extraction is not None
    assert extraction.extracted_text == "# Worker\n\nIndexed asynchronously."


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


def test_docling_rejects_image_sources() -> None:
    with pytest.raises(DocumentConversionError, match="unsupported_mime_type"):
        extract_docling_document(
            b"image-bytes",
            mime_type="image/png",
            filename="receipt.png",
            converter=FakeDoclingConverter(),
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
    note = Note(workspace_id=workspace.id, drive_file_id="drive-1", created_by_user_id=user.id)
    db_session.add(note)
    await db_session.flush()
    version = NoteVersion(note_id=note.id, drive_revision_id="revision-1")
    db_session.add(version)
    await db_session.flush()
    service = IngestionService(
        embeddings=ChunkEmbeddingService(
            encoder=FakeEmbeddingEncoder(), model_name="test-model", model_revision="test-v1"
        )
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
        db_session, job=job, raw=b"# Roadmap\n\nShip ingestion safely."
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
    assert chunks[0].search_text == "Roadmap\nShip ingestion safely."
    embedding = await db_session.scalar(
        select(ContentEmbedding).where(ContentEmbedding.content_chunk_id == chunks[0].id)
    )
    assert embedding is not None
    assert embedding.status == "indexed"
    assert embedding.vector_data == [1.0, float(len(chunks[0].search_text))]
    assert await db_session.scalar(
        select(ContentExtraction).where(ContentExtraction.id == extraction.id)
    )
    assert len(list(await db_session.scalars(select(ExtractionJob)))) == 1


@pytest.mark.anyio
async def test_docling_pdf_ingestion_persists_markdown_chunks(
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
    converter = FakeDoclingConverter("# Invoice\n\nPayment is due Friday.")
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

    assert job.extractor_version == DOCLING_EXTRACTOR_VERSION
    assert job.status == extraction.status == "indexed"
    assert chunks[0].section_path == ["Invoice"]
    assert chunks[0].text == "Payment is due Friday."
    assert chunks[0].page_start is None
    assert converter.calls == [(b"pdf-bytes", "invoice.pdf", "application/pdf")]


@pytest.mark.anyio
async def test_docling_unavailable_marks_job_retryable(db_session: AsyncSession) -> None:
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
    service = IngestionService(document_converter=UnavailableDoclingConverter())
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
    assert job.error_code == "docling_unavailable"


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
    assert results[0].section_path == ("Deployment",)
    assert results[0].text == "Rotate the production API token."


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
    retrieval = RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    )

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
