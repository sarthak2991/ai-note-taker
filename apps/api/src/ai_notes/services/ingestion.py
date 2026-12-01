"""Provider-neutral ingestion contracts for native text and LlamaParse conversions."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime

from ai_kit.documents import (
    GOOGLE_DOCUMENT_MIME_TYPE,
    LLAMA_PARSE_EXTRACTOR_VERSION,
    llamaparse_extractor_version,
    NATIVE_EXTRACTOR_VERSION,
    PDF_MIME_TYPES,
    TEXT_MIME_TYPES,
    DocumentConversionAuthenticationError,
    DocumentConversionError,
    DocumentConversionRetryableError,
    DocumentConversionUnavailableError,
    ExtractedDocument,
    ExtractedSection,
    LlamaParseDocumentConverter,
    MarkdownDocumentConverter,
    checksum,
    chunk_document,
    extract_native_text,
    extract_pdf_document,
    retrieval_text,
    supports_ingestion_mime_type,
)
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import ContentChunk, ContentExtraction, ExtractionJob, Note, NoteVersion
from ai_notes.services.chunk_cards import ChunkCardService
from ai_notes.services.retrieval import ChunkEmbeddingService

__all__ = [
    "LLAMA_PARSE_EXTRACTOR_VERSION",
    "PDF_MIME_TYPES",
    "GOOGLE_DOCUMENT_MIME_TYPE",
    "NATIVE_EXTRACTOR_VERSION",
    "SourceRevisionSupersededError",
    "IngestionCredentialError",
    "TEXT_MIME_TYPES",
    "LlamaParseDocumentConverter",
    "DocumentConversionError",
    "DocumentConversionAuthenticationError",
    "DocumentConversionRetryableError",
    "DocumentConversionUnavailableError",
    "ExtractedDocument",
    "ExtractedSection",
    "IngestionService",
    "MarkdownDocumentConverter",
    "checksum",
    "chunk_document",
    "extract_pdf_document",
    "extract_native_text",
    "retrieval_text",
    "supports_ingestion_mime_type",
]

logger = logging.getLogger(__name__)

INGESTION_WAKE_CHANNEL = "ai_notes_ingestion_wake"


class SourceRevisionSupersededError(Exception):
    """The source changed while a worker was deriving its search artifacts."""


class IngestionCredentialError(RuntimeError):
    """A required user-owned ingestion credential is not configured."""


class IngestionService:
    """Owns job idempotency and atomic extraction/chunk persistence."""

    def __init__(
        self,
        *,
        embeddings: ChunkEmbeddingService | None = None,
        chunk_cards: ChunkCardService | None = None,
        document_converter: MarkdownDocumentConverter | None = None,
    ) -> None:
        self.embeddings = embeddings
        self.chunk_cards = chunk_cards
        self.document_converter = document_converter

    async def enqueue(
        self,
        session: AsyncSession,
        *,
        workspace_id: str,
        note_version_id: str | None,
        attachment_id: str | None,
        source_revision_id: str,
        mime_type: str,
        extractor_version: str | None = None,
        ocr_tier: str = "fast",
    ) -> ExtractionJob:
        if (note_version_id is None) == (attachment_id is None):
            raise ValueError("exactly_one_source_required")
        extractor_version = extractor_version or (
            llamaparse_extractor_version(ocr_tier)
            if mime_type in PDF_MIME_TYPES
            else NATIVE_EXTRACTOR_VERSION
        )
        source_key = (
            f"note-version:{note_version_id}" if note_version_id else f"attachment:{attachment_id}"
        )
        query = select(ExtractionJob).where(
            ExtractionJob.workspace_id == workspace_id,
            ExtractionJob.source_key == source_key,
            ExtractionJob.source_revision_id == source_revision_id,
            ExtractionJob.extractor_version == extractor_version,
        )
        existing = await session.scalar(query)
        if existing is not None:
            return existing
        job = ExtractionJob(
            workspace_id=workspace_id,
            note_version_id=note_version_id,
            attachment_id=attachment_id,
            source_key=source_key,
            source_revision_id=source_revision_id,
            mime_type=mime_type,
            extractor_version=extractor_version,
        )
        session.add(job)
        await session.flush()
        # PostgreSQL delivers NOTIFY only after the surrounding transaction
        # commits, so a worker never wakes for a job that was rolled back.
        if session.bind is not None and session.bind.dialect.name == "postgresql":
            await session.execute(select(func.pg_notify(INGESTION_WAKE_CHANNEL, str(job.id))))
        return job

    async def index_job(
        self,
        session: AsyncSession,
        *,
        job: ExtractionJob,
        raw: bytes | None,
        filename: str = "source",
        actor_email: str | None = None,
        chunk_cards: ChunkCardService | None = None,
        document_converter: MarkdownDocumentConverter | None = None,
    ) -> ContentExtraction:
        """Persist one completed revision atomically; lexical chunks appear together."""
        if job.status != "extracting":
            job.status, job.claimed_at, job.attempt_count = (
                "extracting",
                datetime.now(UTC),
                job.attempt_count + 1,
            )
        extraction = await self._find_resumable_extraction(session, job)
        chunks = (
            list(
                await session.scalars(
                    select(ContentChunk)
                    .where(ContentChunk.content_extraction_id == extraction.id)
                    .order_by(ContentChunk.ordinal)
                )
            )
            if extraction is not None
            else []
        )
        if extraction is None or not chunks:
            if raw is None:
                raise DocumentConversionUnavailableError("ingestion_checkpoint_missing")
            extraction, chunks = await self._create_extraction_and_chunks(
                session,
                job=job,
                raw=raw,
                filename=filename,
                document_converter=document_converter,
            )
            await session.commit()
        if self.embeddings:
            await self.embeddings.index(session, chunks=chunks)
        derived_knowledge = await self._uses_derived_knowledge(session, job=job)
        # App-created notes are mutable output artifacts. Imported supported
        # documents and attachments receive reusable retrieval cards.
        active_chunk_cards = chunk_cards or self.chunk_cards
        if derived_knowledge and active_chunk_cards:
            await active_chunk_cards.describe(session, chunks=chunks, document_title=filename)
        now = datetime.now(UTC)
        extraction.status, extraction.completed_at = "indexed", now
        job.status, job.completed_at, job.error_code = "indexed", now, None
        if actor_email:
            logger.info(
                "Document extraction indexed workspace_id=%s actor_email=%s job_id=%s",
                job.workspace_id,
                actor_email.strip().casefold(),
                job.id,
            )
        else:
            logger.info("Document extraction indexed scope=system operation_id=%s", job.id)
        return extraction

    async def get_resumable_checkpoint(
        self, session: AsyncSession, job: ExtractionJob
    ) -> ContentExtraction | None:
        return await self._find_resumable_extraction(session, job)

    async def requires_card_generation(
        self, session: AsyncSession, job: ExtractionJob
    ) -> bool:
        return await self._uses_derived_knowledge(session, job=job)

    async def discard_resumable_checkpoint(
        self, session: AsyncSession, job: ExtractionJob
    ) -> None:
        filters = [
            ContentExtraction.source_revision_id == job.source_revision_id,
            ContentExtraction.status != "indexed",
        ]
        if job.note_version_id:
            filters.append(ContentExtraction.note_version_id == job.note_version_id)
        elif job.attachment_id:
            filters.append(ContentExtraction.attachment_id == job.attachment_id)
        await session.execute(delete(ContentExtraction).where(*filters))

    async def _find_resumable_extraction(
        self, session: AsyncSession, job: ExtractionJob
    ) -> ContentExtraction | None:
        filters = [
            ContentExtraction.source_revision_id == job.source_revision_id,
            ContentExtraction.status != "indexed",
        ]
        if job.note_version_id:
            filters.append(ContentExtraction.note_version_id == job.note_version_id)
        elif job.attachment_id:
            filters.append(ContentExtraction.attachment_id == job.attachment_id)
        else:
            return None
        extraction = await session.scalar(
            select(ContentExtraction)
            .where(*filters)
            .order_by(ContentExtraction.created_at.desc(), ContentExtraction.id.desc())
            .limit(1)
        )
        if extraction is None:
            return None
        chunk_id = await session.scalar(
            select(ContentChunk.id)
            .where(ContentChunk.content_extraction_id == extraction.id)
            .limit(1)
        )
        return extraction if chunk_id is not None else None

    async def _create_extraction_and_chunks(
        self,
        session: AsyncSession,
        *,
        job: ExtractionJob,
        raw: bytes,
        filename: str,
        document_converter: MarkdownDocumentConverter | None,
    ) -> tuple[ContentExtraction, list[ContentChunk]]:
        try:
            if job.mime_type in TEXT_MIME_TYPES | {GOOGLE_DOCUMENT_MIME_TYPE}:
                document = extract_native_text(raw, mime_type=job.mime_type)
            elif job.mime_type in PDF_MIME_TYPES:
                converter = document_converter or self.document_converter
                if converter is None:
                    raise DocumentConversionUnavailableError("llamaparse_not_configured")
                document = await asyncio.to_thread(
                    extract_pdf_document,
                    raw,
                    mime_type=job.mime_type,
                    filename=filename,
                    converter=converter,
                    extractor_version=job.extractor_version,
                )
            else:
                raise DocumentConversionError("unsupported_mime_type")
        except UnicodeDecodeError:
            job.status, job.error_code, job.completed_at = (
                "failed_permanent",
                "invalid_text_encoding",
                datetime.now(UTC),
            )
            raise ValueError("invalid_text_encoding") from None
        except DocumentConversionUnavailableError as error:
            job.status, job.error_code, job.completed_at = (
                "failed_retryable",
                str(error),
                datetime.now(UTC),
            )
            raise
        except DocumentConversionRetryableError as error:
            job.status, job.error_code, job.completed_at = (
                "failed_retryable",
                str(error),
                datetime.now(UTC),
            )
            raise
        except DocumentConversionError as error:
            job.status, job.error_code, job.completed_at = (
                "failed_permanent",
                str(error),
                datetime.now(UTC),
            )
            raise
        except ValueError as error:
            job.status, job.error_code, job.completed_at = (
                "unsupported",
                str(error),
                datetime.now(UTC),
            )
            raise
        extraction = ContentExtraction(
            note_version_id=job.note_version_id,
            attachment_id=job.attachment_id,
            source_revision_id=job.source_revision_id,
            status="chunking",
            extracted_text=document.text,
            section_map=[
                {
                    "path": list(s.path),
                    "line_start": s.line_start,
                    "line_end": s.line_end,
                    "page_start": s.page_start,
                    "page_end": s.page_end,
                }
                for s in document.sections
            ],
            content_checksum=checksum(document.text),
            extractor_version=document.extractor_version,
            started_at=job.claimed_at,
        )
        session.add(extraction)
        await session.flush()
        chunks: list[ContentChunk] = []
        for ordinal, part in enumerate(chunk_document(document)):
            chunk = ContentChunk(
                workspace_id=job.workspace_id,
                content_extraction_id=extraction.id,
                ordinal=ordinal,
                text=part.text,
                section_path=list(part.path),
                page_start=part.page_start,
                page_end=part.page_end,
                line_start=part.line_start,
                line_end=part.line_end,
                character_start=part.character_start,
                character_end=part.character_end,
                content_checksum=checksum(part.text),
                search_text=part.text,
            )
            chunks.append(chunk)
            session.add(chunk)
        await session.flush()
        return extraction, chunks

    async def index_native_job(
        self, session: AsyncSession, *, job: ExtractionJob, raw: bytes
    ) -> ContentExtraction:
        """Compatibility entry point for callers that explicitly index native text."""
        if job.mime_type not in TEXT_MIME_TYPES | {GOOGLE_DOCUMENT_MIME_TYPE}:
            raise ValueError("unsupported_mime_type")
        return await self.index_job(session, job=job, raw=raw)

    async def requeue(self, session: AsyncSession, *, job: ExtractionJob) -> None:
        """Discard derived output for one source revision before re-indexing it."""
        await session.execute(
            delete(ContentExtraction).where(
                ContentExtraction.note_version_id == job.note_version_id,
                ContentExtraction.attachment_id == job.attachment_id,
                ContentExtraction.source_revision_id == job.source_revision_id,
            )
        )
        job.status = "pending"
        job.attempt_count = 0
        job.error_code = None
        job.available_at = datetime.now(UTC)
        job.claimed_at = None
        job.completed_at = None
        # Re-indexing an existing job must wake an idle PostgreSQL worker just
        # like creating a new job does. The notification is delivered only
        # after the caller commits the surrounding transaction.
        if session.bind is not None and session.bind.dialect.name == "postgresql":
            await session.execute(select(func.pg_notify(INGESTION_WAKE_CHANNEL, str(job.id))))

    @staticmethod
    async def _uses_derived_knowledge(session: AsyncSession, *, job: ExtractionJob) -> bool:
        """Keep app-created note artifacts out of generated knowledge structures."""
        if job.attachment_id:
            return True
        is_app_created = await session.scalar(
            select(Note.is_app_created)
            .join(NoteVersion, NoteVersion.note_id == Note.id)
            .where(NoteVersion.id == job.note_version_id)
        )
        return is_app_created is False
