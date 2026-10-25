"""Provider-neutral ingestion contracts for native text and Docling conversions."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import unicodedata
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from io import BytesIO

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import ContentChunk, ContentExtraction, ExtractionJob
from ai_notes.services.retrieval import ChunkEmbeddingService

logger = logging.getLogger(__name__)

TEXT_MIME_TYPES = {"text/markdown", "text/plain", "text/x-markdown"}
GOOGLE_DOCUMENT_MIME_TYPE = "application/vnd.google-apps.document"
NATIVE_EXTRACTOR_VERSION = "native-text-v1"
DOCLING_EXTRACTOR_VERSION = "docling-markdown-v1"
DOCLING_MIME_TYPES = {
    "application/pdf",
    "image/bmp",
    "image/jpeg",
    "image/png",
    "image/tiff",
    "image/webp",
}
CHUNK_TARGET_CHARACTERS = 1_280  # approximately 320 English tokens
CHUNK_OVERLAP_CHARACTERS = 160  # approximately 40 English tokens


@dataclass(frozen=True)
class ExtractedSection:
    path: tuple[str, ...]
    text: str
    line_start: int
    line_end: int
    character_start: int
    character_end: int
    page_start: int | None = None
    page_end: int | None = None


@dataclass(frozen=True)
class ExtractedDocument:
    extractor_name: str
    extractor_version: str
    text: str
    sections: tuple[ExtractedSection, ...]


class DocumentConversionError(ValueError):
    """A source could not be converted without exposing its contents."""


class DocumentConversionUnavailableError(DocumentConversionError):
    """Docling is not installed or cannot be initialized in this environment."""


class DocumentConversionRetryableError(DocumentConversionError):
    """A transient converter or model failure that can be retried later."""


class MarkdownDocumentConverter:
    """Small boundary around a local binary-to-Markdown converter."""

    def convert(self, *, raw: bytes, filename: str, mime_type: str) -> str:
        raise NotImplementedError


class DoclingDocumentConverter(MarkdownDocumentConverter):
    """Lazy local Docling adapter for PDFs and images.

    Imports stay inside the adapter so text-only deployments do not need Docling
    or its model dependencies installed.
    """

    _EXTENSIONS = {
        "application/pdf": ".pdf",
        "image/bmp": ".bmp",
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/tiff": ".tiff",
        "image/webp": ".webp",
    }

    def convert(self, *, raw: bytes, filename: str, mime_type: str) -> str:
        if mime_type not in DOCLING_MIME_TYPES:
            raise DocumentConversionError("unsupported_mime_type")
        try:
            from docling.datamodel.base_models import DocumentStream
            from docling.document_converter import DocumentConverter
        except ImportError as error:
            raise DocumentConversionUnavailableError("docling_unavailable") from error
        name = filename.strip() or f"source{self._EXTENSIONS[mime_type]}"
        if "." not in name.rsplit("/", 1)[-1]:
            name = f"{name}{self._EXTENSIONS[mime_type]}"
        try:
            result = DocumentConverter().convert(
                DocumentStream(name=name, stream=BytesIO(raw)), raises_on_error=True
            )
            markdown = result.document.export_to_markdown()
        except Exception as error:
            raise DocumentConversionRetryableError("docling_conversion_failed") from error
        if not markdown.strip():
            raise DocumentConversionError("docling_empty_output")
        return markdown


def checksum(value: str | bytes) -> str:
    raw = value.encode("utf-8") if isinstance(value, str) else value
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def retrieval_text(section_path: tuple[str, ...], text: str) -> str:
    """Keep citation text intact while adding heading context for retrieval."""
    heading = " > ".join(part for part in section_path if part)
    return f"{heading}\n{text}" if heading else text


def normalize_text(raw: bytes) -> str:
    """Decode only UTF-8 text and canonicalize line endings without logging content."""
    text = raw.decode("utf-8-sig")
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def extract_native_text(raw: bytes, *, mime_type: str) -> ExtractedDocument:
    if mime_type not in TEXT_MIME_TYPES and mime_type != GOOGLE_DOCUMENT_MIME_TYPE:
        raise ValueError("unsupported_mime_type")
    text = normalize_text(raw)
    lines = text.splitlines() or [""]
    headings: list[str] = []
    sections: list[ExtractedSection] = []
    start_line = 1
    start_character = 0
    current: list[str] = []

    def finish(end_line: int, end_character: int) -> None:
        first_content = next((index for index, value in enumerate(current) if value.strip()), 0)
        leading = "\n".join(current[:first_content])
        body = "\n".join(current[first_content:]).strip()
        if body:
            sections.append(
                ExtractedSection(
                    tuple(headings),
                    body,
                    start_line + first_content,
                    end_line,
                    start_character + len(leading) + (1 if leading else 0),
                    end_character,
                )
            )

    offset = 0
    for number, line in enumerate(lines, start=1):
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match and mime_type in {"text/markdown", "text/x-markdown", GOOGLE_DOCUMENT_MIME_TYPE}:
            finish(number - 1, offset)
            level = len(match.group(1))
            headings[level - 1 :] = [match.group(2).strip()]
            current = []
            start_line, start_character = number + 1, offset + len(line) + 1
        else:
            current.append(line)
        offset += len(line) + 1
    finish(len(lines), len(text))
    if not sections and text:
        sections.append(ExtractedSection((), text, 1, len(lines), 0, len(text)))
    return ExtractedDocument("native-text", NATIVE_EXTRACTOR_VERSION, text, tuple(sections))


def supports_ingestion_mime_type(mime_type: str) -> bool:
    return mime_type in TEXT_MIME_TYPES | {GOOGLE_DOCUMENT_MIME_TYPE} | DOCLING_MIME_TYPES


def extract_docling_document(
    raw: bytes,
    *,
    mime_type: str,
    filename: str,
    converter: MarkdownDocumentConverter,
) -> ExtractedDocument:
    """Convert a PDF or image to Markdown and reuse the native Markdown parser.

    Docling's Markdown export is the derived representation kept by the app;
    original files always remain canonical in Drive. Image sources have a single
    page locator. PDF page-level provenance needs Docling item mapping and is
    intentionally left unset rather than inferred from rendered Markdown.
    """
    if mime_type not in DOCLING_MIME_TYPES:
        raise DocumentConversionError("unsupported_mime_type")
    markdown = converter.convert(raw=raw, filename=filename, mime_type=mime_type)
    parsed = extract_native_text(markdown.encode("utf-8"), mime_type="text/markdown")
    sections = parsed.sections
    if mime_type.startswith("image/"):
        sections = tuple(replace(section, page_start=1, page_end=1) for section in sections)
    return ExtractedDocument(
        extractor_name="docling",
        extractor_version=DOCLING_EXTRACTOR_VERSION,
        text=parsed.text,
        sections=sections,
    )


def chunk_document(document: ExtractedDocument) -> list[ExtractedSection]:
    chunks: list[ExtractedSection] = []
    for section in document.sections:
        text = section.text
        if len(text) <= CHUNK_TARGET_CHARACTERS:
            chunks.append(section)
            continue
        start = 0
        while start < len(text):
            end = min(start + CHUNK_TARGET_CHARACTERS, len(text))
            if end < len(text):
                boundary = text.rfind("\n\n", start, end)
                if boundary > start + CHUNK_TARGET_CHARACTERS // 2:
                    end = boundary
            part = text[start:end].strip()
            if part:
                before = text[:start]
                chunks.append(
                    ExtractedSection(
                        section.path,
                        part,
                        section.line_start + before.count("\n"),
                        section.line_start + text[:end].count("\n"),
                        section.character_start + start,
                        section.character_start + end,
                        section.page_start,
                        section.page_end,
                    )
                )
            if end == len(text):
                break
            start = max(end - CHUNK_OVERLAP_CHARACTERS, start + 1)
    return chunks


class IngestionService:
    """Owns job idempotency and atomic extraction/chunk persistence."""

    def __init__(
        self,
        *,
        embeddings: ChunkEmbeddingService | None = None,
        document_converter: MarkdownDocumentConverter | None = None,
    ) -> None:
        self.embeddings = embeddings
        self.document_converter = document_converter or DoclingDocumentConverter()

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
    ) -> ExtractionJob:
        if (note_version_id is None) == (attachment_id is None):
            raise ValueError("exactly_one_source_required")
        extractor_version = extractor_version or (
            DOCLING_EXTRACTOR_VERSION
            if mime_type in DOCLING_MIME_TYPES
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
        return job

    async def index_job(
        self,
        session: AsyncSession,
        *,
        job: ExtractionJob,
        raw: bytes,
        filename: str = "source",
    ) -> ContentExtraction:
        """Persist one completed revision atomically; lexical chunks appear together."""
        job.status, job.claimed_at, job.attempt_count = (
            "extracting",
            datetime.now(UTC),
            job.attempt_count + 1,
        )
        try:
            if job.mime_type in TEXT_MIME_TYPES | {GOOGLE_DOCUMENT_MIME_TYPE}:
                document = extract_native_text(raw, mime_type=job.mime_type)
            elif job.mime_type in DOCLING_MIME_TYPES:
                document = await asyncio.to_thread(
                    extract_docling_document,
                    raw,
                    mime_type=job.mime_type,
                    filename=filename,
                    converter=self.document_converter,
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
                content_checksum=checksum(retrieval_text(part.path, part.text)),
                search_text=retrieval_text(part.path, part.text),
            )
            chunks.append(chunk)
            session.add(
                chunk
            )
        await session.flush()
        if self.embeddings:
            await self.embeddings.index(session, chunks=chunks)
        now = datetime.now(UTC)
        extraction.status, extraction.completed_at = "indexed", now
        job.status, job.completed_at, job.error_code = "indexed", now, None
        logger.info(
            "Document extraction indexed workspace_id=%s job_id=%s", job.workspace_id, job.id
        )
        return extraction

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
        job.error_code = None
        job.claimed_at = None
        job.completed_at = None
