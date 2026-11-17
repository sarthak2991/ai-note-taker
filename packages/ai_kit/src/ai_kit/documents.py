"""Provider-neutral document extraction and structure-aware chunking."""

import hashlib
import re
import unicodedata
from dataclasses import dataclass, replace
from io import BytesIO

TEXT_MIME_TYPES = {"text/markdown", "text/plain", "text/x-markdown"}
GOOGLE_DOCUMENT_MIME_TYPE = "application/vnd.google-apps.document"
NATIVE_EXTRACTOR_VERSION = "native-text-v1"
DOCLING_EXTRACTOR_VERSION = "docling-markdown-v1"
MAX_DOCUMENT_BYTES = 25 * 1024 * 1024
OCR_DOCUMENT_TIMEOUT_SECONDS = 120
OCR_BATCH_SIZE = 1
PDF_PAGE_RANGE_SIZE = 50
DOCLING_MIME_TYPES = {
    "application/pdf",
    "image/bmp",
    "image/jpeg",
    "image/png",
    "image/tiff",
    "image/webp",
}
CHUNK_TARGET_CHARACTERS = 1_280
CHUNK_OVERLAP_CHARACTERS = 160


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
    """Boundary around a binary-to-Markdown converter."""

    def convert(self, *, raw: bytes, filename: str, mime_type: str) -> str:
        raise NotImplementedError


class DoclingDocumentConverter(MarkdownDocumentConverter):
    """Lazy local Docling adapter with bounded, table-free OCR for PDFs and images."""

    _EXTENSIONS = {
        "application/pdf": ".pdf",
        "image/bmp": ".bmp",
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/tiff": ".tiff",
        "image/webp": ".webp",
    }

    def __init__(self, *, reuse_pipeline: bool = False) -> None:
        """Optionally reuse a pipeline when conversions are known to be sequential."""
        self._reuse_pipeline = reuse_pipeline
        self._pipeline = None

    @staticmethod
    def _build_converter():
        """Build the low-memory OCR configuration used by the ingestion worker."""
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        pdf_options = PdfPipelineOptions(
            do_ocr=True,
            do_table_structure=False,
            document_timeout=OCR_DOCUMENT_TIMEOUT_SECONDS,
            ocr_batch_size=OCR_BATCH_SIZE,
            layout_batch_size=OCR_BATCH_SIZE,
            queue_max_size=OCR_BATCH_SIZE,
        )
        return DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options)}
        )

    @staticmethod
    def _pdf_page_ranges(page_count: int) -> tuple[tuple[int, int], ...]:
        """Split a PDF into sequential bounded conversion ranges."""
        return tuple(
            (start, min(start + PDF_PAGE_RANGE_SIZE - 1, page_count))
            for start in range(1, page_count + 1, PDF_PAGE_RANGE_SIZE)
        )

    @staticmethod
    def _pdf_page_count(raw: bytes) -> int:
        try:
            import pypdfium2
        except ImportError as error:
            raise DocumentConversionUnavailableError("pdf_page_counter_unavailable") from error
        try:
            document = pypdfium2.PdfDocument(raw)
            try:
                return len(document)
            finally:
                document.close()
        except Exception as error:
            raise DocumentConversionRetryableError("pdf_page_count_failed") from error

    def _converter_for_conversion(self):
        if not self._reuse_pipeline:
            return self._build_converter()
        if self._pipeline is None:
            self._pipeline = self._build_converter()
        return self._pipeline

    def convert(self, *, raw: bytes, filename: str, mime_type: str) -> str:
        if mime_type not in DOCLING_MIME_TYPES:
            raise DocumentConversionError("unsupported_mime_type")
        if len(raw) > MAX_DOCUMENT_BYTES:
            raise DocumentConversionError("document_too_large")
        try:
            from docling.datamodel.base_models import DocumentStream
        except ImportError as error:
            raise DocumentConversionUnavailableError("docling_unavailable") from error
        name = filename.strip() or f"source{self._EXTENSIONS[mime_type]}"
        if "." not in name.rsplit("/", 1)[-1]:
            name = f"{name}{self._EXTENSIONS[mime_type]}"
        try:
            converter = self._converter_for_conversion()
            if mime_type == "application/pdf":
                markdown = "\n\n".join(
                    converter.convert(
                        DocumentStream(name=name, stream=BytesIO(raw)),
                        raises_on_error=True,
                        max_file_size=MAX_DOCUMENT_BYTES,
                        page_range=page_range,
                    )
                    .document.export_to_markdown()
                    .strip()
                    for page_range in self._pdf_page_ranges(self._pdf_page_count(raw))
                )
            else:
                markdown = converter.convert(
                    DocumentStream(name=name, stream=BytesIO(raw)),
                    raises_on_error=True,
                    max_file_size=MAX_DOCUMENT_BYTES,
                ).document.export_to_markdown()
        except Exception as error:
            raise DocumentConversionRetryableError("docling_conversion_failed") from error
        if not markdown.strip():
            raise DocumentConversionError("docling_empty_output")
        return markdown


def checksum(value: str | bytes) -> str:
    raw = value.encode("utf-8") if isinstance(value, str) else value
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def retrieval_text(section_path: tuple[str, ...], text: str) -> str:
    heading = " > ".join(part for part in section_path if part)
    return f"{heading}\n{text}" if heading else text


def normalize_text(raw: bytes) -> str:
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
        if match and mime_type in {
            "text/markdown",
            "text/x-markdown",
            GOOGLE_DOCUMENT_MIME_TYPE,
        }:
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


def chunk_document(
    document: ExtractedDocument,
    *,
    target_characters: int = CHUNK_TARGET_CHARACTERS,
    overlap_characters: int = CHUNK_OVERLAP_CHARACTERS,
) -> list[ExtractedSection]:
    if target_characters <= 0 or overlap_characters < 0 or overlap_characters >= target_characters:
        raise ValueError("invalid_chunk_dimensions")
    chunks: list[ExtractedSection] = []
    for section in document.sections:
        text = section.text
        if len(text) <= target_characters:
            chunks.append(section)
            continue
        start = 0
        while start < len(text):
            end = min(start + target_characters, len(text))
            if end < len(text):
                boundary = text.rfind("\n\n", start, end)
                if boundary > start + target_characters // 2:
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
            start = max(end - overlap_characters, start + 1)
    return chunks
