"""Provider-neutral document extraction and structure-aware chunking."""

import hashlib
import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

TEXT_MIME_TYPES = {"text/markdown", "text/plain", "text/x-markdown"}
GOOGLE_DOCUMENT_MIME_TYPE = "application/vnd.google-apps.document"
NATIVE_EXTRACTOR_VERSION = "native-text-v1"
PADDLE_OCR_EXTRACTOR_VERSION = "paddleocr-vl-1.6-markdown-v1"
MAX_DOCUMENT_BYTES = 25 * 1024 * 1024
PDF_MIME_TYPES = {"application/pdf"}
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
    """The configured document converter cannot be initialized."""


class DocumentConversionRetryableError(DocumentConversionError):
    """A transient converter or model failure that can be retried later."""


class MarkdownDocumentConverter:
    """Boundary around a binary-to-Markdown converter."""

    def convert(self, *, raw: bytes, filename: str, mime_type: str) -> str:
        raise NotImplementedError


class PaddleOcrDocumentConverter(MarkdownDocumentConverter):
    """PaddleOCR-VL PDF adapter using a separate llama.cpp VLM endpoint."""

    _EXTENSIONS = {
        "application/pdf": ".pdf",
    }

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        cache_dir: str = ".local/models/paddleocr",
        reuse_pipeline: bool = False,
    ) -> None:
        """Configure the PaddleOCR client and its separate llama.cpp VLM server."""
        self._base_url = base_url.rstrip("/")
        self._model = model.strip()
        self._cache_dir = cache_dir
        self._reuse_pipeline = reuse_pipeline
        self._pipeline = None

    def _build_pipeline(self):
        """Build a CPU layout client that delegates VLM inference to llama.cpp."""
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", self._cache_dir)
        try:
            from paddleocr import PaddleOCRVL
        except ImportError as error:
            raise DocumentConversionUnavailableError("paddleocr_unavailable") from error
        if not self._base_url or not self._model:
            raise DocumentConversionUnavailableError("paddleocr_llama_server_not_configured")
        return PaddleOCRVL(
            pipeline_version="v1.6",
            device="cpu",
            vl_rec_backend="llama-cpp-server",
            vl_rec_server_url=self._base_url,
            vl_rec_api_model_name=self._model,
            vl_rec_max_concurrency=1,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_chart_recognition=False,
            use_seal_recognition=False,
            use_ocr_for_image_block=False,
        )

    def _pipeline_for_conversion(self):
        if not self._reuse_pipeline:
            return self._build_pipeline()
        if self._pipeline is None:
            self._pipeline = self._build_pipeline()
        return self._pipeline

    def convert(self, *, raw: bytes, filename: str, mime_type: str) -> str:
        if mime_type not in PDF_MIME_TYPES:
            raise DocumentConversionError("unsupported_mime_type")
        if len(raw) > MAX_DOCUMENT_BYTES:
            raise DocumentConversionError("document_too_large")
        name = filename.strip() or f"source{self._EXTENSIONS[mime_type]}"
        if "." not in name.rsplit("/", 1)[-1]:
            name = f"{name}{self._EXTENSIONS[mime_type]}"
        try:
            pipeline = self._pipeline_for_conversion()
            with tempfile.TemporaryDirectory(prefix="ai-notes-paddle-") as temporary_directory:
                source_path = Path(temporary_directory) / Path(name).name
                output_directory = Path(temporary_directory) / "markdown"
                output_directory.mkdir()
                source_path.write_bytes(raw)
                pages = list(pipeline.predict(input=str(source_path)))
                results = pipeline.restructure_pages(
                    pages,
                    merge_tables=False,
                    relevel_titles=True,
                    concatenate_pages=True,
                )
                for result in results:
                    result.save_to_markdown(save_path=output_directory, pretty=False)
                markdown_parts = []
                for path in sorted(output_directory.glob("*.md")):
                    rendered = path.read_text(encoding="utf-8").strip()
                    if rendered:
                        markdown_parts.append(rendered)
                markdown = "\n\n".join(markdown_parts)
        except DocumentConversionUnavailableError:
            raise
        except Exception as error:
            raise DocumentConversionRetryableError("paddleocr_conversion_failed") from error
        if not markdown.strip():
            raise DocumentConversionError("paddleocr_empty_output")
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
    return mime_type in TEXT_MIME_TYPES | {GOOGLE_DOCUMENT_MIME_TYPE} | PDF_MIME_TYPES


def extract_pdf_document(
    raw: bytes,
    *,
    mime_type: str,
    filename: str,
    converter: MarkdownDocumentConverter,
) -> ExtractedDocument:
    if mime_type not in PDF_MIME_TYPES:
        raise DocumentConversionError("unsupported_mime_type")
    markdown = converter.convert(raw=raw, filename=filename, mime_type=mime_type)
    parsed = extract_native_text(markdown.encode("utf-8"), mime_type="text/markdown")
    return ExtractedDocument(
        extractor_name="paddleocr-vl",
        extractor_version=PADDLE_OCR_EXTRACTOR_VERSION,
        text=parsed.text,
        sections=parsed.sections,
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
