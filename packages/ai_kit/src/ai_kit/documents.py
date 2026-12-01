"""Provider-neutral document extraction and structure-aware chunking."""

import hashlib
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

TEXT_MIME_TYPES = {"text/markdown", "text/plain", "text/x-markdown"}
GOOGLE_DOCUMENT_MIME_TYPE = "application/vnd.google-apps.document"
NATIVE_EXTRACTOR_VERSION = "native-text-v1"
LLAMA_PARSE_EXTRACTOR_VERSION = "llamaparse-markdown-v1"
LLAMA_PARSE_TIERS = ("fast", "cost_effective", "agentic", "agentic_plus")
MAX_DOCUMENT_BYTES = 25 * 1024 * 1024
PDF_MIME_TYPES = {"application/pdf"}
CHUNK_TARGET_CHARACTERS = 1_280
CHUNK_OVERLAP_CHARACTERS = 160
_DOCUMENT_TAG_PATTERN = re.compile(r"</?(?:doc|document)\b[^>]*>", flags=re.IGNORECASE)


def llamaparse_extractor_version(tier: str) -> str:
    """Return the app policy identifier for a LlamaParse v2 Markdown extraction."""

    if tier not in LLAMA_PARSE_TIERS:
        raise ValueError(f"Unsupported LlamaParse tier: {tier}")
    return f"llamaparse-v2-markdown-v1:tier={tier}"


def llamaparse_tier_from_extractor_version(extractor_version: str) -> str:
    """Read a snapshotted tier, retaining compatibility with pre-tier jobs."""

    prefix = "llamaparse-v2-markdown-v1:tier="
    if extractor_version.startswith(prefix):
        tier = extractor_version.removeprefix(prefix)
        if tier in LLAMA_PARSE_TIERS:
            return tier
    return "fast"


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


class DocumentConversionAuthenticationError(DocumentConversionError):
    """The document provider rejected the configured credential."""


class DocumentConversionRetryableError(DocumentConversionError):
    """A transient converter or model failure that can be retried later."""


class MarkdownDocumentConverter:
    """Boundary around a binary-to-Markdown converter."""

    def convert(self, *, raw: bytes, filename: str, mime_type: str) -> str:
        raise NotImplementedError


class LlamaParseDocumentConverter(MarkdownDocumentConverter):
    """LlamaParse PDF-to-Markdown adapter."""

    _EXTENSIONS = {
        "application/pdf": ".pdf",
    }

    def __init__(
        self,
        *,
        api_key: str | None,
        language: str = "en",
        tier: str = "fast",
    ) -> None:
        if tier not in LLAMA_PARSE_TIERS:
            raise ValueError(f"Unsupported LlamaParse tier: {tier}")
        self._api_key = api_key
        self._language = language
        self._tier = tier
        self._parser = None

    @property
    def tier(self) -> str:
        return self._tier

    def _build_parser(self):
        """Build the LlamaParse v2 client lazily so API-only processes avoid its import."""
        if not self._api_key:
            raise DocumentConversionUnavailableError("llamaparse_not_configured")
        try:
            from llama_cloud import LlamaCloud
        except ImportError as error:
            raise DocumentConversionUnavailableError("llamaparse_unavailable") from error
        return LlamaCloud(
            api_key=self._api_key,
        )

    def _parser_for_conversion(self):
        if self._parser is None:
            self._parser = self._build_parser()
        return self._parser

    def convert(self, *, raw: bytes, filename: str, mime_type: str) -> str:
        if mime_type not in PDF_MIME_TYPES:
            raise DocumentConversionError("unsupported_mime_type")
        if len(raw) > MAX_DOCUMENT_BYTES:
            raise DocumentConversionError("document_too_large")
        name = filename.strip() or f"source{self._EXTENSIONS[mime_type]}"
        if "." not in name.rsplit("/", 1)[-1]:
            name = f"{name}{self._EXTENSIONS[mime_type]}"
        try:
            parser = self._parser_for_conversion()
            with tempfile.TemporaryDirectory(prefix="ai-notes-llamaparse-") as temporary_directory:
                source_path = Path(temporary_directory) / Path(name).name
                source_path.write_bytes(raw)
                result = parser.parsing.parse(
                    tier=self._tier,
                    version="latest",
                    upload_file=source_path,
                    expand=["markdown"],
                    verbose=False,
                )
                markdown = result.markdown_full or "\n\n".join(
                    page.markdown
                    for page in (result.markdown.pages if result.markdown else [])
                    if page.success
                )
        except DocumentConversionUnavailableError:
            raise
        except Exception as error:
            if _is_authentication_error(error):
                raise DocumentConversionAuthenticationError(
                    "llamaparse_authentication_failed"
                ) from error
            raise DocumentConversionRetryableError("llamaparse_conversion_failed") from error
        if not markdown.strip():
            raise DocumentConversionError("llamaparse_empty_output")
        return markdown


def _is_authentication_error(error: BaseException) -> bool:
    """Recognize provider auth failures without depending on one SDK exception type."""
    pending: list[BaseException | None] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        status_code = getattr(current, "status_code", None)
        response_status = getattr(getattr(current, "response", None), "status_code", None)
        if status_code in {401, 403} or response_status in {401, 403}:
            return True
        message = str(current).casefold()
        if "unauthorized" in message or "forbidden" in message or "invalid api key" in message:
            return True
        pending.extend((current.__cause__, current.__context__))
    return False


def checksum(value: str | bytes) -> str:
    raw = value.encode("utf-8") if isinstance(value, str) else value
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


def retrieval_text(section_path: tuple[str, ...], text: str) -> str:
    heading = " > ".join(part for part in section_path if part)
    return clean_extracted_text(f"{heading} {text}") if heading else text


def normalize_text(raw: bytes) -> str:
    text = raw.decode("utf-8-sig")
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = _DOCUMENT_TAG_PATTERN.sub("", text)
    return "\n".join(" ".join(line.split()) for line in text.split("\n")).strip()


def clean_extracted_text(text: str) -> str:
    """Remove conversion artifacts and collapse layout whitespace for retrieval input."""
    return " ".join(_DOCUMENT_TAG_PATTERN.sub("", text).split())


def extract_native_text(raw: bytes, *, mime_type: str) -> ExtractedDocument:
    if mime_type not in TEXT_MIME_TYPES and mime_type != GOOGLE_DOCUMENT_MIME_TYPE:
        raise ValueError("unsupported_mime_type")
    source_text = normalize_text(raw)
    text = clean_extracted_text(source_text)
    lines = source_text.splitlines() or [""]
    headings: list[str] = []
    sections: list[ExtractedSection] = []
    start_line = 1
    start_character = 0
    current: list[str] = []

    def finish(end_line: int, end_character: int) -> None:
        first_content = next((index for index, value in enumerate(current) if value.strip()), 0)
        leading = "\n".join(current[:first_content])
        body = clean_extracted_text("\n".join(current[first_content:]))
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
    finish(len(lines), len(source_text))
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
    extractor_version: str = LLAMA_PARSE_EXTRACTOR_VERSION,
) -> ExtractedDocument:
    if mime_type not in PDF_MIME_TYPES:
        raise DocumentConversionError("unsupported_mime_type")
    markdown = converter.convert(raw=raw, filename=filename, mime_type=mime_type)
    parsed = extract_native_text(markdown.encode("utf-8"), mime_type="text/markdown")
    return ExtractedDocument(
        extractor_name="llamaparse",
        extractor_version=extractor_version,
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
