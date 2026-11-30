"""Local-only harness for the production ingestion and note-creation algorithm."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import html
import json
import logging
import math
import mimetypes
import re
import tempfile
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ai_kit.documents import (
    GOOGLE_DOCUMENT_MIME_TYPE,
    LLAMA_PARSE_EXTRACTOR_VERSION,
    PDF_MIME_TYPES,
    TEXT_MIME_TYPES,
    ExtractedDocument,
    ExtractedSection,
    LlamaParseDocumentConverter,
    MarkdownDocumentConverter,
    chunk_document,
    extract_native_text,
    extract_pdf_document,
    retrieval_text,
)
from ai_kit.embeddings import EmbeddingEncoder, SentenceTransformerEmbeddingEncoder
from pydantic import ValidationError
from sklearn.cluster import AgglomerativeClustering, HDBSCAN
from sklearn.preprocessing import normalize

from ai_notes.core.config import Settings
from ai_notes.core.logging import configure_logging
from ai_notes.integrations.generative_ai import (
    BestFitGenerativeAiProvider,
    GeneratedProposal,
    GeneratedResult,
    GenerativeAiProvider,
    GroundingSource,
)
from ai_notes.integrations.groq_chunk_cards import ChunkCardQuotaError, GroqChunkCardProvider
from ai_notes.integrations.langchain_models import LangChainModelConfig
from ai_notes.integrations.langchain_provider import LangChainGenerativeAiProvider
from ai_notes.services.assistant import AssistantService
from ai_notes.services.assistant_routes import AssistantRoute
from ai_notes.services.chunk_cards import (
    ChunkCardProvider,
    ChunkReranker,
    CrossEncoderChunkReranker,
    _bm25_scores,
    describe_chunk_cards,
)
from ai_notes.services.retrieval import rank_local_hybrid_candidates
from ai_notes.services.sequential_chunk_cards import SequentialChunkCardProvider

KNOWLEDGE_BASE_FORMAT_VERSION = 4
OCR_CACHE_FORMAT_VERSION = 1
GROQ_CARD_CACHE_FORMAT_VERSION = 3
LOCAL_CLUSTER_ALGORITHMS = ("production", "agglomerative", "hdbscan")
logger = logging.getLogger(__name__)


@dataclass
class LocalChunk:
    id: str
    source_path: str
    source_name: str
    source_revision: str
    ordinal: int
    text: str
    section_path: tuple[str, ...]
    line_start: int | None
    line_end: int | None
    page_start: int | None
    page_end: int | None
    vector: list[float]
    description: str
    importance: str
    coverage_roles: tuple[str, ...]
    topics: tuple[str, ...] = ()
    has_equation: bool = False
    has_table: bool = False
    # Keep local indexes aligned with production ChunkCard metadata. Empty
    # values remain supported for hand-built chunks in older tests/indexes.
    document_title: str = ""
    section_topic: str = ""


@dataclass(frozen=True)
class LocalStageTiming:
    """Elapsed time for one local ingestion stage, without source content."""

    source_path: str
    stage: str
    seconds: float


@dataclass(frozen=True)
class LocalCluster:
    """In-memory equivalent of one revision-scoped production chunk cluster."""

    id: str
    source_revision: str
    label: str
    centroid: tuple[float, ...]
    chunk_ids: tuple[str, ...]


@dataclass
class LocalCachedChunkCardProvider:
    """Cache successful Groq cards individually and retry failed calls until stopped."""

    provider: ChunkCardProvider
    cache_dir: Path | None

    @property
    def provider_name(self) -> str:
        return getattr(self.provider, "provider_name", "unknown")

    @property
    def model(self) -> str:
        return self.provider.model

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(getattr(self.provider, "models", (self.provider.model,)))

    @property
    def target_input_tokens(self) -> int | None:
        return getattr(self.provider, "target_input_tokens", None)

    @property
    def output_tokens_per_chunk(self) -> int:
        return int(getattr(self.provider, "output_tokens_per_chunk", 120))

    @property
    def tokens_per_minute(self) -> int | None:
        value = getattr(self.provider, "tokens_per_minute", None)
        return value if isinstance(value, int) else None

    @property
    def requests_per_minute(self) -> int | None:
        value = getattr(self.provider, "requests_per_minute", None)
        return value if isinstance(value, int) else None

    @property
    def requests_per_day(self) -> int | None:
        value = getattr(self.provider, "requests_per_day", None)
        return value if isinstance(value, int) else None

    def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool:
        accepts = getattr(self.provider, "can_accept", lambda **_: True)
        return accepts(estimated_input_tokens=estimated_input_tokens, chunk_count=chunk_count)

    async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        cached_cards: list[dict[str, object]] = []
        missing_chunks: list[dict[str, object]] = []
        for chunk in chunks:
            cache_key = _groq_card_cache_key(
                provider_name=self.provider_name,
                models=self.models,
                chunk=chunk,
            )
            cached = (
                _load_groq_card_cache(self.cache_dir / f"{cache_key}.json", cache_key, chunk)
                if self.cache_dir is not None
                else None
            )
            if cached is None:
                missing_chunks.append(chunk)
            else:
                cached_cards.append(cached)
        if cached_cards:
            logger.info(
                "Local Groq card cache hit scope=system operation_id=local_lab card_count=%s",
                len(cached_cards),
            )
        if not missing_chunks:
            return cached_cards
        cards = await self._describe_missing_chunks(missing_chunks)
        cards_by_id = {str(card.get("chunk_id")): card for card in cards}
        for chunk in missing_chunks:
            card = cards_by_id[str(chunk["chunk_id"])]
            cache_key = _groq_card_cache_key(
                provider_name=self.provider_name,
                models=self.models,
                chunk=chunk,
            )
            if self.cache_dir is not None:
                _write_groq_card_cache(self.cache_dir / f"{cache_key}.json", cache_key, chunk, card)
        if self.cache_dir is not None:
            logger.info(
                "Local Groq card cache saved scope=system operation_id=local_lab card_count=%s",
                len(missing_chunks),
            )
        cards_by_id.update({str(card["chunk_id"]): card for card in cached_cards})
        return [cards_by_id[str(chunk["chunk_id"])] for chunk in chunks]

    async def _describe_missing_chunks(
        self, chunks: list[dict[str, object]]
    ) -> list[dict[str, object]]:
        attempt = 0
        while True:
            try:
                cards = await self.provider.describe_chunks(chunks=chunks)
                card_ids = {str(card.get("chunk_id")) for card in cards}
                if any(str(chunk["chunk_id"]) not in card_ids for chunk in chunks):
                    raise RuntimeError("groq_chunk_card_missing_response")
                return cards
            except Exception as error:
                delay = _groq_retry_delay(error, attempt)
                logger.warning(
                    "Local Groq card retry scope=system operation_id=local_lab "
                    "retry_after_seconds=%s error_type=%s",
                    delay,
                    type(error).__name__,
                )
                await asyncio.sleep(delay)
                attempt += 1


@dataclass
class LocalPersistedQuotaProvider:
    """Persist conservative per-provider quota reservations across local-lab runs."""

    provider: ChunkCardProvider
    state_path: Path

    @property
    def before_request(self) -> Any:
        return getattr(self.provider, "before_request", None)

    @before_request.setter
    def before_request(self, callback: Any) -> None:
        self.provider.before_request = callback  # type: ignore[attr-defined]

    @property
    def provider_name(self) -> str:
        return getattr(self.provider, "provider_name", "unknown")

    @property
    def model(self) -> str:
        return self.provider.model

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(getattr(self.provider, "models", (self.provider.model,)))

    @property
    def target_input_tokens(self) -> int | None:
        return getattr(self.provider, "target_input_tokens", None)

    @property
    def output_tokens_per_chunk(self) -> int:
        return int(getattr(self.provider, "output_tokens_per_chunk", 120))

    @property
    def tokens_per_minute(self) -> int | None:
        value = getattr(self.provider, "tokens_per_minute", None)
        return value if isinstance(value, int) else None

    @property
    def requests_per_minute(self) -> int | None:
        value = getattr(self.provider, "requests_per_minute", None)
        return value if isinstance(value, int) else None

    @property
    def requests_per_day(self) -> int | None:
        value = getattr(self.provider, "requests_per_day", None)
        return value if isinstance(value, int) else None

    def estimate_input_tokens(self, *, chunks: list[dict[str, object]]) -> int:
        return self.provider.estimate_input_tokens(chunks=chunks)

    def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool:
        record = self._record()
        now = datetime.now(UTC)
        minute_started = datetime.fromisoformat(record["minute_started"])
        if now - minute_started >= timedelta(minutes=1):
            record["minute_started"], record["minute_tokens"], record["minute_requests"] = (
                now.isoformat(),
                0,
                0,
            )
        if now.date().isoformat() != record["day"]:
            record["day"], record["day_requests"] = now.date().isoformat(), 0
        reserved = estimated_input_tokens + chunk_count * int(
            getattr(self.provider, "output_tokens_per_chunk", 120)
        )
        target = int(getattr(self.provider, "target_input_tokens", 45_000) or 45_000)
        available = int(getattr(self.provider, "tokens_per_minute", 0)) - int(
            record["minute_tokens"]
        )
        allowed = (
            now >= datetime.fromisoformat(record["unavailable_until"])
            and reserved <= target
            and reserved <= available
            and int(record["minute_requests"])
            < int(getattr(self.provider, "requests_per_minute", 0))
            and int(record["day_requests"]) < int(getattr(self.provider, "requests_per_day", 0))
        )
        self._save(record)
        return allowed

    async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        estimate = self.estimate_input_tokens(chunks=chunks)
        if not self.can_accept(estimated_input_tokens=estimate, chunk_count=len(chunks)):
            raise ChunkCardQuotaError(60)
        try:
            cards = await self.provider.describe_chunks(chunks=chunks)
        except ChunkCardQuotaError as error:
            self._block(error.retry_after_seconds)
            raise
        except RuntimeError:
            self._block(60)
            raise
        record = self._record()
        record["minute_tokens"] = int(record["minute_tokens"]) + estimate + len(chunks) * int(
            getattr(self.provider, "output_tokens_per_chunk", 120)
        )
        record["minute_requests"] = int(record["minute_requests"]) + 1
        record["day_requests"] = int(record["day_requests"]) + 1
        self._save(record)
        return cards

    def _record(self) -> dict[str, object]:
        now = datetime.now(UTC)
        key = f"{self.provider_name}:{self.model}"
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            state = {"providers": {}}
        providers = state.setdefault("providers", {})
        record = providers.setdefault(
            key,
            {
                "minute_started": now.isoformat(), "minute_tokens": 0, "minute_requests": 0,
                "day": now.date().isoformat(), "day_requests": 0,
                "unavailable_until": now.isoformat(),
            },
        )
        self._state, self._key = state, key
        return record

    def _save(self, record: dict[str, object]) -> None:
        self._state["providers"][self._key] = record
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self._state, indent=2), encoding="utf-8")

    def _block(self, seconds: int) -> None:
        record = self._record()
        record["unavailable_until"] = (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat()
        self._save(record)


@dataclass
class LocalRetryingGenerativeAiProvider:
    """Retry local Groq proposal calls indefinitely until the operator stops the lab."""

    provider: GenerativeAiProvider

    @property
    def provider_name(self) -> str:
        return self.provider.provider_name

    @property
    def model(self) -> str:
        return self.provider.model

    async def generate(self, **kwargs: Any) -> GeneratedResult:
        attempt = 0
        while True:
            try:
                return await self.provider.generate(**kwargs)
            except Exception as error:
                delay = _groq_retry_delay(error, attempt)
                logger.warning(
                    "Local Groq proposal retry scope=system operation_id=local_lab "
                    "provider=%s model=%s retry_after_seconds=%s error_type=%s cause_type=%s",
                    self.provider_name,
                    self.model,
                    delay,
                    type(error).__name__,
                    type(error.__cause__ or error).__name__,
                )
                await asyncio.sleep(delay)
                attempt += 1


class LocalLlmApprovalRequired(RuntimeError):
    """Raised when an operator declines a local-lab LLM request."""


@dataclass
class LocalApprovedChunkCardProvider:
    """Persist each outgoing card request and require an explicit operator approval."""

    provider: ChunkCardProvider
    approval_file: Path

    def __post_init__(self) -> None:
        if hasattr(self.provider, "before_request"):
            self.provider.before_request = self._approve_http_request  # type: ignore[attr-defined]

    @property
    def provider_name(self) -> str:
        return getattr(self.provider, "provider_name", "unknown")

    @property
    def model(self) -> str:
        return self.provider.model

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(getattr(self.provider, "models", (self.provider.model,)))

    def estimate_input_tokens(self, *, chunks: list[dict[str, object]]) -> int:
        return self.provider.estimate_input_tokens(chunks=chunks)

    def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool:
        accepted = self.provider.can_accept(
            estimated_input_tokens=estimated_input_tokens, chunk_count=chunk_count
        )
        _append_chunk_card_packing_event(
            approval_file=self.approval_file,
            provider=self.provider,
            provider_name=self.provider_name,
            model=self.model,
            estimated_input_tokens=estimated_input_tokens,
            chunk_count=chunk_count,
            accepted=accepted,
        )
        return accepted

    async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        try:
            if hasattr(self.provider, "before_request"):
                cards = await self.provider.describe_chunks(chunks=chunks)
            else:
                _append_llm_request_packing_event(
                    approval_file=self.approval_file,
                    provider=self.provider,
                    provider_name=self.provider_name,
                    model=self.model,
                    operation="chunk_cards",
                    request={"chunks": chunks},
                    chunk_count=len(chunks),
                )
                await _approve_llm_request(
                    approval_file=self.approval_file,
                    provider_name=self.provider_name,
                    model=self.model,
                    operation="chunk_cards",
                    request={"chunks": chunks},
                )
                cards = await self.provider.describe_chunks(chunks=chunks)
        except Exception as error:
            _write_llm_response(
                response_file=_response_file_for(self.approval_file),
                provider_name=self.provider_name,
                model=self.model,
                operation="chunk_cards",
                response=_latest_provider_response(self.provider),
                attempts=_provider_response_attempts(self.provider),
                error=error,
            )
            raise
        _write_llm_response(
            response_file=_response_file_for(self.approval_file),
            provider_name=self.provider_name,
            model=self.model,
            operation="chunk_cards",
            response=_latest_provider_response(self.provider),
            attempts=_provider_response_attempts(self.provider),
        )
        return cards

    async def _approve_http_request(self, payload: dict[str, Any]) -> None:
        _append_llm_request_packing_event(
            approval_file=self.approval_file,
            provider=self.provider,
            provider_name=self.provider_name,
            model=str(payload.get("model", self.model)),
            operation="chunk_cards",
            request=payload,
            chunk_count=None,
        )
        await _approve_llm_request(
            approval_file=self.approval_file,
            provider_name=self.provider_name,
            model=self.model,
            operation="chunk_cards",
            request=payload,
        )


@dataclass
class LocalApprovedGenerativeAiProvider:
    """Persist each outgoing proposal request and require explicit approval."""

    provider: GenerativeAiProvider
    approval_file: Path
    api_keys: dict[str, str] = field(default_factory=dict, repr=False)
    _pending_chunk_count: int | None = field(default=None, init=False, repr=False)
    _pending_operation: str = field(default="assistant", init=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.provider, BestFitGenerativeAiProvider):
            self.provider.set_attempt_observer(self._record_provider_attempt)
            for candidate in self.provider.providers:
                if isinstance(candidate, LangChainGenerativeAiProvider):
                    candidate.capture_raw_response = True
        if hasattr(self.provider, "before_request"):
            self.provider.before_request = self._approve_http_request  # type: ignore[attr-defined]

    @property
    def provider_name(self) -> str:
        return self.provider.provider_name

    @property
    def model(self) -> str:
        return self.provider.model

    async def generate(self, **kwargs: Any) -> GeneratedResult:
        chunk_count = _chunk_count(kwargs.get("sources"))
        self._pending_chunk_count = chunk_count or None
        route = kwargs.get("route")
        self._pending_operation = str(getattr(route, "value", route or "assistant"))
        # Preserve the approval artifact's content-only boundary. Credentials are
        # added only to the in-memory dispatch arguments after the operator has
        # approved the request.
        request_kwargs = {
            **kwargs,
            "api_keys": {**self.api_keys, **(kwargs.get("api_keys") or {})},
        }
        try:
            if hasattr(self.provider, "before_request"):
                result = await self.provider.generate(**request_kwargs)
            else:
                _append_llm_request_packing_event(
                    approval_file=self.approval_file,
                    provider=self.provider,
                    provider_name=self.provider_name,
                    model=self.model,
                    operation=self._pending_operation,
                    request=kwargs,
                    chunk_count=self._pending_chunk_count,
                )
                await _approve_llm_request(
                    approval_file=self.approval_file,
                    provider_name=self.provider_name,
                    model=self.model,
                    operation=self._pending_operation,
                    request=kwargs,
                    chunk_count=chunk_count or None,
                )
                result = await self.provider.generate(**request_kwargs)
        except Exception as error:
            _write_llm_response(
                response_file=_response_file_for(self.approval_file),
                provider_name=self.provider_name,
                model=self.model,
                operation=self._pending_operation,
                response=_latest_provider_response(self.provider),
                attempts=_provider_response_attempts(self.provider),
                error=error,
            )
            self._pending_chunk_count = None
            self._pending_operation = "assistant"
            raise
        _write_llm_response(
            response_file=_response_file_for(self.approval_file),
            provider_name=self.provider_name,
            model=self.model,
            operation=self._pending_operation,
            response=_latest_provider_response(self.provider),
            attempts=_provider_response_attempts(self.provider),
        )
        self._pending_chunk_count = None
        self._pending_operation = "assistant"
        return result

    async def _approve_http_request(self, payload: dict[str, Any]) -> None:
        provider = getattr(self.provider, "last_provider", None) or self.provider
        _append_llm_request_packing_event(
            approval_file=self.approval_file,
            provider=provider,
            provider_name=str(getattr(provider, "provider_name", self.provider_name)),
            model=str(payload.get("model", getattr(provider, "model", self.model))),
            operation=self._pending_operation,
            request=payload,
            chunk_count=self._pending_chunk_count,
        )
        await _approve_llm_request(
            approval_file=self.approval_file,
            provider_name=self.provider_name,
            model=str(payload.get("model", self.model)),
            operation=self._pending_operation,
            request=payload,
            chunk_count=self._pending_chunk_count,
        )

    def _record_provider_attempt(self, attempt: dict[str, Any]) -> None:
        """Persist a raw reply before best-fit can ask to approve its fallback."""
        validation = attempt.get("validation")
        _write_llm_response(
            response_file=_response_file_for(self.approval_file),
            provider_name=str(attempt.get("provider", self.provider_name)),
            model=str(attempt.get("model", self.model)),
            operation=self._pending_operation,
            response=attempt.get("response") if isinstance(attempt.get("response"), dict) else None,
            attempts=_provider_response_attempts(self.provider),
            validation=validation if isinstance(validation, dict) else None,
        )


def _response_file_for(approval_file: Path) -> Path:
    return approval_file.with_name("llm_api_response.json")


def _append_llm_transcript_event(directory: Path, event: str, payload: dict[str, Any]) -> None:
    """Append each local request/response immediately without logging credentials."""
    transcript = directory / "llm_api_transcript.jsonl"
    with transcript.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"event": event, **payload}, ensure_ascii=False) + "\n")


def _append_chunk_card_packing_event(
    *,
    approval_file: Path,
    provider: object,
    provider_name: str,
    model: str,
    estimated_input_tokens: int,
    chunk_count: int,
    accepted: bool,
) -> None:
    """Record local packing decisions without retaining source content or credentials."""
    output_tokens_per_chunk = int(getattr(provider, "output_tokens_per_chunk", 120))
    target_input_tokens = getattr(provider, "target_input_tokens", None)
    tokens_per_minute = getattr(provider, "tokens_per_minute", None)
    event = {
        "timestamp": datetime.now(UTC).isoformat(),
        "provider": provider_name,
        "model": model,
        "chunk_count": chunk_count,
        "estimated_input_tokens": estimated_input_tokens,
        "reserved_output_tokens": chunk_count * output_tokens_per_chunk,
        "total_reserved_tokens": estimated_input_tokens + chunk_count * output_tokens_per_chunk,
        "target_input_tokens": target_input_tokens,
        "tokens_per_minute": tokens_per_minute,
        "quota_state": _chunk_card_packing_quota_state(provider),
        "accepted": accepted,
        "rejection_reasons": _chunk_card_packing_rejection_reasons(
            provider=provider,
            estimated_input_tokens=estimated_input_tokens,
            chunk_count=chunk_count,
            accepted=accepted,
        ),
    }
    packing_file = approval_file.with_name("chunk_card_packing.json")
    try:
        existing = json.loads(packing_file.read_text(encoding="utf-8"))
        events = existing.get("events", []) if isinstance(existing, dict) else []
    except FileNotFoundError:
        events = []
    if not isinstance(events, list):
        events = []
    events.append(event)
    packing_file.parent.mkdir(parents=True, exist_ok=True)
    packing_file.write_text(
        json.dumps({"operation": "chunk_card_packing", "events": events}, indent=2) + "\n",
        encoding="utf-8",
    )


def _append_llm_request_packing_event(
    *,
    approval_file: Path,
    provider: object,
    provider_name: str,
    model: str,
    operation: str,
    request: dict[str, Any],
    chunk_count: int | None,
) -> None:
    """Record content-free sizing data immediately before every local LLM request."""
    estimated_input_tokens = max(
        1,
        len(
            json.dumps(
                _approval_json_value(request), ensure_ascii=False, separators=(",", ":")
            )
        )
        // 4,
    )
    reserved_output_tokens = int(
        request.get("max_completion_tokens")
        or getattr(provider, "max_completion_tokens", 0)
        or 0
    )
    event = {
        "timestamp": datetime.now(UTC).isoformat(),
        "event_type": "request",
        "operation": operation,
        "provider": provider_name,
        "model": model,
        "chunk_count": chunk_count,
        "estimated_input_tokens": estimated_input_tokens,
        "reserved_output_tokens": reserved_output_tokens,
        "total_reserved_tokens": estimated_input_tokens + reserved_output_tokens,
        "target_input_tokens": getattr(provider, "target_input_tokens", None),
        "tokens_per_minute": getattr(provider, "tokens_per_minute", None),
        "quota_state": _chunk_card_packing_quota_state(provider),
        "accepted": True,
        "rejection_reasons": [],
    }
    packing_file = approval_file.with_name("chunk_card_packing.json")
    try:
        existing = json.loads(packing_file.read_text(encoding="utf-8"))
        events = existing.get("events", []) if isinstance(existing, dict) else []
    except FileNotFoundError:
        events = []
    if not isinstance(events, list):
        events = []
    events.append(event)
    packing_file.parent.mkdir(parents=True, exist_ok=True)
    packing_file.write_text(
        json.dumps({"operation": "chunk_card_packing", "events": events}, indent=2) + "\n",
        encoding="utf-8",
    )


def _chunk_card_packing_rejection_reasons(
    *, provider: object, estimated_input_tokens: int, chunk_count: int, accepted: bool
) -> list[str]:
    """Explain known local packing limits; preserve an explicit fallback for adapters."""
    if accepted:
        return []
    output_tokens_per_chunk = int(getattr(provider, "output_tokens_per_chunk", 120))
    reserved = estimated_input_tokens + chunk_count * output_tokens_per_chunk
    target = getattr(provider, "target_input_tokens", None)
    reasons: list[str] = []
    if isinstance(target, int) and reserved > target:
        reasons.append("target_input_tokens_exceeded")
    tokens_per_minute = getattr(provider, "tokens_per_minute", None)
    if isinstance(tokens_per_minute, int) and reserved > tokens_per_minute:
        reasons.append("tokens_per_minute_exceeded")
    if isinstance(provider, LocalPersistedQuotaProvider):
        record = provider._record()
        if reserved > tokens_per_minute - int(record["minute_tokens"]):
            reasons.append("remaining_minute_tokens_exceeded")
        if datetime.now(UTC) < datetime.fromisoformat(str(record["unavailable_until"])):
            reasons.append("provider_cooldown_active")
        if int(record["minute_requests"]) >= int(provider.requests_per_minute or 0):
            reasons.append("requests_per_minute_exceeded")
        if int(record["day_requests"]) >= int(provider.requests_per_day or 0):
            reasons.append("requests_per_day_exceeded")
    return reasons or ["provider_capacity_rejected"]


def _chunk_card_packing_quota_state(provider: object) -> dict[str, int] | None:
    if not isinstance(provider, LocalPersistedQuotaProvider):
        return None
    record = provider._record()
    return {
        "minute_tokens_used": int(record["minute_tokens"]),
        "minute_requests_used": int(record["minute_requests"]),
        "day_requests_used": int(record["day_requests"]),
    }


def _latest_provider_response(provider: object) -> dict[str, Any] | None:
    """Find the raw response on a provider wrapped by local quota adapters."""
    current: object | None = provider
    while current is not None:
        response = getattr(current, "last_response", None)
        if isinstance(response, dict):
            return response
        next_provider = getattr(current, "provider", None)
        current = next_provider if next_provider is not current else None
    return None


def _provider_response_attempts(provider: object) -> list[dict[str, Any]]:
    """Return response-only attempt records for the local-only audit artifact."""
    current: object | None = provider
    while current is not None:
        attempts = getattr(current, "last_attempts", None)
        if isinstance(attempts, list):
            return [
                {key: value for key, value in attempt.items() if key != "request"}
                for attempt in attempts
                if isinstance(attempt, dict)
            ]
        next_provider = getattr(current, "provider", None)
        current = next_provider if next_provider is not current else None
    return []


def _validation_details(error: ValidationError) -> list[str]:
    return [
        ".".join(str(part) for part in item["loc"]) + f": {item['type']}"
        for item in error.errors(include_input=False)[:5]
    ]


def _response_error(error: Exception) -> dict[str, object]:
    """Persist error types and validation paths without writing model input to logs."""
    current: BaseException | None = error
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if isinstance(current, ValidationError):
            return {"type": "validation_error", "details": _validation_details(current)}
        current = current.__cause__
    return {"type": type(error).__name__, "code": str(error)[:200]}


def _write_llm_response(
    *,
    response_file: Path,
    provider_name: str,
    model: str,
    operation: str,
    response: dict[str, Any] | None,
    attempts: list[dict[str, Any]] | None = None,
    error: Exception | None = None,
    validation: dict[str, Any] | None = None,
) -> None:
    """Write the local raw reply and validation outcome; never emit either to logs."""
    payload = {
        "created_at": datetime.now(UTC).isoformat(),
        "provider": provider_name,
        "model": model,
        "operation": operation,
        "validation": validation
        or (
            {"status": "error", "error": _response_error(error)}
            if error is not None
            else {"status": "success"}
        ),
        "response": _approval_json_value(response) if response is not None else None,
        "attempts": _approval_json_value(attempts or []),
    }
    response_file.parent.mkdir(parents=True, exist_ok=True)
    response_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _append_llm_transcript_event(response_file.parent, "response", payload)


async def _approve_llm_request(
    *,
    approval_file: Path,
    provider_name: str,
    model: str,
    operation: str,
    request: dict[str, Any],
    chunk_count: int | None = None,
) -> None:
    """Save the exact request content and block until the operator approves it."""
    approval_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "request_id": hashlib.sha256(f"{time.time_ns()}:{operation}".encode()).hexdigest()[:16],
        "created_at": datetime.now(UTC).isoformat(),
        "provider": provider_name,
        "model": model,
        "operation": operation,
        "request": _approval_json_value(request),
        **({"chunk_count": chunk_count} if chunk_count is not None else {}),
    }
    approval_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _append_llm_transcript_event(approval_file.parent, "request", payload)
    fields = f" chunk_count={chunk_count}" if chunk_count is not None else ""
    logger.info(
        "Local LLM approval requested scope=system operation_id=local_lab file=%s operation=%s%s",
        approval_file,
        operation,
        fields,
    )
    response = await asyncio.to_thread(
        input, f"Review {approval_file}; send this LLM request? [y/N]: "
    )
    if response.strip().casefold() != "y":
        logger.info(
            "Local LLM request declined scope=system operation_id=local_lab operation=%s",
            operation,
        )
        raise LocalLlmApprovalRequired("local_llm_request_not_approved")


def _approval_json_value(value: Any) -> Any:
    """Convert request data to JSON without persisting credentials."""
    if is_dataclass(value):
        return _approval_json_value(asdict(value))
    if isinstance(value, dict):
        return {
            str(key): _approval_json_value(item)
            for key, item in value.items()
            if str(key) not in {"api_key", "authorization", "headers"}
        }
    if isinstance(value, (list, tuple)):
        return [_approval_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "value"):
        return _approval_json_value(value.value)
    return value


def _chunk_count(sources: object) -> int:
    """Count evidence chunks, excluding generated merge drafts."""
    if not isinstance(sources, list):
        return 0
    return sum(
        1
        for source in sources
        if isinstance(source, GroundingSource) and source.ref.startswith("chunk-")
    )


@dataclass
class LocalKnowledgeLab:
    """In-memory equivalent of the production extraction-to-card path."""

    encoder: EmbeddingEncoder
    card_provider: ChunkCardProvider
    embedding_batch_size: int = 8
    converter: MarkdownDocumentConverter | None = None
    ocr_cache_dir: Path | None = None
    groq_card_cache_dir: Path | None = None
    skip_cards: bool = False
    cluster_algorithm: str = "production"
    cluster_similarity_threshold: float = 0.72
    chunks: list[LocalChunk] = field(default_factory=list)
    clusters: list[LocalCluster] = field(default_factory=list)
    timings: list[LocalStageTiming] = field(default_factory=list)

    def __post_init__(self) -> None:
        _validate_cluster_algorithm(self.cluster_algorithm)
        if not -1 <= self.cluster_similarity_threshold <= 1:
            raise ValueError("cluster_similarity_threshold_out_of_range")

    async def ingest(self, paths: Iterable[Path]) -> None:
        """Extract, chunk, embed, and describe local files without durable state."""
        if self.embedding_batch_size < 1:
            raise ValueError("local_embedding_batch_size_must_be_positive")
        expanded_paths = _expand_paths(paths)
        ingestion_started = time.perf_counter()
        logger.info(
            "Local ingestion started scope=system operation_id=local_lab source_count=%s",
            len(expanded_paths),
        )
        for path in expanded_paths:
            source_started = time.perf_counter()
            mime_type = _mime_type(path)
            source_chunk_start = len(self.chunks)
            logger.info(
                "Local source ingestion started scope=system operation_id=local_lab "
                "source_name=%s mime_type=%s",
                path.name,
                mime_type,
            )
            stage_started = time.perf_counter()
            raw = path.read_bytes()
            self._record_timing(path, "read", stage_started)
            logger.info(
                "Local source read complete scope=system operation_id=local_lab "
                "source_name=%s elapsed_seconds=%.3f",
                path.name,
                time.perf_counter() - stage_started,
            )
            stage_started = time.perf_counter()
            logger.info(
                "Local extraction started scope=system operation_id=local_lab source_name=%s",
                path.name,
            )
            if mime_type in TEXT_MIME_TYPES | {GOOGLE_DOCUMENT_MIME_TYPE}:
                document = extract_native_text(raw, mime_type=mime_type)
            elif mime_type in PDF_MIME_TYPES:
                document = await self._extract_pdf(path, raw, mime_type)
            else:
                raise ValueError(f"unsupported_local_mime_type:{path.name}:{mime_type}")
            self._record_timing(path, "extract", stage_started)
            logger.info(
                "Local extraction complete scope=system operation_id=local_lab "
                "source_name=%s elapsed_seconds=%.3f",
                path.name,
                time.perf_counter() - stage_started,
            )
            stage_started = time.perf_counter()
            parts = list(chunk_document(document))
            self._record_timing(path, "chunk", stage_started)
            logger.info(
                "Local chunking complete scope=system operation_id=local_lab "
                "source_name=%s chunk_count=%s elapsed_seconds=%.3f",
                path.name,
                len(parts),
                time.perf_counter() - stage_started,
            )
            stage_started = time.perf_counter()
            logger.info(
                "Local embedding started scope=system operation_id=local_lab "
                "source_name=%s chunk_count=%s batch_size=%s",
                path.name,
                len(parts),
                self.embedding_batch_size,
            )
            vectors = self.encoder.encode_many(
                [retrieval_text(part.path, part.text) for part in parts],
                batch_size=self.embedding_batch_size,
            )
            self._record_timing(path, "embed", stage_started)
            logger.info(
                "Local embedding complete scope=system operation_id=local_lab "
                "source_name=%s vector_count=%s elapsed_seconds=%.3f",
                path.name,
                len(vectors),
                time.perf_counter() - stage_started,
            )
            if len(vectors) != len(parts):
                raise ValueError(f"embedding_count_mismatch:{path.name}")
            root_heading = next(
                (
                    heading.strip()
                    for part in parts
                    for heading in part.path
                    if heading.strip()
                ),
                None,
            )
            document_title = f"{path.stem} — {root_heading}" if root_heading else path.stem
            for ordinal, (part, encoded_vector) in enumerate(zip(parts, vectors, strict=True)):
                vector = list(encoded_vector)
                if not vector:
                    raise ValueError(f"empty_embedding:{path.name}:{ordinal}")
                self.chunks.append(
                    LocalChunk(
                        id=_chunk_id(path, ordinal),
                        source_path=str(path),
                        source_name=path.stem,
                        source_revision=_file_revision(path),
                        ordinal=ordinal,
                        text=part.text,
                        section_path=tuple(part.path),
                        line_start=part.line_start,
                        line_end=part.line_end,
                        page_start=part.page_start,
                        page_end=part.page_end,
                        vector=vector,
                        description="",
                        importance="",
                        coverage_roles=(),
                        document_title=document_title,
                        section_topic=" > ".join(part.path or (document_title,)),
                    )
                )
            self._record_timing(path, "total", source_started)
            logger.info(
                "Local source ingestion complete scope=system operation_id=local_lab "
                "source_name=%s chunk_count=%s elapsed_seconds=%.3f",
                path.name,
                len(self.chunks) - source_chunk_start,
                time.perf_counter() - source_started,
            )
        describe_started = time.perf_counter()
        if self.skip_cards:
            for chunk in self.chunks:
                chunk.description = " > ".join(chunk.section_path) or chunk.source_name
                chunk.importance = "supporting"
                chunk.coverage_roles = ()
                chunk.has_equation = False
                chunk.has_table = False
            self.clusters = _build_local_clusters(
                self.chunks,
                encoder=self.encoder,
                algorithm=self.cluster_algorithm,
                similarity_threshold=self.cluster_similarity_threshold,
            )
            logger.info(
                "Local card generation skipped scope=system operation_id=local_lab "
                "algorithm=%s chunk_count=%s cluster_count=%s",
                self.cluster_algorithm,
                len(self.chunks),
                len(self.clusters),
            )
            self.timings.append(LocalStageTiming("all", "cluster_without_cards", time.perf_counter() - describe_started))
            return
        logger.info(
            "Local card generation started scope=system operation_id=local_lab chunk_count=%s",
            len(self.chunks),
        )
        cards = await describe_chunk_cards(
            self._card_provider(),
            chunks=[
                {
                    "chunk_id": chunk.id,
                    "heading": " > ".join(chunk.section_path),
                    "text": chunk.text,
                }
                for chunk in self.chunks
            ],
            on_quota_wait=self._wait_for_card_quota,
        )
        for chunk in self.chunks:
            card = cards[chunk.id]
            chunk.description = card.description
            chunk.importance = card.importance
            chunk.coverage_roles = card.coverage_roles
            chunk.topics = card.topics
            chunk.has_equation = card.has_equation
            chunk.has_table = card.has_table
        self.clusters = _build_local_clusters(
            self.chunks,
            encoder=self.encoder,
            algorithm=self.cluster_algorithm,
            similarity_threshold=self.cluster_similarity_threshold,
        )
        logger.info(
            "Local card generation complete scope=system operation_id=local_lab "
            "algorithm=%s chunk_count=%s cluster_count=%s elapsed_seconds=%.3f",
            self.cluster_algorithm,
            len(self.chunks),
            len(self.clusters),
            time.perf_counter() - describe_started,
        )
        self.timings.append(
            LocalStageTiming(
                source_path="",
                stage="describe",
                seconds=time.perf_counter() - describe_started,
            )
        )
        self.timings.append(
            LocalStageTiming(
                source_path="",
                stage="total_ingestion",
                seconds=time.perf_counter() - ingestion_started,
            )
        )
        logger.info(
            "Local ingestion complete scope=system operation_id=local_lab "
            "source_count=%s chunk_count=%s elapsed_seconds=%.3f",
            len(expanded_paths),
            len(self.chunks),
            time.perf_counter() - ingestion_started,
        )

    @classmethod
    def load_knowledge_base(
        cls,
        path: Path,
        *,
        encoder: EmbeddingEncoder,
        card_provider: ChunkCardProvider,
        cluster_algorithm: str | None = None,
        cluster_similarity_threshold: float | None = None,
    ) -> LocalKnowledgeLab:
        """Load an inspect-generated index without reprocessing its source files."""
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload["format_version"] not in {2, 3, KNOWLEDGE_BASE_FORMAT_VERSION}:
                raise ValueError("unsupported_local_knowledge_base_format")
            selected_cluster_algorithm = cluster_algorithm or str(
                payload.get("cluster_algorithm", "production")
            )
            selected_cluster_similarity_threshold = (
                cluster_similarity_threshold
                if cluster_similarity_threshold is not None
                else float(payload.get("cluster_similarity_threshold", 0.72))
            )
            _validate_cluster_algorithm(selected_cluster_algorithm)
            chunks = [
                LocalChunk(**_local_chunk_payload(chunk))
                for chunk in payload["chunks"]
            ]
            return cls(
                encoder=encoder,
                card_provider=card_provider,
                cluster_algorithm=selected_cluster_algorithm,
                cluster_similarity_threshold=selected_cluster_similarity_threshold,
                chunks=chunks,
                clusters=[
                    LocalCluster(
                        id=cluster["id"],
                        source_revision=cluster["source_revision"],
                        label=cluster["label"],
                        centroid=tuple(cluster["centroid"]),
                        chunk_ids=tuple(cluster["chunk_ids"]),
                    )
                    for cluster in payload.get("clusters", [])
                ]
                or _build_local_clusters(
                    chunks,
                    encoder=encoder,
                    similarity_threshold=selected_cluster_similarity_threshold,
                ),
            )
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError("invalid_local_knowledge_base") from error

    def rebuild_clusters(self) -> None:
        """Rebuild stored clusters with the current local clustering policy."""
        self.clusters = _build_local_clusters(
            self.chunks,
            encoder=self.encoder,
            algorithm=self.cluster_algorithm,
            similarity_threshold=self.cluster_similarity_threshold,
        )

    def write_knowledge_base(self, path: Path) -> None:
        """Persist reusable chunks and clusters without rewriting source material."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "format_version": KNOWLEDGE_BASE_FORMAT_VERSION,
                    "cluster_algorithm": self.cluster_algorithm,
                    "cluster_similarity_threshold": self.cluster_similarity_threshold,
                    "chunks": [asdict(chunk) for chunk in self.chunks],
                    "clusters": [asdict(cluster) for cluster in self.clusters],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _record_timing(self, path: Path, stage: str, started: float) -> None:
        self.timings.append(
            LocalStageTiming(
                source_path=str(path),
                stage=stage,
                seconds=time.perf_counter() - started,
            )
        )

    async def _extract_pdf(self, path: Path, raw: bytes, mime_type: str) -> ExtractedDocument:
        """Reuse a validated local OCR result before spending another provider call."""
        cache_path = self._ocr_cache_path(raw)
        if cache_path is not None:
            cached = _load_ocr_cache(cache_path, raw)
            if cached is not None:
                logger.info(
                    "Local OCR cache hit scope=system operation_id=local_lab source_name=%s",
                    path.name,
                )
                return cached
        document = await asyncio.to_thread(
            extract_pdf_document,
            raw,
            mime_type=mime_type,
            filename=path.name,
            converter=self.converter or LlamaParseDocumentConverter(api_key=None),
        )
        if cache_path is not None:
            _write_ocr_cache(cache_path, raw, document)
            logger.info(
                "Local OCR cache saved scope=system operation_id=local_lab source_name=%s",
                path.name,
            )
        return document

    def _ocr_cache_path(self, raw: bytes) -> Path | None:
        if self.ocr_cache_dir is None:
            return None
        checksum = hashlib.sha256(raw).hexdigest()
        return self.ocr_cache_dir / f"{checksum}.json"

    def _card_provider(self) -> ChunkCardProvider:
        return LocalCachedChunkCardProvider(self.card_provider, self.groq_card_cache_dir)

    async def _wait_for_card_quota(self, retry_after_seconds: int) -> None:
        """Pause the local process so its current card batch can resume safely."""
        logger.info(
            "Local card quota waiting scope=system operation_id=local_lab retry_after_seconds=%s",
            retry_after_seconds,
        )
        await asyncio.sleep(retry_after_seconds)

    def context(
        self,
        prompt: str,
        *,
        source_paths: Iterable[Path] | None = None,
        topic_limit: int = 5,
        chunks_per_topic: int = 4,
        cluster_similarity_threshold: float = 0.65,
        chunk_similarity_threshold: float = 0.70,
        reranker: ChunkReranker | None = None,
        rerank_retention_fraction: float = 1.0,
    ) -> list[LocalChunk]:
        """Mirror production create-note cluster evidence selection."""
        del topic_limit, chunks_per_topic
        if not 0 < rerank_retention_fraction <= 1:
            raise ValueError("local_rerank_retention_fraction_must_be_between_zero_and_one")
        candidates = [chunk for chunk in self.chunks if chunk.importance in {"core", "supporting"}]
        selected_paths = tuple(path.resolve() for path in source_paths) if source_paths else ()
        if selected_paths:
            candidates = [
                chunk
                for chunk in candidates
                if any(
                    (chunk_path := Path(chunk.source_path).resolve()) == selected_path
                    or selected_path in chunk_path.parents
                    for selected_path in selected_paths
                )
            ]
            if not candidates:
                raise ValueError("local_selected_source_paths_not_found")
            logger.info(
                "Local create sources filtered scope=system operation_id=local_lab "
                "source_path_count=%s chunk_count=%s",
                len(selected_paths),
                len(candidates),
            )
        if not candidates:
            return []
        try:
            query_vector = tuple(self.encoder.encode(prompt))
        except Exception:
            query_vector = ()
        if not query_vector:
            return []
        # Re-cluster explicit source selections so unrelated source clusters cannot
        # affect their relevance scores.
        clusters = (
            _build_local_clusters(
                candidates, encoder=self.encoder, algorithm=self.cluster_algorithm
            )
            if selected_paths
            else self.clusters
        )
        chunk_clusters = {
            chunk_id: cluster for cluster in clusters for chunk_id in cluster.chunk_ids
        }
        selected_cluster_ids = {
            cluster.id
            for cluster in clusters
            if _cosine(query_vector, cluster.centroid) >= cluster_similarity_threshold
        }
        if not selected_cluster_ids:
            return []
        selected = [
            chunk
            for chunk in candidates
            if (cluster := chunk_clusters.get(chunk.id)) is not None
            and cluster.id in selected_cluster_ids
            and _cosine(query_vector, tuple(chunk.vector)) >= chunk_similarity_threshold
        ]
        logger.info(
            "Local create evidence selected scope=system operation_id=local_lab "
            "cluster_count=%s chunk_count=%s",
            len(selected_cluster_ids),
            len(selected),
        )
        return self._rerank_and_limit(selected, prompt, reranker, rerank_retention_fraction)

    async def create_context(
        self,
        prompt: str,
        *,
        provider: GenerativeAiProvider,
        source_paths: Iterable[Path] | None = None,
        reranker: ChunkReranker | None = None,
        rerank_retention_fraction: float = 1.0,
    ) -> list[LocalChunk]:
        """Route local create-note retrieval to strict metadata or semantic clusters."""
        router = AssistantService(
            workspace_service=None,  # type: ignore[arg-type]
            provider=provider,
        )
        filters = await router._create_retrieval_filters(
            provider=provider,
            prompt=prompt,
            available_document_titles=(
                chunk.document_title or chunk.source_name
                for chunk in self._source_scoped_chunks(source_paths)
            ),
            safety_identifier="local-lab",
            api_key=None,
            api_keys={},
        )
        retrieval_path = filters.pop("retrieval_path")
        if retrieval_path == "strict_metadata":
            selected = self.strict_metadata_context(
                prompt,
                source_paths=source_paths,
                document_title=filters["document_title"],
                section_topic=filters["section_topic"],
                has_equation=filters["has_equation"],
                has_table=filters["has_table"],
                reranker=reranker,
                rerank_retention_fraction=rerank_retention_fraction,
            )
        else:
            selected = self.context(
                prompt,
                source_paths=source_paths,
                reranker=reranker,
                rerank_retention_fraction=rerank_retention_fraction,
            )
        logger.info(
            "Local create route resolved scope=system operation_id=local_lab "
            "selected_path=%s chunk_count=%s",
            retrieval_path,
            len(selected),
        )
        return selected

    def strict_metadata_context(
        self,
        prompt: str,
        *,
        source_paths: Iterable[Path] | None,
        document_title: str | bool | None,
        section_topic: str | bool | None,
        has_equation: str | bool | None,
        has_table: str | bool | None,
        reranker: ChunkReranker | None = None,
        rerank_retention_fraction: float = 1.0,
    ) -> list[LocalChunk]:
        """Apply production-equivalent exact metadata filters then local hybrid ranking."""
        if not (
            isinstance(document_title, str | type(None))
            and isinstance(section_topic, str | type(None))
        ):
            raise ValueError("local_strict_metadata_text_filter_invalid")
        if not isinstance(has_equation, bool) or not isinstance(has_table, bool):
            raise ValueError("local_strict_metadata_boolean_filter_invalid")
        candidates = self._source_scoped_chunks(source_paths)
        title = _normalize_local_metadata(document_title)
        topic = _normalize_local_metadata(section_topic)
        filtered = [
            chunk
            for chunk in candidates
            if (
                not title
                or _normalize_local_metadata(
                    chunk.document_title or chunk.source_name
                )
                == title
            )
            and (
                not topic
                or _normalize_local_metadata(
                    chunk.section_topic or " > ".join(chunk.section_path)
                )
                == topic
            )
            and chunk.has_equation is has_equation
            and chunk.has_table is has_table
        ]
        lexical_scores = _bm25_scores(prompt, [chunk.text for chunk in filtered])
        maximum_lexical = max(lexical_scores, default=0.0)
        try:
            query_vector = tuple(self.encoder.encode(prompt))
            description_vectors = self.encoder.encode_many(
                [
                    f"This chunk belongs to: {' > '.join(chunk.section_path) or chunk.source_name}\n\n"
                    f"{chunk.description}"
                    for chunk in filtered
                ],
                batch_size=self.embedding_batch_size,
            )
        except Exception:
            query_vector = ()
            description_vectors = [()] * len(filtered)
        hybrid_scores = [
            0.3 * (lexical / maximum_lexical if maximum_lexical else 0.0)
            + 0.7 * max(0.0, _cosine(query_vector, tuple(description_vector)))
            for lexical, description_vector in zip(
                lexical_scores, description_vectors, strict=True
            )
        ]
        threshold_filtered = [
            chunk
            for chunk, score in zip(filtered, hybrid_scores, strict=True)
            if score >= 0.8
        ]
        if threshold_filtered:
            selected = self._rerank_and_limit(
                threshold_filtered, prompt, reranker, rerank_retention_fraction
            )
        else:
            selected = _sort_chunks(
                [chunk for chunk in filtered if chunk.importance != "boilerplate"]
            )
            logger.info(
                "Local strict fallback excluded boilerplate scope=system operation_id=local_lab "
                "candidate_count=%s retained_count=%s",
                len(filtered),
                len(selected),
            )
        logger.info(
            "Local strict metadata selected scope=system operation_id=local_lab "
            "candidate_count=%s chunk_count=%s",
            len(filtered),
            len(selected),
        )
        return selected

    def _source_scoped_chunks(self, source_paths: Iterable[Path] | None) -> list[LocalChunk]:
        """Return indexed chunks, optionally limited to explicit local source selections."""
        selected_paths = tuple(path.resolve() for path in source_paths) if source_paths else ()
        if not selected_paths:
            return list(self.chunks)
        candidates = [
            chunk
            for chunk in self.chunks
            if any(
                (chunk_path := Path(chunk.source_path).resolve()) == selected_path
                or selected_path in chunk_path.parents
                for selected_path in selected_paths
            )
        ]
        if not candidates:
            raise ValueError("local_selected_source_paths_not_found")
        return candidates

    @staticmethod
    def _rerank_and_limit(
        chunks: list[LocalChunk],
        prompt: str,
        reranker: ChunkReranker | None,
        retention_fraction: float,
    ) -> list[LocalChunk]:
        ordered = _sort_chunks(chunks)
        if reranker is not None:
            scores = reranker.score(prompt, [_local_reranker_text(chunk) for chunk in ordered])
            if len(scores) != len(ordered):
                raise RuntimeError("local_cross_encoder_score_count_mismatch")
            ordered = [
                chunk
                for _, (_, chunk) in sorted(
                    enumerate(zip(scores, ordered, strict=True)),
                    key=lambda value: (value[1][0], -value[0]),
                    reverse=True,
                )
            ]
            logger.info(
                "Local create evidence reranked scope=system operation_id=local_lab "
                "chunk_count=%s retention_fraction=%s",
                len(ordered),
                retention_fraction,
            )
        return ordered[: math.ceil(len(ordered) * retention_fraction)]

    def write_report(self, output_dir: Path) -> None:
        """Write inspectable local card, chunk, and timing artifacts."""
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(
            output_dir / "chunks.csv",
            [
                {
                    "chunk_id": chunk.id,
                    "source_path": chunk.source_path,
                    "section_path": " > ".join(chunk.section_path),
                    "line_start": chunk.line_start or "",
                    "line_end": chunk.line_end or "",
                    "page_start": chunk.page_start or "",
                    "page_end": chunk.page_end or "",
                    "description": chunk.description,
                    "importance": chunk.importance,
                    "coverage_roles": ", ".join(chunk.coverage_roles),
                    "topics": json.dumps(list(chunk.topics), ensure_ascii=False),
                    "text": chunk.text,
                }
                for chunk in self.chunks
            ],
            [
                "chunk_id",
                "source_path",
                "section_path",
                "line_start",
                "line_end",
                "page_start",
                "page_end",
                "description",
                "importance",
                "coverage_roles",
                "topics",
                "text",
            ],
        )
        _write_csv(
            output_dir / "timings.csv",
            [
                {
                    "source_path": timing.source_path,
                    "stage": timing.stage,
                    "seconds": f"{timing.seconds:.6f}",
                }
                for timing in self.timings
            ],
            ["source_path", "stage", "seconds"],
        )
        self.write_knowledge_base(output_dir / "knowledge-base.json")
        (output_dir / "report.html").write_text(self._html_report(), encoding="utf-8")

    def _html_report(self) -> str:
        chunks_by_id = {chunk.id: chunk for chunk in self.chunks}
        clusters = "".join(
            "<section class='cluster'>"
            + "<h2>"
            + html.escape(cluster.label or "Untitled cluster")
            + "</h2><p><code>"
            + html.escape(cluster.id)
            + "</code> · "
            + str(len(cluster.chunk_ids))
            + " chunk(s)</p>"
            + "".join(
                "<article><strong>"
                + html.escape(chunk.source_name)
                + "</strong><small>"
                + html.escape(" > ".join(chunk.section_path) or "Untitled")
                + " · "
                + html.escape(chunk.description)
                + "</small><pre>"
                + html.escape(chunk.text)
                + "</pre></article>"
                for chunk_id in cluster.chunk_ids
                if (chunk := chunks_by_id.get(chunk_id)) is not None
            )
            + "</section>"
            for cluster in self.clusters
        )
        styles = """body{font:16px system-ui;margin:2rem;background:#f7f7f8;color:#1d1d21}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:1rem}
.cluster{background:white;border:1px solid #ddd;border-radius:12px;padding:1rem}
h1,h2{margin-top:0}article{border-top:1px solid #eee;padding:.75rem 0}
small{display:block;color:#666;margin:.25rem 0}
pre{white-space:pre-wrap;font:13px ui-monospace;margin:0}
table{border-collapse:collapse;background:white;margin:1rem 0}
th,td{border:1px solid #ddd;padding:.5rem;text-align:left}th{background:#eee}"""
        summary = (
            f"{len(self.chunks)} heading-aware chunk cards across "
            f"{len(self.clusters)} semantic clusters. "
            f"Clustering algorithm: {self.cluster_algorithm}. "
            "CSV files in this folder open in Excel. Timings begin after embedding-model loading."
        )
        timing_rows = "".join(
            "<tr><td>"
            + html.escape(timing.source_path or "All sources")
            + "</td><td>"
            + html.escape(timing.stage)
            + f"</td><td>{timing.seconds:.3f}</td></tr>"
            for timing in self.timings
        )
        return (
            '<!doctype html><html><head><meta charset="utf-8">'
            "<title>Local knowledge clusters</title><style>"
            f"{styles}</style></head><body><h1>Local knowledge clusters</h1><p>{summary}</p>"
            "<h2>Ingestion timing</h2><table><thead><tr><th>Source</th><th>Stage</th>"
            "<th>Seconds</th></tr></thead><tbody>"
            f"{timing_rows}</tbody></table>"
            f'<main class="grid">{clusters}</main></body></html>'
        )


async def run_note_action(
    *,
    lab: LocalKnowledgeLab,
    route: AssistantRoute,
    prompt: str,
    provider: GenerativeAiProvider,
    output_dir: Path,
    notes_dir: Path,
    target_note: Path | None = None,
    source_paths: Iterable[Path] | None = None,
    apply: bool = False,
    create_evidence_batch_characters: int = 40_000,
    create_reranker: ChunkReranker | None = None,
    create_rerank_retention_fraction: float = 1.0,
) -> Path:
    """Create an approval-style local proposal, optionally applying it to Markdown."""
    if route not in {AssistantRoute.CREATE_NOTE, AssistantRoute.UPDATE_NOTE}:
        raise ValueError("unsupported_local_note_action")
    if not isinstance(provider, LocalRetryingGenerativeAiProvider):
        provider = LocalRetryingGenerativeAiProvider(provider)
    evidence = (
        await lab.create_context(
            prompt,
            provider=provider,
            source_paths=source_paths,
            reranker=create_reranker,
            rerank_retention_fraction=create_rerank_retention_fraction,
        )
        if route == AssistantRoute.CREATE_NOTE
        else []
    )
    sources = [_grounding_source(chunk) for chunk in evidence]
    target_id: str | None = None
    if route == AssistantRoute.UPDATE_NOTE:
        if target_note is None or not target_note.is_file():
            raise ValueError("update_requires_existing_target_note")
        target_id = str(target_note.resolve())
        sources = _update_sources(
            target_note=target_note,
            target_id=target_id,
            prompt=prompt,
            encoder=lab.encoder,
        )
        prompt = f"{prompt}\n\nFor update_note, set target_id exactly to: {target_id}"
    expected = "create_note" if route == AssistantRoute.CREATE_NOTE else "update_note"
    validation_attempt = 0
    while True:
        try:
            if route == AssistantRoute.CREATE_NOTE:
                # Reuse production batching and draft-merging behavior for local evaluation.
                workflow = AssistantService(
                    workspace_service=None,  # type: ignore[arg-type]
                    provider=provider,
                    create_evidence_batch_characters=create_evidence_batch_characters,
                )
                result = await workflow._generate_create_proposal(
                    provider=provider,
                    prompt=prompt,
                    sources=sources,
                    instructions=[],
                    safety_identifier="local-lab",
                    api_key=None,
                    conversation_context=[],
                )
            else:
                result = await provider.generate(
                    prompt=prompt,
                    route=route,
                    sources=sources,
                    instructions=[],
                    safety_identifier="local-lab",
                )
            if result.kind != "proposal" or result.proposal is None:
                raise ValueError("local_model_did_not_return_proposal")
            proposal = result.proposal
            if proposal.operation != expected:
                raise ValueError(f"unexpected_local_proposal_operation:{proposal.operation}")
            AssistantService._validate_proposal(
                proposal,
                {target_id} if target_id else set(),
                {source.ref: source for source in sources},
            )
            break
        except Exception as error:
            _record_local_proposal_failure(provider, error)
            delay = _groq_retry_delay(error, validation_attempt)
            logger.warning(
                "Local proposal validation retry scope=system operation_id=local_lab "
                "retry_after_seconds=%s error_type=%s",
                delay,
                type(error).__name__,
            )
            await asyncio.sleep(delay)
            validation_attempt += 1
    output_dir.mkdir(parents=True, exist_ok=True)
    proposal_path = output_dir / "note_proposal.json"
    proposal_path.write_text(json.dumps(_proposal_payload(proposal), indent=2), encoding="utf-8")
    if not apply:
        return proposal_path
    notes_dir.mkdir(parents=True, exist_ok=True)
    if route == AssistantRoute.CREATE_NOTE:
        destination = notes_dir / _safe_note_name(proposal.name or "Untitled.md")
        destination.write_text((proposal.content or "").rstrip() + "\n", encoding="utf-8")
        return destination
    assert target_note is not None
    current = target_note.read_text(encoding="utf-8")
    content = proposal.content or AssistantService._apply_section_patches(current, proposal.patches)
    target_note.write_text(content.rstrip() + "\n", encoding="utf-8")
    return target_note


def _record_local_proposal_failure(provider: object, error: Exception) -> None:
    """Persist a failed local proposal validation when an approval wrapper is present."""
    current: object | None = provider
    while current is not None:
        approval_file = getattr(current, "approval_file", None)
        if isinstance(approval_file, Path):
            _write_llm_response(
                response_file=_response_file_for(approval_file),
                provider_name=str(getattr(provider, "provider_name", "unknown")),
                model=str(getattr(provider, "model", "unknown")),
                operation="note_proposal",
                response=_latest_provider_response(provider),
                attempts=_provider_response_attempts(provider),
                error=error,
            )
            return
        next_provider = getattr(current, "provider", None)
        current = next_provider if next_provider is not current else None


def _update_sources(
    *, target_note: Path, target_id: str, prompt: str, encoder: EmbeddingEncoder
) -> list[GroundingSource]:
    """Mirror production update retrieval over a selected note's current revision."""
    content = target_note.read_text(encoding="utf-8")
    document = extract_native_text(content.encode(), mime_type="text/markdown")
    chunks = list(chunk_document(document))
    vectors = encoder.encode_many(
        [retrieval_text(chunk.path, chunk.text) for chunk in chunks], batch_size=8
    )
    selected = rank_local_hybrid_candidates(
        [
            (
                _chunk_id(target_note, ordinal),
                retrieval_text(chunk.path, chunk.text),
                tuple(vector),
                chunk,
            )
            for ordinal, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ],
        prompt=prompt,
        encoder=encoder,
        limit=8,
    )
    revision = _file_revision(target_note)
    seen_paths: set[tuple[str, ...]] = set()
    sources: list[GroundingSource] = []
    for section_index, chunk in enumerate(selected, start=1):
        section_path = tuple(chunk.path)
        if section_path in seen_paths:
            continue
        seen_paths.add(section_path)
        section = AssistantService._markdown_section_for_path(content, section_path)
        sources.append(
            GroundingSource(
                ref="target-note" if section_index == 1 else f"target-note-section-{section_index}",
                note_id=target_id,
                drive_file_id=target_id,
                name=target_note.name,
                revision_id=revision,
                content=section or chunk.text,
                source_type="note",
                section_path=section_path,
                line_start=chunk.line_start,
                line_end=chunk.line_end,
            )
        )
    if sources:
        logger.info(
            "Local update sections retrieved scope=system operation_id=local_lab section_count=%s",
            len(sources),
        )
        return sources
    return [
        GroundingSource(
            ref="target-note",
            note_id=target_id,
            drive_file_id=target_id,
            name=target_note.name,
            revision_id=revision,
            content=(
                "No semantically matching section was found. Propose an add patch only.\n\n"
                "Existing headings:\n" + AssistantService._markdown_heading_outline(content)
            ),
            source_type="note",
        )
    ]


def _grounding_source(chunk: LocalChunk) -> GroundingSource:
    return GroundingSource(
        ref=f"chunk-{chunk.id}",
        note_id=None,
        attachment_id=chunk.source_path,
        source_type="attachment",
        drive_file_id=chunk.source_path,
        name=chunk.source_name,
        revision_id=chunk.source_revision,
        content=chunk.text,
        section_path=chunk.section_path,
        line_start=chunk.line_start,
        line_end=chunk.line_end,
    )


def _validate_cluster_algorithm(algorithm: str) -> None:
    if algorithm not in LOCAL_CLUSTER_ALGORITHMS:
        choices = ", ".join(LOCAL_CLUSTER_ALGORITHMS)
        raise ValueError(f"local_cluster_algorithm_must_be_one_of:{choices}")


def _build_local_clusters(
    chunks: list[LocalChunk],
    *,
    encoder: EmbeddingEncoder,
    algorithm: str = "production",
    similarity_threshold: float = 0.72,
) -> list[LocalCluster]:
    """Build revision-scoped local clusters with the selected algorithm."""
    _validate_cluster_algorithm(algorithm)
    if not -1 <= similarity_threshold <= 1:
        raise ValueError("cluster_similarity_threshold_out_of_range")
    if algorithm in {"agglomerative", "hdbscan"}:
        return _build_experimental_local_clusters(chunks, algorithm=algorithm)

    return _build_production_local_clusters(
        chunks, encoder=encoder, similarity_threshold=similarity_threshold
    )


def _build_production_local_clusters(
    chunks: list[LocalChunk], *, encoder: EmbeddingEncoder, similarity_threshold: float = 0.72
) -> list[LocalCluster]:
    """Reproduce the production revision-scoped clustering policy in memory."""
    grouped: dict[str, list[LocalChunk]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.source_revision, []).append(chunk)
    clusters: list[LocalCluster] = []
    importance = {"core": 3, "supporting": 2, "boilerplate": 1}
    for source_revision, source_chunks in grouped.items():
        groups: list[list[LocalChunk]] = []
        centroids: list[list[float]] = []
        description_vectors = {
            chunk.id: tuple(encoder.encode(chunk.description)) for chunk in source_chunks
        }
        if any(not vector for vector in description_vectors.values()):
            raise ValueError("empty_description_embedding")
        for chunk in source_chunks:
            vector = list(chunk.vector)
            description_vector = description_vectors[chunk.id]
            best_index, best_score = -1, -1.0
            for index, centroid in enumerate(centroids):
                representative = groups[index][0]
                heading_score = 1.0 if chunk.section_path == representative.section_path else 0.0
                score = (
                    0.65 * _cosine(tuple(vector), tuple(centroid))
                    + 0.30 * _cosine(
                        description_vector, description_vectors[representative.id]
                    )
                    + 0.05 * heading_score
                )
                if score > best_score:
                    best_index, best_score = index, score
            if best_score >= similarity_threshold:
                groups[best_index].append(chunk)
                count = len(groups[best_index])
                centroids[best_index] = [
                    ((value * (count - 1)) + incoming) / count
                    for value, incoming in zip(centroids[best_index], vector, strict=True)
                ]
            else:
                groups.append([chunk])
                centroids.append(vector)
        for index, (group, centroid) in enumerate(zip(groups, centroids, strict=True)):
            representative = max(
                group,
                key=lambda chunk: (
                    importance.get(chunk.importance, 0),
                    _cosine(tuple(chunk.vector), tuple(centroid)),
                    -chunk.ordinal,
                ),
            )
            clusters.append(
                LocalCluster(
                    id=f"{source_revision}:cluster:{index}",
                    source_revision=source_revision,
                    label=representative.description,
                    centroid=tuple(centroid),
                    chunk_ids=tuple(chunk.id for chunk in group),
                )
            )
    return clusters


def _build_experimental_local_clusters(
    chunks: list[LocalChunk], *, algorithm: str
) -> list[LocalCluster]:
    """Build clusters from content embeddings using an experiment algorithm."""
    grouped: dict[str, list[LocalChunk]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk.source_revision, []).append(chunk)
    clusters: list[LocalCluster] = []
    importance = {"core": 3, "supporting": 2, "boilerplate": 1}
    for source_revision, source_chunks in grouped.items():
        vectors = [list(chunk.vector) for chunk in source_chunks]
        model_vectors, labels = _experimental_cluster_labels(vectors, algorithm=algorithm)
        grouped_indices: dict[object, list[int]] = {}
        for index, label in enumerate(labels):
            # HDBSCAN labels -1 as noise. Keep every noise point as a singleton
            # cluster so local retrieval never drops an otherwise valid chunk.
            key: object = ("noise", index) if label == -1 else int(label)
            grouped_indices.setdefault(key, []).append(index)
        ordered_groups = sorted(grouped_indices.values(), key=lambda indices: indices[0])
        for index, member_indices in enumerate(ordered_groups):
            group = [source_chunks[member_index] for member_index in member_indices]
            centroid = [
                sum(model_vectors[member_index][dimension] for member_index in member_indices)
                / len(member_indices)
                for dimension in range(len(model_vectors[0]))
            ]
            representative = max(
                group,
                key=lambda chunk: (
                    importance.get(chunk.importance, 0),
                    _cosine(tuple(chunk.vector), tuple(centroid)),
                    -chunk.ordinal,
                ),
            )
            clusters.append(
                LocalCluster(
                    id=f"{source_revision}:cluster:{index}",
                    source_revision=source_revision,
                    label=representative.description,
                    centroid=tuple(centroid),
                    chunk_ids=tuple(chunk.id for chunk in group),
                )
            )
    logger.info(
        "Local experimental clustering complete scope=system operation_id=local_lab "
        "algorithm=%s chunk_count=%s cluster_count=%s",
        algorithm,
        len(chunks),
        len(clusters),
    )
    return clusters


def _experimental_cluster_labels(
    vectors: list[list[float]], *, algorithm: str
) -> tuple[list[list[float]], list[int]]:
    """Run the requested sklearn experiment with its fixed research parameters."""
    if len(vectors) == 1:
        return vectors, [0]
    if algorithm == "agglomerative":
        labels = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=0.30,
            compute_full_tree=True,
            compute_distances=True,
        ).fit_predict(vectors)
        return vectors, [int(label) for label in labels]
    if algorithm == "hdbscan":
        normalized_vectors = normalize(vectors, copy=True).tolist()
        labels = HDBSCAN(
            min_cluster_size=3,
            min_samples=2,
            metric="euclidean",
            cluster_selection_method="leaf",
        ).fit_predict(normalized_vectors)
        return normalized_vectors, [int(label) for label in labels]
    raise ValueError(f"unsupported_experimental_cluster_algorithm:{algorithm}")


def _sort_chunks(chunks: list[LocalChunk]) -> list[LocalChunk]:
    return sorted(chunks, key=lambda chunk: (chunk.source_revision, chunk.ordinal))


def _local_reranker_text(chunk: LocalChunk) -> str:
    """Give the cross-encoder local card metadata plus chunk evidence."""
    heading = chunk.section_topic or " > ".join(chunk.section_path)
    topics = ", ".join(chunk.topics)
    return (
        f"Heading: {heading}\n"
        f"Topics: {topics}\n"
        f"Description: {chunk.description}\n"
        f"Chunk: {chunk.text}"
    )


def _local_chunk_payload(chunk: dict[str, Any]) -> dict[str, Any]:
    """Normalize current and legacy local-index chunks to production metadata."""
    source_path = str(chunk["source_path"])
    source_name = Path(source_path).stem
    section_path = tuple(chunk["section_path"])
    root_heading = next((heading.strip() for heading in section_path if heading.strip()), None)
    document_title = chunk.get("document_title") or (
        f"{source_name} — {root_heading}" if root_heading else source_name
    )
    section_topic = chunk.get("section_topic") or " > ".join(
        section_path or (document_title,)
    )
    return {
        **chunk,
        "source_name": source_name,
        "section_path": section_path,
        "coverage_roles": tuple(chunk.get("coverage_roles", ())),
        "topics": tuple(chunk.get("topics", ())),
        "has_equation": bool(chunk.get("has_equation", False)),
        "has_table": bool(chunk.get("has_table", False)),
        "document_title": document_title,
        "section_topic": section_topic,
    }


def _normalize_local_metadata(value: str | None) -> str:
    """Normalize local card metadata using production's exact-match semantics."""
    return " ".join((value or "").casefold().split())



def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if not left or len(left) != len(right):
        return -1.0
    denominator = (
        sum(value * value for value in left) ** 0.5 * sum(value * value for value in right) ** 0.5
    )
    return (
        sum(a * b for a, b in zip(left, right, strict=True)) / denominator if denominator else -1.0
    )


def _proposal_payload(proposal: GeneratedProposal) -> dict[str, object]:
    payload = asdict(proposal)
    payload["source_refs"] = list(proposal.source_refs)
    payload["patches"] = [asdict(patch) for patch in proposal.patches]
    return payload


def _expand_paths(paths: Iterable[Path]) -> list[Path]:
    expanded: list[Path] = []
    for path in paths:
        if path.is_dir():
            expanded.extend(item for item in sorted(path.rglob("*")) if item.is_file())
        elif path.is_file():
            expanded.append(path)
        else:
            raise FileNotFoundError(path)
    return expanded


def _mime_type(path: Path) -> str:
    if path.suffix.casefold() in {".md", ".markdown"}:
        return "text/markdown"
    if path.suffix.casefold() in {".txt", ".text"}:
        return "text/plain"
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def _chunk_id(path: Path, ordinal: int) -> str:
    digest = hashlib.sha256(f"{path.resolve()}:{ordinal}".encode()).hexdigest()[:12]
    return f"chunk-{digest}"


def _file_revision(path: Path) -> str:
    stat = path.stat()
    return f"local-{stat.st_mtime_ns}-{stat.st_size}"


def _load_ocr_cache(path: Path, raw: bytes) -> ExtractedDocument | None:
    """Return a matching OCR cache entry, treating malformed entries as misses."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload["format_version"] != OCR_CACHE_FORMAT_VERSION
            or payload["source_checksum"] != hashlib.sha256(raw).hexdigest()
            or payload["extractor_version"] != LLAMA_PARSE_EXTRACTOR_VERSION
        ):
            return None
        document = payload["document"]
        return ExtractedDocument(
            extractor_name=document["extractor_name"],
            extractor_version=document["extractor_version"],
            text=document["text"],
            sections=tuple(
                ExtractedSection(
                    path=tuple(section["path"]),
                    text=section["text"],
                    line_start=section["line_start"],
                    line_end=section["line_end"],
                    character_start=section["character_start"],
                    character_end=section["character_end"],
                    page_start=section.get("page_start"),
                    page_end=section.get("page_end"),
                )
                for section in document["sections"]
            ),
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _write_ocr_cache(path: Path, raw: bytes, document: ExtractedDocument) -> None:
    """Atomically persist derived OCR text before later local stages can fail."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": OCR_CACHE_FORMAT_VERSION,
        "source_checksum": hashlib.sha256(raw).hexdigest(),
        "extractor_version": LLAMA_PARSE_EXTRACTOR_VERSION,
        "document": asdict(document),
    }
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.stem}-",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        json.dump(payload, temporary_file, ensure_ascii=False)
        temporary_file.write("\n")
        temporary_path = Path(temporary_file.name)
    temporary_path.replace(path)


def _groq_card_cache_key(
    *, provider_name: str, models: tuple[str, ...], chunk: dict[str, object]
) -> str:
    cache_input = json.dumps(
        {
            "format_version": GROQ_CARD_CACHE_FORMAT_VERSION,
            "provider_name": provider_name,
            "models": models,
            "chunk": {
                "heading": chunk.get("heading"),
                "text": chunk.get("text"),
                "document_outline": chunk.get("document_outline"),
            },
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(cache_input.encode("utf-8")).hexdigest()


def _load_groq_card_cache(
    path: Path, cache_key: str, chunk: dict[str, object]
) -> dict[str, object] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        card = payload["card"]
        if (
            payload["format_version"] != GROQ_CARD_CACHE_FORMAT_VERSION
            or payload["cache_key"] != cache_key
            or not isinstance(card, dict)
        ):
            return None
        return {"chunk_id": str(chunk["chunk_id"]), **card}
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _write_groq_card_cache(
    path: Path,
    cache_key: str,
    chunk: dict[str, object],
    card: dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": GROQ_CARD_CACHE_FORMAT_VERSION,
        "cache_key": cache_key,
        "card": {key: value for key, value in card.items() if key != "chunk_id"},
    }
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.stem}-",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        json.dump(payload, temporary_file, ensure_ascii=False)
        temporary_file.write("\n")
        temporary_path = Path(temporary_file.name)
    temporary_path.replace(path)


def _groq_retry_delay(error: Exception, attempt: int) -> int:
    retry_after_seconds = getattr(error, "retry_after_seconds", None)
    if isinstance(retry_after_seconds, int) and retry_after_seconds > 0:
        return retry_after_seconds
    return min(300, 5 * (2 ** min(attempt, 6)))


def _safe_note_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._ -]+", "-", name).strip(" .-") or "Untitled"
    return stem if stem.casefold().endswith(".md") else f"{stem}.md"


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run AI Notes ingestion locally without Drive or a DB."
    )
    parser.add_argument("action", choices=("inspect", "create", "update", "evaluate"))
    parser.add_argument("sources", nargs="*", type=Path, help="Files or folders to ingest.")
    parser.add_argument(
        "--knowledge-base",
        type=Path,
        help="Reuse an inspect-generated knowledge-base.json without re-ingesting sources.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(".local/lab-output"))
    parser.add_argument(
        "--ocr-cache-dir",
        type=Path,
        help="Persist PDF OCR results here; defaults to <output-dir>/ocr-cache.",
    )
    parser.add_argument(
        "--groq-card-cache-dir",
        type=Path,
        help="Persist successful Groq card batches here; defaults to <output-dir>/groq-card-cache.",
    )
    parser.add_argument(
        "--skip-cards",
        action="store_true",
        help=(
            "Cluster local embeddings without LLM cards; headings label clusters and chunks "
            "are supporting."
        ),
    )
    parser.add_argument(
        "--cluster-algorithm",
        choices=LOCAL_CLUSTER_ALGORITHMS,
        default="production",
        help=(
            "Cluster policy for local reports and retrieval: production preserves the current "
            "hybrid policy; agglomerative and hdbscan run the fixed experiments."
        ),
    )
    parser.add_argument(
        "--cluster-similarity-threshold",
        type=float,
        default=0.72,
        help="Minimum hybrid similarity for the default production clustering policy.",
    )
    parser.add_argument(
        "--embedding-model",
        type=Path,
        default=Path(".local/models/huggingface/BAAI-bge-small-en-v1.5"),
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=8,
        help="Chunks embedded per local model call; use 8 for an 8 GB machine.",
    )
    parser.add_argument("--prompt")
    parser.add_argument(
        "--dataset",
        type=Path,
        help="Frozen retrieval/router CSV used by the evaluate action.",
    )
    parser.add_argument(
        "--chunk-catalog",
        type=Path,
        help="Chunk CSV used to validate expected IDs for the evaluate action.",
    )
    parser.add_argument(
        "--evaluation-output",
        type=Path,
        help="Separate CSV result path for the evaluate action.",
    )
    parser.add_argument(
        "--debug-output",
        type=Path,
        help="Optional HTML debugger output for the evaluate action.",
    )
    parser.add_argument(
        "--retrieval-limit",
        type=int,
        help="Override per-case chunks; defaults to max(8, expected chunk count).",
    )
    parser.add_argument(
        "--router-batch-size",
        type=int,
        default=12,
        help="Evaluation cases included in each LLM router request.",
    )
    parser.add_argument(
        "--router-response-file",
        type=Path,
        help=(
            "Replay router decisions from a saved llm_api_response.json or "
            "llm_api_transcript.jsonl without calling a provider."
        ),
    )
    parser.add_argument(
        "--provider",
        choices=("groq",),
        default="groq",
        help="Model provider for the lab; Groq mirrors production and is the default.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env.production"),
        help="Environment file for the Groq key and production model settings.",
    )
    parser.add_argument("--notes-dir", type=Path, default=Path(".local/lab-notes"))
    parser.add_argument("--target-note", type=Path)
    parser.add_argument(
        "--source-path",
        type=Path,
        action="append",
        default=[],
        help=(
            "Limit create evidence to this indexed file or directory; "
            "repeat to select more sources."
        ),
    )
    parser.add_argument(
        "--create-evidence-batch-characters",
        type=int,
        default=40_000,
        help="Production-equivalent maximum characters per create evidence draft.",
    )
    parser.add_argument(
        "--apply", action="store_true", help="Apply the proposal to local Markdown after review."
    )
    return parser


async def _main_async(args: argparse.Namespace) -> int:
    if args.knowledge_base and args.sources:
        raise ValueError("local_knowledge_base_cannot_be_combined_with_sources")
    if not args.knowledge_base and not args.sources:
        raise ValueError("local_lab_requires_sources_or_knowledge_base")
    if args.embedding_batch_size < 1:
        raise ValueError("local_embedding_batch_size_must_be_positive")
    if args.create_evidence_batch_characters < 1:
        raise ValueError("local_create_evidence_batch_characters_must_be_positive")
    if args.action == "evaluate":
        if not args.knowledge_base:
            raise ValueError("local_evaluate_requires_knowledge_base")
        if not args.dataset or not args.chunk_catalog or not args.evaluation_output:
            raise ValueError("local_evaluate_requires_dataset_catalog_and_output")
        if args.retrieval_limit is not None and args.retrieval_limit < 1:
            raise ValueError("local_retrieval_limit_must_be_positive")
        if args.router_batch_size < 1:
            raise ValueError("local_router_batch_size_must_be_positive")
        from evaluation.router_retrieval_evaluation import evaluate_dataset

        encoder = SentenceTransformerEmbeddingEncoder(args.embedding_model)
        settings = Settings(_env_file=args.env_file)
        reranker = CrossEncoderChunkReranker(settings.create_cross_encoder_model_path)
        if args.router_response_file:
            from evaluation.router_retrieval_evaluation import load_replay_router_provider

            approved_router_provider = load_replay_router_provider(args.router_response_file)
        else:
            _, router_provider = _lab_providers(args, settings)
            approval_file = Path(".local/llm_api_content.json")
            approved_router_provider = LocalApprovedGenerativeAiProvider(
                router_provider,
                approval_file,
                api_keys=_configured_provider_keys(settings),
            )
        results = await evaluate_dataset(
            dataset_path=args.dataset,
            knowledge_base_path=args.knowledge_base,
            chunk_catalog_path=args.chunk_catalog,
            output_path=args.evaluation_output,
            encoder=encoder,
            provider=approved_router_provider,
            retrieval_limit=args.retrieval_limit,
            router_batch_size=args.router_batch_size,
            debug_output_path=args.debug_output,
            reranker=reranker,
            rerank_retention_fraction=settings.create_rerank_retention_fraction,
            topic_reranker_max_ratio=settings.create_topic_reranker_max_ratio,
        )
        router_matches = sum(
            row["query_router_accuracy"] == "1.000000" for row in results
        )
        print(
            f"Wrote local retrieval/router evaluation: {args.evaluation_output} "
            f"(router accuracy {router_matches}/{len(results)})"
        )
        return 0
    settings = Settings(_env_file=args.env_file)
    encoder = SentenceTransformerEmbeddingEncoder(args.embedding_model)
    card_provider, proposal_provider = _lab_providers(args, settings)
    approval_file = Path(".local/llm_api_content.json")
    if isinstance(card_provider, SequentialChunkCardProvider):
        card_provider = SequentialChunkCardProvider(
            [
                LocalApprovedChunkCardProvider(provider, approval_file)
                for provider in card_provider.providers
            ]
        )
    else:
        card_provider = LocalApprovedChunkCardProvider(card_provider, approval_file)
    proposal_provider = LocalApprovedGenerativeAiProvider(
        proposal_provider,
        approval_file,
        api_keys=_configured_provider_keys(settings),
    )
    if args.knowledge_base:
        if args.action == "inspect":
            raise ValueError("local_inspect_requires_sources")
        lab = LocalKnowledgeLab.load_knowledge_base(
            args.knowledge_base,
            encoder=encoder,
            card_provider=card_provider,
            cluster_algorithm=args.cluster_algorithm,
            cluster_similarity_threshold=args.cluster_similarity_threshold,
        )
        lab.rebuild_clusters()
        print(f"Loaded local knowledge base: {args.knowledge_base}")
    else:
        lab = LocalKnowledgeLab(
            encoder=encoder,
            card_provider=card_provider,
            embedding_batch_size=args.embedding_batch_size,
            converter=LlamaParseDocumentConverter(
                api_key=(
                    settings.llama_parse_api_key.get_secret_value()
                    if settings.llama_parse_api_key
                    else None
                ),
                language=settings.llama_parse_language,
            ),
            ocr_cache_dir=args.ocr_cache_dir or args.output_dir / "ocr-cache",
            groq_card_cache_dir=(args.groq_card_cache_dir or args.output_dir / "groq-card-cache"),
            skip_cards=args.skip_cards,
            cluster_algorithm=args.cluster_algorithm,
            cluster_similarity_threshold=args.cluster_similarity_threshold,
        )
        await lab.ingest(args.sources)
        lab.write_report(args.output_dir)
    if args.action == "inspect":
        print(f"Wrote local card report and knowledge base: {args.output_dir}")
        return 0
    if not args.prompt:
        raise ValueError("local_note_actions_require_prompt")
    if args.source_path and args.action != "create":
        raise ValueError("local_source_path_selection_requires_create")
    if args.action == "update" and args.target_note is None:
        raise ValueError("local_update_requires_target_note")
    route = AssistantRoute.CREATE_NOTE if args.action == "create" else AssistantRoute.UPDATE_NOTE
    result = await run_note_action(
        lab=lab,
        route=route,
        prompt=args.prompt,
        provider=proposal_provider,
        output_dir=args.output_dir,
        notes_dir=args.notes_dir,
        target_note=getattr(args, "target_note", None),
        source_paths=args.source_path or None,
        apply=args.apply,
        create_evidence_batch_characters=args.create_evidence_batch_characters,
        create_reranker=(
            CrossEncoderChunkReranker(settings.create_cross_encoder_model_path)
            if route == AssistantRoute.CREATE_NOTE
            else None
        ),
        create_rerank_retention_fraction=settings.create_rerank_retention_fraction,
    )
    print(f"Wrote local note artifact: {result}")
    return 0


def _lab_providers(
    args: argparse.Namespace,
    settings: Settings,
    quota_state_path: Path = Path(".local/llm_quota_state.json"),
) -> tuple[ChunkCardProvider, GenerativeAiProvider]:
    """Create the production card-fallback chain for the local lab."""
    groq_key = settings.groq_api_key.get_secret_value() if settings.groq_api_key else None
    if not any(
        (
            groq_key,
            settings.gemini_api_key,
            settings.nvidia_nim_api_key,
            settings.openrouter_api_key,
        )
    ):
        raise ValueError("local_lab_requires_provider_api_key")
    providers: list[object] = []
    if settings.gemini_api_key:
        from ai_notes.integrations.gemini_chunk_cards import GeminiChunkCardProvider

        # Keep each model as a sequential provider so the local approval gate runs
        # before every fallback model's actual HTTP request.
        providers.extend(
            GeminiChunkCardProvider(
                api_key=settings.gemini_api_key.get_secret_value(),
                models=[model],
                tokens_per_minute=settings.gemini_ingestion_tokens_per_minute,
                requests_per_minute=settings.gemini_ingestion_requests_per_minute,
                requests_per_day=settings.gemini_ingestion_requests_per_day,
                target_input_tokens=settings.gemini_ingestion_target_input_tokens,
                output_tokens_per_chunk=settings.groq_ingestion_output_tokens_per_chunk,
            )
            for model in settings.gemini_ingestion_models
        )
    if settings.nvidia_nim_api_key:
        providers.extend(
            GroqChunkCardProvider(
                api_key=settings.nvidia_nim_api_key.get_secret_value(),
                models=[model],
                base_url=settings.nvidia_ingestion_base_url,
                timeout_seconds=settings.groq_timeout_seconds,
                tokens_per_minute=settings.nvidia_ingestion_tokens_per_minute,
                tokens_per_day=10**12,
                requests_per_minute=settings.nvidia_ingestion_requests_per_minute,
                requests_per_day=settings.nvidia_ingestion_requests_per_day,
                output_tokens_per_chunk=settings.groq_ingestion_output_tokens_per_chunk,
                target_input_tokens=settings.nvidia_ingestion_target_input_tokens,
                provider_name="nvidia_nim",
            )
            for model in settings.nvidia_ingestion_models
        )
    if settings.openrouter_api_key:
        providers.extend(
            GroqChunkCardProvider(
                api_key=settings.openrouter_api_key.get_secret_value(),
                models=[model],
                base_url=settings.openrouter_ingestion_base_url,
                timeout_seconds=settings.groq_timeout_seconds,
                tokens_per_minute=settings.openrouter_ingestion_tokens_per_minute,
                tokens_per_day=10**12,
                requests_per_minute=settings.openrouter_ingestion_requests_per_minute,
                requests_per_day=settings.openrouter_ingestion_requests_per_day,
                output_tokens_per_chunk=settings.groq_ingestion_output_tokens_per_chunk,
                target_input_tokens=settings.openrouter_ingestion_target_input_tokens,
                provider_name="openrouter",
            )
            for model in settings.openrouter_ingestion_models
        )
    if groq_key:
        providers.append(
            GroqChunkCardProvider(
                api_key=groq_key,
                models=settings.groq_ingestion_models,
                base_url=settings.groq_base_url,
                timeout_seconds=settings.groq_timeout_seconds,
                tokens_per_minute=settings.groq_free_tokens_per_minute,
                tokens_per_day=settings.groq_free_tokens_per_day,
                requests_per_minute=settings.groq_free_requests_per_minute,
                requests_per_day=settings.groq_free_requests_per_day,
                output_tokens_per_chunk=settings.groq_ingestion_output_tokens_per_chunk,
            )
        )
    for provider in providers:
        if provider.__class__.__name__ == "GeminiChunkCardProvider":
            provider.provider_name = "gemini"
        elif getattr(provider, "base_url", "") == settings.nvidia_ingestion_base_url.rstrip("/"):
            provider.provider_name = "nvidia_nim"
        elif (
            getattr(provider, "base_url", "")
            == settings.openrouter_ingestion_base_url.rstrip("/")
        ):
            provider.provider_name = "openrouter"
    proposal_providers: list[LangChainGenerativeAiProvider] = []
    for provider_name, key, models, base_url, context_tokens, tokens_per_minute in (
        (
            "groq", groq_key, settings.groq_models, settings.groq_base_url,
            131_072, settings.groq_free_tokens_per_minute,
        ),
        (
            "nvidia_nim",
            settings.nvidia_nim_api_key.get_secret_value()
            if settings.nvidia_nim_api_key else None,
            settings.nvidia_ingestion_models, settings.nvidia_ingestion_base_url,
            131_072, settings.nvidia_ingestion_tokens_per_minute,
        ),
        (
            "openrouter",
            settings.openrouter_api_key.get_secret_value()
            if settings.openrouter_api_key else None,
            settings.openrouter_ingestion_models, settings.openrouter_ingestion_base_url,
            131_072, settings.openrouter_ingestion_tokens_per_minute,
        ),
        (
            "gemini",
            settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None,
            settings.gemini_ingestion_models,
            "https://generativelanguage.googleapis.com/v1beta/openai",
            1_000_000, settings.gemini_ingestion_tokens_per_minute,
        ),
    ):
        if key:
            proposal_providers.extend(
                LangChainGenerativeAiProvider(
                    config=LangChainModelConfig(
                        provider=provider_name,
                        model=model,
                        base_url=base_url,
                        timeout_seconds=settings.groq_timeout_seconds,
                        max_completion_tokens=settings.assistant_max_completion_tokens,
                        context_window_tokens=settings.assistant_context_window_for(
                            provider=provider_name,
                            model=model,
                            default=context_tokens,
                        ),
                        tokens_per_minute=tokens_per_minute,
                    )
                )
                for model in models
            )
    return (
        SequentialChunkCardProvider(
            [
                LocalPersistedQuotaProvider(provider, quota_state_path)
                for provider in providers
            ]
        ),
        BestFitGenerativeAiProvider(proposal_providers),
    )


def _configured_provider_keys(settings: Settings) -> dict[str, str]:
    """Return local-lab provider credentials for one request-scoped dispatch."""
    configured = {
        "groq": settings.groq_api_key,
        "gemini": settings.gemini_api_key,
        "nvidia_nim": settings.nvidia_nim_api_key,
        "openrouter": settings.openrouter_api_key,
    }
    return {
        provider: credential.get_secret_value()
        for provider, credential in configured.items()
        if credential is not None
    }


def main() -> None:
    # Local-lab runs outside the API/worker process, so it owns its console logging.
    configure_logging("INFO")
    args = _parser().parse_args()
    raise SystemExit(asyncio.run(_main_async(args)))


if __name__ == "__main__":
    main()
