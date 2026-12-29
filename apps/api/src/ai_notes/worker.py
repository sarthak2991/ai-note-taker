"""Durable, wakeable worker for Drive-backed ingestion jobs.

Run separately from the HTTP API with ``python -m ai_notes.worker``. The worker
reads only durable job references, obtains a backend-only OAuth token, and never
stores source file bytes in the database.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol
from uuid import uuid4

from ai_kit.documents import (
    GOOGLE_DOCUMENT_MIME_TYPE,
    checksum,
    DocumentConversionAuthenticationError,
    DocumentConversionError,
    DocumentConversionRetryableError,
    DocumentConversionUnavailableError,
    LlamaParseDocumentConverter,
    MarkdownDocumentConverter,
    llamaparse_tier_from_extractor_version,
)
from ai_kit.embeddings import SentenceTransformerEmbeddingEncoder
from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai_notes.core.config import Settings, get_settings
from ai_notes.core.logging import configure_logging
from ai_notes.core.security import TokenCipher
from ai_notes.db.models import (
    Attachment,
    ContentExtraction,
    ExtractionJob,
    Note,
    NoteVersion,
    User,
)
from ai_notes.db.session import session_factory
from ai_notes.integrations.gemini_chunk_cards import GeminiChunkCardProvider
from ai_notes.integrations.google_drive import DriveItem, GoogleDriveError, GoogleDriveGateway
from ai_notes.services.conversation_store import is_conversation_file
from ai_notes.integrations.groq_chunk_cards import (
    ChunkCardQuotaError,
    GroqChunkCardProvider,
    ProviderAuthenticationError,
)
from ai_notes.services.ai_credentials import (
    GEMINI_PROVIDER,
    NVIDIA_NIM_PROVIDER,
    OPENROUTER_PROVIDER,
    AiCredentialService,
)
from ai_notes.services.chunk_cards import ChunkCardService
from ai_notes.services.ingestion import (
    INGESTION_WAKE_CHANNEL,
    IngestionCredentialError,
    IngestionService,
    SourceRevisionSupersededError,
)
from ai_notes.services.onboarding import OnboardingError, OnboardingService
from ai_notes.services.retrieval import ChunkEmbeddingService
from ai_notes.services.best_fit_chunk_cards import BestFitChunkCardProvider

logger = logging.getLogger(__name__)

_RETRYABLE_HTTP_STATUS_CODES = {408, 500, 502, 503, 504}
_NON_RETRYABLE_HTTP_STATUS_CODES = {400, 401, 403, 429}
_HTTP_STATUS_PATTERN = re.compile(r"(?:\b(?:status|status_code)\D+|\()([45]\d{2})\b")


class WorkerWakeQueue(Protocol):
    """Signals newly committed jobs without replacing durable queue reads."""

    async def open(self) -> None: ...

    async def wait(self, timeout_seconds: float) -> None: ...

    async def close(self) -> None: ...


class PostgresWakeQueue:
    """A dedicated LISTEN connection for transaction-safe ingestion wake-ups."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url.replace("postgresql+asyncpg://", "postgresql://", 1)
        self._event = asyncio.Event()
        self._connection: object | None = None

    async def open(self) -> None:
        import asyncpg

        self._connection = await asyncpg.connect(self.database_url)
        await self._connection.add_listener(INGESTION_WAKE_CHANNEL, self._on_notification)
        logger.info("Ingestion wake listener ready scope=system operation_id=worker")

    def _on_notification(self, *_: object) -> None:
        self._event.set()

    async def wait(self, timeout_seconds: float) -> None:
        try:
            await asyncio.wait_for(self._event.wait(), timeout=max(0.0, timeout_seconds))
        except TimeoutError:
            pass
        finally:
            self._event.clear()

    async def close(self) -> None:
        if self._connection is not None:
            await self._connection.close()
            self._connection = None


def _exception_status_codes(error: BaseException) -> set[int]:
    statuses: set[int] = set()
    pending: list[BaseException | None] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        status_code = getattr(current, "status_code", None)
        if isinstance(status_code, int):
            statuses.add(status_code)
        response_status = getattr(getattr(current, "response", None), "status_code", None)
        if isinstance(response_status, int):
            statuses.add(response_status)
        match = _HTTP_STATUS_PATTERN.search(str(current))
        if match:
            statuses.add(int(match.group(1)))
        pending.extend((current.__cause__, current.__context__))
    return statuses


def _is_retryable_error(error: BaseException) -> bool:
    statuses = _exception_status_codes(error)
    if statuses & _NON_RETRYABLE_HTTP_STATUS_CODES:
        return False
    if statuses & _RETRYABLE_HTTP_STATUS_CODES:
        return True
    if isinstance(
        error,
        (
            GoogleDriveError,
            OnboardingError,
            DocumentConversionRetryableError,
            DocumentConversionUnavailableError,
        ),
    ):
        return True
    return isinstance(error, (ConnectionError, RuntimeError, TimeoutError, asyncio.TimeoutError))

ChunkCardServiceFactory = Callable[[AsyncSession, User, str], Awaitable[ChunkCardService | None]]
DocumentConverterFactory = Callable[
    [AsyncSession, User, str, ExtractionJob], Awaitable[MarkdownDocumentConverter]
]


@dataclass(frozen=True)
class _JobSource:
    user: User
    drive_file_id: str


class ExtractionWorker:
    """Claim and process one idempotent extraction job at a time."""

    def __init__(
        self,
        *,
        sessions: async_sessionmaker[AsyncSession],
        onboarding: OnboardingService,
        ingestion: IngestionService,
        chunk_card_service_factory: ChunkCardServiceFactory | None = None,
        document_converter_factory: DocumentConverterFactory | None = None,
        drive: GoogleDriveGateway | None = None,
        poll_seconds: float = 180.0,
        deferred_poll_seconds: float = 300.0,
        lease_seconds: int = 900,
        max_attempts: int = 2,
        wake_queue: WorkerWakeQueue | None = None,
    ) -> None:
        self.sessions = sessions
        self.onboarding = onboarding
        self.ingestion = ingestion
        self.chunk_card_service_factory = chunk_card_service_factory
        self.document_converter_factory = document_converter_factory
        self.drive = drive or onboarding.drive_gateway
        self.poll_seconds = poll_seconds
        self.deferred_poll_seconds = deferred_poll_seconds
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self.wake_queue = wake_queue
        self._stopping = False

    async def run_once(self) -> bool:
        """Process one available job, returning whether a job was claimed."""
        job_id = await self._claim_next()
        if job_id is None:
            return False
        await self._process(job_id)
        return True

    async def run_forever(self) -> None:
        """Run until cancelled, waking on committed jobs with a durable fallback."""
        logger.info("Ingestion worker started scope=system operation_id=worker")
        consecutive_failures = 0
        if self.wake_queue:
            try:
                await self.wake_queue.open()
            except Exception as error:
                logger.warning(
                    "Ingestion wake listener unavailable scope=system operation_id=worker error_type=%s",
                    type(error).__name__,
                )
                self.wake_queue = None
        try:
            while not self._stopping:
                try:
                    processed = await self.run_once()
                    consecutive_failures = 0
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    consecutive_failures += 1
                    delay = min(30.0, 2 ** min(consecutive_failures - 1, 5))
                    operation_id = str(uuid4())
                    logger.exception(
                        "Ingestion worker loop failed scope=system operation_id=%s "
                        "error_type=%s retry_seconds=%s",
                        operation_id,
                        type(error).__name__,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                if not processed and not self._stopping:
                    delay = await self._idle_sleep_seconds()
                    if self.wake_queue:
                        try:
                            await self.wake_queue.wait(delay)
                        except Exception as error:
                            logger.warning(
                                "Ingestion wake listener lost scope=system operation_id=worker "
                                "error_type=%s",
                                type(error).__name__,
                            )
                            await self.wake_queue.close()
                            self.wake_queue = None
                            await asyncio.sleep(delay)
                    else:
                        await asyncio.sleep(delay)
        finally:
            if self.wake_queue:
                await self.wake_queue.close()

    def stop(self) -> None:
        self._stopping = True

    async def _idle_sleep_seconds(self) -> float:
        if self.sessions is None:
            return self.poll_seconds
        now = datetime.now(UTC)
        async with self.sessions() as session:
            next_available = await session.scalar(
                select(func.min(ExtractionJob.available_at)).where(
                    ExtractionJob.status.in_(
                        ("pending", "failed_retryable", "waiting_ai_quota")
                    )
                )
            )
        if next_available is None:
            return self.poll_seconds
        if next_available.tzinfo is None:
            next_available = next_available.replace(tzinfo=UTC)
        seconds_until_next = (next_available - now).total_seconds()
        if seconds_until_next <= 0:
            return self.poll_seconds
        return min(self.deferred_poll_seconds, seconds_until_next)

    async def _claim_next(self) -> str | None:
        now = datetime.now(UTC)
        lease_expired = now - timedelta(seconds=self.lease_seconds)
        async with self.sessions() as session:
            job = await session.scalar(
                select(ExtractionJob)
                .where(
                    or_(
                        and_(
                            ExtractionJob.status.in_(
                                ("pending", "failed_retryable", "waiting_ai_quota")
                            ),
                            ExtractionJob.available_at <= now,
                        ),
                        and_(
                            ExtractionJob.status == "extracting",
                            ExtractionJob.claimed_at.is_not(None),
                            ExtractionJob.claimed_at <= lease_expired,
                        ),
                    )
                )
                .order_by(ExtractionJob.available_at, ExtractionJob.created_at)
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            if job is None:
                return None
            if job.attempt_count >= self.max_attempts:
                job.status = "failed_permanent"
                job.error_code = "retry_exhausted"
                job.completed_at = now
                await session.commit()
                logger.warning("Extraction retries exhausted scope=system operation_id=%s", job.id)
                return None
            job.status = "extracting"
            job.claimed_at = now
            job.attempt_count += 1
            job.error_code = None
            await session.commit()
            logger.info("Extraction job claimed scope=system operation_id=%s", job.id)
            return job.id

    async def _process(self, job_id: str) -> None:
        async with self.sessions() as session:
            job = await session.get(ExtractionJob, job_id)
            if job is None or job.status != "extracting":
                return
            workspace_id = job.workspace_id
            log_job_id = job.id
            actor_email: str | None = None
            try:
                source = await self._source(session, job)
                if source is None:
                    await self._fail_permanently(session, job, "source_not_found", actor_email=None)
                    return
                actor_email = source.user.email.strip().casefold()
                await self._ensure_database_revision(session, job, stage="preflight")
                token = await self.onboarding.get_drive_access_token(session, user=source.user)
                try:
                    item = await self.drive.get_item(token, source.drive_file_id)
                except GoogleDriveError as error:
                    if 404 in _exception_status_codes(error):
                        raise SourceRevisionSupersededError(
                            "metadata_lookup", "source_not_found_or_inaccessible"
                        ) from error
                    raise
                if is_conversation_file(item):
                    await self._fail_permanently(session, job, "conversation_file_excluded", actor_email)
                    return
                if item.trashed:
                    raise SourceRevisionSupersededError("metadata_lookup", "source_trashed")
                if item.mime_type != job.mime_type:
                    raise SourceRevisionSupersededError("metadata_lookup", "mime_type_changed")
                checkpoint_getter = getattr(self.ingestion, "get_resumable_checkpoint", None)
                checkpoint = (
                    await checkpoint_getter(session, job)
                    if callable(checkpoint_getter)
                    else None
                )
                try:
                    raw = (
                        (await self.drive.get_google_document_markdown(token, item.id)).encode("utf-8")
                        if item.mime_type == GOOGLE_DOCUMENT_MIME_TYPE
                        else await self.drive.download(token, item.id)
                    )
                except GoogleDriveError as error:
                    if 404 in _exception_status_codes(error):
                        raise SourceRevisionSupersededError(
                            "download", "source_not_found_or_inaccessible"
                        ) from error
                    raise
                if job.source_checksum is not None and checksum(raw) != job.source_checksum:
                    raise SourceRevisionSupersededError("checksum", "source_checksum_mismatch")
                if job.source_checksum is None:
                    await self._record_legacy_source_checksum(session, job, checksum(raw))
                await self._ensure_database_revision(session, job, stage="download")
                has_reusable_content = getattr(self.ingestion, "has_reusable_content", None)
                reusable = bool(
                    raw is not None
                    and callable(has_reusable_content)
                    and await has_reusable_content(session, job=job, raw=raw)
                )
                requires_cards_getter = getattr(self.ingestion, "requires_card_generation", None)
                requires_cards = (
                    await requires_cards_getter(session, job)
                    if callable(requires_cards_getter)
                    else False
                )
                chunk_cards = (
                    await self.chunk_card_service_factory(session, source.user, workspace_id)
                    if not reusable and requires_cards and self.chunk_card_service_factory
                    else None
                )
                configured_chunk_cards = getattr(self.ingestion, "chunk_cards", None)
                if (
                    not reusable
                    and requires_cards
                    and chunk_cards is None
                    and configured_chunk_cards is None
                    and self.chunk_card_service_factory is not None
                ):
                    raise IngestionCredentialError("missing_provider_key")
                document_converter = (
                    await self.document_converter_factory(session, source.user, workspace_id, job)
                    if not reusable
                    and checkpoint is None
                    and item.mime_type == "application/pdf"
                    and self.document_converter_factory
                    else None
                )
                extraction = await self.ingestion.index_job(
                    session,
                    job=job,
                    raw=raw,
                    filename=item.name,
                    actor_email=actor_email,
                    chunk_cards=chunk_cards,
                    document_converter=document_converter,
                    defer_source_link=True,
                )
                try:
                    latest_raw = (
                        (await self.drive.get_google_document_markdown(token, item.id)).encode("utf-8")
                        if item.mime_type == GOOGLE_DOCUMENT_MIME_TYPE
                        else await self.drive.download(token, item.id)
                    )
                except GoogleDriveError as error:
                    if 404 in _exception_status_codes(error):
                        raise SourceRevisionSupersededError(
                            "final_download", "source_not_found_or_inaccessible"
                        ) from error
                    raise
                if checksum(latest_raw) != checksum(raw):
                    raise SourceRevisionSupersededError(
                        "finalize", "source_changed_during_processing"
                    )
                await self._ensure_database_revision(session, job, stage="finalize")
                await self.ingestion.publish_source_extraction(
                    session, job=job, extraction=extraction
                )
                await session.commit()
                logger.info(
                    "Extraction job completed workspace_id=%s actor_email=%s job_id=%s",
                    job.workspace_id,
                    actor_email,
                    job.id,
                )
            except SourceRevisionSupersededError as error:
                await session.rollback()
                await session.refresh(job)
                await self.ingestion.discard_resumable_checkpoint(session, job)
                await session.execute(
                    update(ExtractionJob)
                    .where(ExtractionJob.id == log_job_id, ExtractionJob.status == "extracting")
                    .values(
                        status="superseded",
                        error_code="source_content_changed",
                        claimed_at=None,
                        completed_at=datetime.now(UTC),
                    )
                )
                await session.commit()
                logger.info(
                    "Extraction job superseded workspace_id=%s actor_email=%s job_id=%s "
                    "stage=%s reason=%s",
                    workspace_id,
                    actor_email,
                    log_job_id,
                    error.stage,
                    error.reason,
                )
            except IngestionCredentialError as error:
                await self._fail_permanently(session, job, str(error), actor_email)
            except ProviderAuthenticationError:
                await self._fail_permanently(
                    session, job, "provider_authentication_failed", actor_email
                )
            except DocumentConversionAuthenticationError:
                await self._fail_permanently(
                    session, job, "llamaparse_authentication_failed", actor_email
                )
            except ChunkCardQuotaError as error:
                await self._defer_for_ai_quota(session, job, error.retry_after_seconds, actor_email)
            except (DocumentConversionUnavailableError, DocumentConversionRetryableError) as error:
                if _is_retryable_error(error):
                    await self._retry(session, job, "conversion_retryable", actor_email)
                else:
                    await self._fail_permanently(session, job, "request_not_retryable", actor_email)
            except DocumentConversionError:
                await self._fail_permanently(session, job, "conversion_failed", actor_email)
            except ValueError:
                await self._fail_permanently(session, job, "invalid_source", actor_email)
            except (GoogleDriveError, OnboardingError) as error:
                if _is_retryable_error(error):
                    await self._retry(session, job, "drive_unavailable", actor_email)
                else:
                    await self._fail_permanently(session, job, "request_not_retryable", actor_email)
            except Exception as error:
                logger.exception(
                    "Extraction job unexpected failure workspace_id=%s actor_email=%s job_id=%s",
                    job.workspace_id,
                    actor_email or "unknown",
                    job.id,
                )
                if _is_retryable_error(error):
                    await self._retry(session, job, "worker_unexpected_error", actor_email or "unknown")
                else:
                    await self._fail_permanently(session, job, "worker_failure_not_retryable", actor_email)

    async def _source(self, session: AsyncSession, job: ExtractionJob) -> _JobSource | None:
        if job.note_version_id:
            version = await session.get(NoteVersion, job.note_version_id)
            note = await session.get(Note, version.note_id) if version else None
            user = await session.get(User, note.created_by_user_id) if note else None
            return _JobSource(user, note.drive_file_id) if user and note else None
        attachment = await session.get(Attachment, job.attachment_id) if job.attachment_id else None
        user = await session.get(User, attachment.created_by_user_id) if attachment else None
        return _JobSource(user, attachment.drive_file_id) if user and attachment else None

    @staticmethod
    async def _ensure_database_revision(
        session: AsyncSession, job: ExtractionJob, *, stage: str
    ) -> None:
        """Reject jobs whose source bytes have been superseded in Postgres."""
        if job.note_version_id:
            expected = await session.get(NoteVersion, job.note_version_id)
            if expected is None:
                raise SourceRevisionSupersededError(stage, "note_version_missing")
            current = await session.scalar(
                select(NoteVersion)
                .where(NoteVersion.note_id == expected.note_id)
                .order_by(NoteVersion.created_at.desc(), NoteVersion.id.desc())
                .limit(1)
            )
            if current is None:
                raise SourceRevisionSupersededError(stage, "current_note_version_missing")
            if job.source_checksum is not None and current.content_checksum != job.source_checksum:
                if current.id != expected.id:
                    raise SourceRevisionSupersededError(stage, "newer_note_version_checksum_changed")
                raise SourceRevisionSupersededError(stage, "note_version_checksum_mismatch")
            return
        if job.attachment_id:
            attachment = await session.get(Attachment, job.attachment_id)
            current_job = await session.scalar(
                select(ExtractionJob)
                .where(ExtractionJob.attachment_id == job.attachment_id)
                .order_by(ExtractionJob.created_at.desc(), ExtractionJob.id.desc())
                .limit(1)
            )
            if attachment is None:
                raise SourceRevisionSupersededError(stage, "attachment_missing")
            if current_job is None:
                raise SourceRevisionSupersededError(stage, "current_attachment_job_missing")
            if job.source_checksum is not None:
                if current_job.id != job.id and current_job.source_checksum != job.source_checksum:
                    raise SourceRevisionSupersededError(
                        stage, "newer_attachment_job_checksum_changed"
                    )
                if attachment.content_checksum != job.source_checksum:
                    raise SourceRevisionSupersededError(stage, "attachment_checksum_mismatch")
                if current_job.source_checksum != job.source_checksum:
                    raise SourceRevisionSupersededError(
                        stage, "current_attachment_job_checksum_mismatch"
                    )
            return
        raise SourceRevisionSupersededError(stage, "source_reference_absent")

    @staticmethod
    async def _record_legacy_source_checksum(
        session: AsyncSession, job: ExtractionJob, source_checksum: str
    ) -> None:
        """Give pre-migration jobs a source snapshot before paid derivation."""
        job.source_checksum = source_checksum
        if job.note_version_id:
            version = await session.get(NoteVersion, job.note_version_id)
            if version is None:
                return
            current = await session.scalar(
                select(NoteVersion)
                .where(NoteVersion.note_id == version.note_id)
                .order_by(NoteVersion.created_at.desc(), NoteVersion.id.desc())
                .limit(1)
            )
            if current is not None and current.content_checksum is None:
                current.content_checksum = source_checksum
        elif job.attachment_id:
            attachment = await session.get(Attachment, job.attachment_id)
            current_job = await session.scalar(
                select(ExtractionJob)
                .where(ExtractionJob.attachment_id == job.attachment_id)
                .order_by(ExtractionJob.created_at.desc(), ExtractionJob.id.desc())
                .limit(1)
            )
            if attachment is not None and attachment.content_checksum is None:
                attachment.content_checksum = source_checksum
            if current_job is not None and current_job.source_checksum is None:
                current_job.source_checksum = source_checksum

    @staticmethod
    async def _skip_if_already_indexed(
        session: AsyncSession, job: ExtractionJob, *, actor_email: str
    ) -> bool:
        """Complete a duplicate job without fetching Drive or rebuilding derived data."""
        filters = [
            ContentExtraction.source_revision_id == job.source_revision_id,
            ContentExtraction.status == "indexed",
        ]
        if job.note_version_id:
            filters.append(ContentExtraction.note_version_id == job.note_version_id)
        elif job.attachment_id:
            filters.append(ContentExtraction.attachment_id == job.attachment_id)
        else:
            return False
        existing_id = await session.scalar(select(ContentExtraction.id).where(*filters).limit(1))
        if existing_id is None:
            return False
        now = datetime.now(UTC)
        job.status, job.error_code, job.completed_at, job.claimed_at = "indexed", None, now, None
        await session.commit()
        logger.info(
            "Extraction duplicate skipped workspace_id=%s actor_email=%s job_id=%s",
            job.workspace_id,
            actor_email,
            job.id,
        )
        return True

    async def _retry(
        self, session: AsyncSession, job: ExtractionJob, error_code: str, actor_email: str
    ) -> None:
        now = datetime.now(UTC)
        if job.attempt_count >= self.max_attempts:
            await self._fail_permanently(session, job, "retry_exhausted", actor_email)
            return
        delay = min(300, 2 ** max(0, job.attempt_count - 1))
        job.status = "failed_retryable"
        job.error_code = error_code
        job.available_at = now + timedelta(seconds=delay)
        job.claimed_at = None
        job.completed_at = now
        await session.commit()
        logger.warning(
            "Extraction retry scheduled workspace_id=%s actor_email=%s job_id=%s delay_seconds=%s",
            job.workspace_id,
            actor_email,
            job.id,
            delay,
        )
    async def _defer_for_ai_quota(
        self, session: AsyncSession, job: ExtractionJob, delay_seconds: int, actor_email: str
    ) -> None:
        now = datetime.now(UTC)
        job.status = "waiting_ai_quota"
        job.error_code = "groq_ingestion_quota_unavailable"
        job.available_at = now + timedelta(seconds=max(1, delay_seconds))
        job.claimed_at = None
        job.completed_at = None
        job.attempt_count = max(0, job.attempt_count - 1)
        await session.commit()
        logger.info(
            "AI quota wait scheduled workspace_id=%s actor_email=%s job_id=%s delay_seconds=%s",
            job.workspace_id,
            actor_email,
            job.id,
            delay_seconds,
        )

    async def _fail_permanently(
        self, session: AsyncSession, job: ExtractionJob, error_code: str, actor_email: str | None
    ) -> None:
        job.status = "failed_permanent"
        job.error_code = error_code
        job.completed_at = datetime.now(UTC)
        await session.commit()
        fields = f"workspace_id={job.workspace_id} job_id={job.id} error_code={error_code}"
        if actor_email:
            fields = f"{fields} actor_email={actor_email}"
        logger.warning("Extraction job permanently failed %s", fields)


def build_worker(settings: Settings) -> ExtractionWorker:
    try:
        embeddings = ChunkEmbeddingService(
            encoder=SentenceTransformerEmbeddingEncoder(settings.content_embedding_model_path),
            model_name=settings.content_embedding_model_name,
            model_revision=settings.content_embedding_model_revision,
            batch_size=settings.embedding_batch_size,
        )
    except (FileNotFoundError, RuntimeError):
        embeddings = None
        logger.warning("Embedding model unavailable scope=system operation_id=worker_startup")
    onboarding = OnboardingService(settings=settings)
    credential_service = AiCredentialService(
        cipher=TokenCipher(
            settings.token_encryption_key.get_secret_value()
            if settings.token_encryption_key
            else None
        )
    )

    async def chunk_cards_for_user(
        session: AsyncSession, user: User, workspace_id: str
    ) -> ChunkCardService | None:
        groq_key = await credential_service.groq_key(session, user=user)
        gemini_key = await credential_service.provider_key(
            session, user=user, provider=GEMINI_PROVIDER
        )
        nvidia_key = await credential_service.provider_key(
            session, user=user, provider=NVIDIA_NIM_PROVIDER
        )
        openrouter_key = await credential_service.provider_key(
            session, user=user, provider=OPENROUTER_PROVIDER
        )
        providers: list[object] = []
        if gemini_key:
            providers.extend(
                GeminiChunkCardProvider(
                    api_key=gemini_key,
                    models=[model],
                    tokens_per_minute=settings.gemini_ingestion_tokens_per_minute,
                    requests_per_minute=settings.gemini_ingestion_requests_per_minute,
                    requests_per_day=settings.gemini_ingestion_requests_per_day,
                    target_input_tokens=settings.gemini_ingestion_target_input_tokens,
                    output_tokens_per_chunk=settings.groq_ingestion_output_tokens_per_chunk,
                )
                for model in settings.gemini_ingestion_models
            )
        if nvidia_key:
            providers.extend(
                GroqChunkCardProvider(
                    api_key=nvidia_key,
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
        if openrouter_key:
            providers.extend(
                GroqChunkCardProvider(
                    api_key=openrouter_key,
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
            providers.extend(
                GroqChunkCardProvider(
                    api_key=groq_key,
                    models=[model],
                    base_url=settings.groq_base_url,
                    timeout_seconds=settings.groq_timeout_seconds,
                    tokens_per_minute=settings.groq_free_tokens_per_minute,
                    tokens_per_day=settings.groq_free_tokens_per_day,
                    requests_per_minute=settings.groq_free_requests_per_minute,
                    requests_per_day=settings.groq_free_requests_per_day,
                    output_tokens_per_chunk=settings.groq_ingestion_output_tokens_per_chunk,
                )
                for model in settings.groq_ingestion_models
            )
        if not providers:
            logger.info(
                "Ingestion cards unavailable workspace_id=%s actor_email=%s "
                "reason=missing_provider_key",
                workspace_id,
                user.email.strip().casefold(),
            )
            return None
        return ChunkCardService(provider=BestFitChunkCardProvider(providers))

    async def document_converter_for_user(
        session: AsyncSession, user: User, workspace_id: str, job: ExtractionJob
    ) -> MarkdownDocumentConverter:
        api_key = await credential_service.llama_parse_key(session, user=user)
        ocr_tier = llamaparse_tier_from_extractor_version(job.extractor_version)
        if not api_key:
            logger.info(
                "PDF conversion blocked workspace_id=%s actor_email=%s "
                "reason=missing_llamaparse_key",
                workspace_id,
                user.email.strip().casefold(),
            )
            raise IngestionCredentialError("missing_llamaparse_key")
        return LlamaParseDocumentConverter(
            api_key=api_key,
            language=settings.llama_parse_language,
            tier=ocr_tier,
        )

    wake_queue = (
        PostgresWakeQueue(settings.database_url)
        if settings.database_url.startswith("postgresql+asyncpg://")
        else None
    )
    return ExtractionWorker(
        sessions=session_factory,
        onboarding=onboarding,
        ingestion=IngestionService(
            embeddings=embeddings,
            document_converter=None,
        ),
        chunk_card_service_factory=chunk_cards_for_user,
        document_converter_factory=document_converter_for_user,
        poll_seconds=settings.ingestion_worker_poll_seconds,
        deferred_poll_seconds=settings.ingestion_worker_deferred_poll_seconds,
        lease_seconds=settings.ingestion_worker_lease_seconds,
        max_attempts=settings.ingestion_worker_max_attempts,
        wake_queue=wake_queue,
    )


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    await build_worker(settings).run_forever()


if __name__ == "__main__":
    asyncio.run(main())
