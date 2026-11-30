"""Durable polling worker for Drive-backed ingestion jobs.

Run separately from the HTTP API with ``python -m ai_notes.worker``. The worker
reads only durable job references, obtains a backend-only OAuth token, and never
stores source file bytes in the database.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from ai_kit.documents import (
    GOOGLE_DOCUMENT_MIME_TYPE,
    DocumentConversionError,
    DocumentConversionRetryableError,
    DocumentConversionUnavailableError,
    LlamaParseDocumentConverter,
    MarkdownDocumentConverter,
    llamaparse_tier_from_extractor_version,
)
from ai_kit.embeddings import SentenceTransformerEmbeddingEncoder
from sqlalchemy import and_, or_, select, update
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
from ai_notes.integrations.google_drive import GoogleDriveError, GoogleDriveGateway
from ai_notes.integrations.groq_chunk_cards import ChunkCardQuotaError, GroqChunkCardProvider
from ai_notes.services.ai_credentials import (
    GEMINI_PROVIDER,
    NVIDIA_NIM_PROVIDER,
    OPENROUTER_PROVIDER,
    AiCredentialService,
)
from ai_notes.services.chunk_cards import ChunkCardService
from ai_notes.services.ingestion import IngestionService, SourceRevisionSupersededError
from ai_notes.services.onboarding import OnboardingError, OnboardingService
from ai_notes.services.retrieval import ChunkEmbeddingService
from ai_notes.services.sequential_chunk_cards import SequentialChunkCardProvider

logger = logging.getLogger(__name__)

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
        poll_seconds: float = 2.0,
        lease_seconds: int = 900,
        max_attempts: int = 5,
    ) -> None:
        self.sessions = sessions
        self.onboarding = onboarding
        self.ingestion = ingestion
        self.chunk_card_service_factory = chunk_card_service_factory
        self.document_converter_factory = document_converter_factory
        self.drive = drive or onboarding.drive_gateway
        self.poll_seconds = poll_seconds
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts
        self._stopping = False

    async def run_once(self) -> bool:
        """Process one available job, returning whether a job was claimed."""
        job_id = await self._claim_next()
        if job_id is None:
            return False
        await self._process(job_id)
        return True

    async def run_forever(self) -> None:
        """Run until cancelled, using polling so no broker is required."""
        logger.info("Ingestion worker started scope=system operation_id=worker")
        consecutive_failures = 0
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
                await asyncio.sleep(self.poll_seconds)

    def stop(self) -> None:
        self._stopping = True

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
                if await self._skip_if_already_indexed(session, job, actor_email=actor_email):
                    return
                token = await self.onboarding.get_drive_access_token(session, user=source.user)
                item = await self.drive.get_item(token, source.drive_file_id)
                revision = item.revision_id or item.id
                if (
                    item.trashed
                    or revision != job.source_revision_id
                    or item.mime_type != job.mime_type
                ):
                    raise SourceRevisionSupersededError("download")
                raw = (
                    (await self.drive.get_google_document_markdown(token, item.id)).encode("utf-8")
                    if item.mime_type == GOOGLE_DOCUMENT_MIME_TYPE
                    else await self.drive.download(token, item.id)
                )
                chunk_cards = (
                    await self.chunk_card_service_factory(session, source.user, workspace_id)
                    if self.chunk_card_service_factory
                    else None
                )
                document_converter = (
                    await self.document_converter_factory(session, source.user, workspace_id, job)
                    if self.document_converter_factory
                    else None
                )
                await self.ingestion.index_job(
                    session,
                    job=job,
                    raw=raw,
                    filename=item.name,
                    actor_email=actor_email,
                    chunk_cards=chunk_cards,
                    document_converter=document_converter,
                )
                await self._ensure_database_revision(session, job, stage="finalize")
                await session.commit()
                logger.info(
                    "Extraction job completed workspace_id=%s actor_email=%s job_id=%s",
                    job.workspace_id,
                    actor_email,
                    job.id,
                )
            except SourceRevisionSupersededError as error:
                await session.rollback()
                await session.execute(
                    update(ExtractionJob)
                    .where(ExtractionJob.id == log_job_id, ExtractionJob.status == "extracting")
                    .values(
                        status="superseded",
                        error_code="source_revision_changed",
                        claimed_at=None,
                        completed_at=datetime.now(UTC),
                    )
                )
                await session.commit()
                logger.info(
                    "Extraction job superseded workspace_id=%s actor_email=%s job_id=%s stage=%s",
                    workspace_id,
                    actor_email,
                    log_job_id,
                    str(error),
                )
            except ChunkCardQuotaError as error:
                await self._defer_for_ai_quota(session, job, error.retry_after_seconds, actor_email)
            except (DocumentConversionUnavailableError, DocumentConversionRetryableError):
                await self._retry(session, job, "conversion_retryable", actor_email)
            except DocumentConversionError:
                await self._fail_permanently(session, job, "conversion_failed", actor_email)
            except ValueError:
                await self._fail_permanently(session, job, "invalid_source", actor_email)
            except (GoogleDriveError, OnboardingError):
                await self._retry(session, job, "drive_unavailable", actor_email)
            except Exception:
                logger.exception(
                    "Extraction job unexpected failure workspace_id=%s actor_email=%s job_id=%s",
                    job.workspace_id,
                    actor_email or "unknown",
                    job.id,
                )
                await self._retry(session, job, "worker_unexpected_error", actor_email or "unknown")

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
        """Reject jobs superseded by a newer revision already recorded in Postgres."""
        if job.note_version_id:
            expected = await session.get(NoteVersion, job.note_version_id)
            if expected is None or expected.drive_revision_id != job.source_revision_id:
                raise SourceRevisionSupersededError(stage)
            current_id = await session.scalar(
                select(NoteVersion.id)
                .where(NoteVersion.note_id == expected.note_id)
                .order_by(NoteVersion.created_at.desc(), NoteVersion.id.desc())
                .limit(1)
            )
            if current_id != job.note_version_id:
                raise SourceRevisionSupersededError(stage)
            return
        if job.attachment_id:
            current_revision = await session.scalar(
                select(ExtractionJob.source_revision_id)
                .where(ExtractionJob.attachment_id == job.attachment_id)
                .order_by(ExtractionJob.created_at.desc(), ExtractionJob.id.desc())
                .limit(1)
            )
            if current_revision != job.source_revision_id:
                raise SourceRevisionSupersededError(stage)
            return
        raise SourceRevisionSupersededError(stage)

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
            providers.append(
                GeminiChunkCardProvider(
                    api_key=gemini_key,
                    models=settings.gemini_ingestion_models,
                    tokens_per_minute=settings.gemini_ingestion_tokens_per_minute,
                    requests_per_minute=settings.gemini_ingestion_requests_per_minute,
                    requests_per_day=settings.gemini_ingestion_requests_per_day,
                    target_input_tokens=settings.gemini_ingestion_target_input_tokens,
                    output_tokens_per_chunk=settings.groq_ingestion_output_tokens_per_chunk,
                )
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
        if not providers:
            logger.info(
                "Ingestion cards skipped workspace_id=%s actor_email=%s "
                "reason=missing_provider_key",
                workspace_id,
                user.email.strip().casefold(),
            )
            return None
        return ChunkCardService(provider=SequentialChunkCardProvider(providers))

    async def document_converter_for_user(
        session: AsyncSession, user: User, workspace_id: str, job: ExtractionJob
    ) -> MarkdownDocumentConverter:
        api_key = await credential_service.llama_parse_key(session, user=user)
        ocr_tier = llamaparse_tier_from_extractor_version(job.extractor_version)
        if not api_key:
            logger.info(
                "PDF conversion deferred workspace_id=%s actor_email=%s "
                "reason=missing_llamaparse_key",
                workspace_id,
                user.email.strip().casefold(),
            )
        return LlamaParseDocumentConverter(
            api_key=api_key,
            language=settings.llama_parse_language,
            tier=ocr_tier,
        )

    return ExtractionWorker(
        sessions=session_factory,
        onboarding=onboarding,
        ingestion=IngestionService(
            embeddings=embeddings,
            document_converter=None,
            cluster_similarity_threshold=settings.content_cluster_similarity_threshold,
        ),
        chunk_card_service_factory=chunk_cards_for_user,
        document_converter_factory=document_converter_for_user,
        poll_seconds=settings.ingestion_worker_poll_seconds,
        lease_seconds=settings.ingestion_worker_lease_seconds,
        max_attempts=settings.ingestion_worker_max_attempts,
    )


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    await build_worker(settings).run_forever()


if __name__ == "__main__":
    asyncio.run(main())
