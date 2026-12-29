"""Bounded cleanup of stale, derived document-index artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import and_, delete, exists, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from ai_notes.db.models import (
    Attachment,
    ApprovalRequest,
    ContentExtraction,
    ExtractionJob,
    LlmAuditRecord,
    NoteVersion,
    OperationalEvent,
)

ACTIVE_JOB_STATUSES = ("pending", "extracting", "failed_retryable", "waiting_ai_quota")


@dataclass(frozen=True)
class RetentionResult:
    """The privacy-safe counters emitted for one retention pass."""

    candidate_count: int
    deleted_extraction_count: int
    pruned_event_count: int
    pruned_llm_audit_count: int


class RetentionService:
    """Delete old derived data only after a newer revision has been healthy for a grace period."""

    async def cleanup(
        self,
        session: AsyncSession,
        *,
        grace_hours: int,
        batch_size: int,
        log_days: int,
        llm_audit_days: int = 7,
        now: datetime | None = None,
    ) -> RetentionResult:
        now = now or datetime.now(UTC)
        cutoff = now - timedelta(hours=grace_hours)
        candidate_ids = list(
            await session.scalars(
                self._locked_candidates(cutoff=cutoff, batch_size=batch_size)
            )
        )
        if candidate_ids:
            await session.execute(
                update(NoteVersion)
                .where(NoteVersion.content_extraction_id.in_(candidate_ids))
                .values(content_extraction_id=None)
            )
            await session.execute(
                delete(ContentExtraction).where(ContentExtraction.id.in_(candidate_ids))
            )
        # The cleanup worker only prunes its own privacy-safe activity records.
        pruned = await session.execute(
            delete(OperationalEvent).where(
                OperationalEvent.service == "retention",
                OperationalEvent.created_at < now - timedelta(days=log_days),
            )
        )
        pruned_audits = await session.execute(
            delete(LlmAuditRecord).where(
                LlmAuditRecord.created_at < now - timedelta(days=llm_audit_days)
            )
        )
        return RetentionResult(
            candidate_count=len(candidate_ids),
            deleted_extraction_count=len(candidate_ids),
            pruned_event_count=pruned.rowcount or 0,
            pruned_llm_audit_count=pruned_audits.rowcount or 0,
        )

    @staticmethod
    def _locked_candidates(*, cutoff: datetime, batch_size: int):
        return (
            RetentionService._candidates(cutoff=cutoff)
            .with_for_update(of=ContentExtraction, skip_locked=True)
            .limit(batch_size)
        )

    @staticmethod
    def _candidates(*, cutoff: datetime):
        """Return old extractions only when a later, healthy source revision is established."""
        candidate_version = aliased(NoteVersion)
        newer_version = aliased(NoteVersion)
        newer_extraction = aliased(ContentExtraction)
        newer_attachment_extraction = aliased(ContentExtraction)
        active_job = aliased(ExtractionJob)
        pending_approval = aliased(ApprovalRequest)
        current_version = aliased(NoteVersion)
        newer_current_version = aliased(NoteVersion)

        newer_indexed = exists(
            select(newer_extraction.id).where(
                newer_version.note_id == candidate_version.note_id,
                newer_version.created_at > candidate_version.created_at,
                newer_extraction.note_version_id == newer_version.id,
                newer_extraction.status == "indexed",
                newer_extraction.completed_at.is_not(None),
                newer_extraction.completed_at <= cutoff,
            )
        )
        has_active_job = exists(
            select(active_job.id).where(
                active_job.note_version_id == candidate_version.id,
                active_job.status.in_(ACTIVE_JOB_STATUSES),
            )
        )
        has_pending_approval = exists(
            select(pending_approval.id).where(
                pending_approval.status == "pending",
                pending_approval.expected_drive_revision_id == candidate_version.drive_revision_id,
            )
        )
        has_current_note_reference = exists(
            select(current_version.id).where(
                current_version.content_extraction_id == ContentExtraction.id,
                ~exists(
                    select(newer_current_version.id).where(
                        newer_current_version.note_id == current_version.note_id,
                        newer_current_version.created_at > current_version.created_at,
                    )
                ),
            )
        )
        has_current_attachment_reference = exists(
            select(Attachment.id).where(
                Attachment.content_extraction_id == ContentExtraction.id
            )
        )
        newer_attachment_indexed = exists(
            select(newer_attachment_extraction.id).where(
                newer_attachment_extraction.attachment_id == ContentExtraction.attachment_id,
                newer_attachment_extraction.source_revision_id
                != ContentExtraction.source_revision_id,
                newer_attachment_extraction.status == "indexed",
                newer_attachment_extraction.completed_at.is_not(None),
                newer_attachment_extraction.completed_at > ContentExtraction.completed_at,
                newer_attachment_extraction.completed_at <= cutoff,
            )
        )
        has_active_attachment_job = exists(
            select(active_job.id).where(
                active_job.attachment_id == ContentExtraction.attachment_id,
                active_job.source_revision_id == ContentExtraction.source_revision_id,
                active_job.status.in_(ACTIVE_JOB_STATUSES),
            )
        )
        return (
            select(ContentExtraction.id)
            .outerjoin(candidate_version, ContentExtraction.note_version_id == candidate_version.id)
            .where(
                ContentExtraction.status == "indexed",
                ~has_current_note_reference,
                ~has_current_attachment_reference,
                or_(
                    and_(
                        ContentExtraction.note_version_id.is_not(None),
                        newer_indexed,
                        ~has_active_job,
                        ~has_pending_approval,
                    ),
                    and_(
                        ContentExtraction.attachment_id.is_not(None),
                        newer_attachment_indexed,
                        ~has_active_attachment_job,
                    ),
                ),
            )
            .order_by(ContentExtraction.completed_at)
        )
