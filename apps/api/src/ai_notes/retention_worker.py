"""Low-privilege periodic cleanup for stale derived indexing artifacts.

Run separately from API and Drive ingestion with ``python -m ai_notes.retention_worker``.
This process only needs the retention database role and never receives Drive or OAuth settings.
"""

from __future__ import annotations

import asyncio
import logging
import time
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai_notes.core.config import Settings, get_settings
from ai_notes.core.logging import configure_logging
from ai_notes.db.models import OperationalEvent
from ai_notes.db.session import session_factory
from ai_notes.services.retention import RetentionResult, RetentionService

logger = logging.getLogger(__name__)


class RetentionWorker:
    """Periodically remove stale derived records without touching Google Drive."""

    def __init__(
        self,
        *,
        sessions: async_sessionmaker[AsyncSession],
        retention: RetentionService,
        interval_seconds: int,
        grace_hours: int,
        batch_size: int,
        log_days: int,
    ) -> None:
        self.sessions = sessions
        self.retention = retention
        self.interval_seconds = interval_seconds
        self.grace_hours = grace_hours
        self.batch_size = batch_size
        self.log_days = log_days
        self._stopping = False

    async def run_once(self) -> RetentionResult | None:
        operation_id = str(uuid4())
        started = time.perf_counter()
        try:
            async with self.sessions() as session:
                result = await self.retention.cleanup(
                    session,
                    grace_hours=self.grace_hours,
                    batch_size=self.batch_size,
                    log_days=self.log_days,
                llm_audit_days=get_settings().llm_audit_retention_days,
                )
                session.add(
                    self._event(
                        operation_id=operation_id,
                        result=result,
                        duration_ms=self._duration_ms(started),
                    )
                )
                await session.commit()
            logger.info(
                "Retention cleanup completed scope=system operation_id=%s candidate_count=%s "
                "deleted_extractions=%s pruned_events=%s",
                operation_id,
                result.candidate_count,
                result.deleted_extraction_count,
                result.pruned_event_count,
            )
            return result
        except Exception:
            logger.exception("Retention cleanup failed scope=system operation_id=%s", operation_id)
            await self._record_failure(
                operation_id=operation_id,
                duration_ms=self._duration_ms(started),
            )
            return None

    async def run_forever(self) -> None:
        logger.info("Retention worker started scope=system operation_id=retention_worker")
        while not self._stopping:
            await self.run_once()
            if not self._stopping:
                await asyncio.sleep(self.interval_seconds)

    def stop(self) -> None:
        self._stopping = True

    async def _record_failure(self, *, operation_id: str, duration_ms: int) -> None:
        try:
            async with self.sessions() as session:
                session.add(
                    OperationalEvent(
                        service="retention",
                        level="ERROR",
                        message="Retention cleanup failed",
                        api_path="/internal/retention",
                        method="SYSTEM",
                        status_code=500,
                        duration_ms=duration_ms,
                        request_id=operation_id,
                    )
                )
                await session.commit()
        except Exception:
            logger.exception(
                "Retention failure activity logging failed scope=system operation_id=%s",
                operation_id,
            )

    @staticmethod
    def _duration_ms(started: float) -> int:
        return max(0, int((time.perf_counter() - started) * 1_000))

    @staticmethod
    def _event(*, operation_id: str, result: RetentionResult, duration_ms: int) -> OperationalEvent:
        return OperationalEvent(
            service="retention",
            level="INFO",
            message=(
                "Retention cleanup completed "
                f"candidates={result.candidate_count} "
                f"deleted_extractions={result.deleted_extraction_count} "
                f"pruned_events={result.pruned_event_count}"
            ),
            api_path="/internal/retention",
            method="SYSTEM",
            status_code=200,
            duration_ms=duration_ms,
            request_id=operation_id,
        )


def build_retention_worker(settings: Settings) -> RetentionWorker:
    return RetentionWorker(
        sessions=session_factory,
        retention=RetentionService(),
        interval_seconds=settings.retention_worker_interval_seconds,
        grace_hours=settings.retention_grace_hours,
        batch_size=settings.retention_batch_size,
        log_days=settings.retention_log_days,
    )


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    await build_retention_worker(settings).run_forever()


if __name__ == "__main__":
    asyncio.run(main())
