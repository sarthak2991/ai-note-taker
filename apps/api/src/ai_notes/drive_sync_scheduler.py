"""Durable scheduler for coalesced Google Drive change notifications."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai_notes.api.dependencies import get_workspace_service
from ai_notes.core.config import get_settings
from ai_notes.core.logging import configure_logging
from ai_notes.db.models import DriveChangeSubscription, User, Workspace
from ai_notes.db.session import engine, session_factory
from ai_notes.services.workspace import WorkspaceService

logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(UTC)


class DriveSyncScheduler:
    """Claim due Drive workspaces, reconcile them, then advance durable watermarks."""

    def __init__(
        self,
        *,
        sessions: async_sessionmaker[AsyncSession],
        operations: WorkspaceService,
        poll_seconds: float = 10.0,
        lease_seconds: int = 900,
        coalesce_seconds: int = 300,
        retry_base_seconds: int = 30,
        retry_max_seconds: int = 900,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.sessions = sessions
        self.operations = operations
        self.poll_seconds = poll_seconds
        self.lease_seconds = lease_seconds
        self.coalesce_seconds = coalesce_seconds
        self.retry_base_seconds = retry_base_seconds
        self.retry_max_seconds = retry_max_seconds
        self.clock = clock
        self._stopping = False

    async def run_once(self) -> bool:
        """Process at most one due subscription; return whether one was claimed."""
        operation_id = str(uuid4())
        claim = await self._claim_due(operation_id)
        if claim is None:
            return False

        subscription_id, received_watermark, channel_id, lease_token, user_id, workspace_id = claim
        actor_email = "unknown"
        try:
            async with self.sessions() as session:
                user = await session.get(User, user_id)
                workspace = await session.get(Workspace, workspace_id)
                if user is None or workspace is None:
                    raise RuntimeError("Drive sync subscription owner is unavailable")
                actor_email = user.email.strip().casefold()
                await self.operations.sync(session, user=user, workspace=workspace)
                completed_at = self.clock()
                subscription = await session.scalar(
                    select(DriveChangeSubscription)
                    .where(DriveChangeSubscription.id == subscription_id)
                    .with_for_update()
                )
                if subscription is not None and subscription.sync_lease_token == lease_token:
                    channel_changed = subscription.channel_id != channel_id
                    if not channel_changed:
                        subscription.processed_message_number = max(
                            subscription.processed_message_number, received_watermark
                        )
                    subscription.last_sync_at = completed_at
                    subscription.sync_lease_until = None
                    subscription.sync_lease_token = None
                    subscription.sync_attempt_count = 0
                    if (
                        not channel_changed
                        and subscription.last_message_number
                        <= subscription.processed_message_number
                    ):
                        subscription.next_sync_at = None
                    else:
                        # Preserve arrivals that landed during the scan and enforce
                        # the per-workspace five-minute successful-sync interval.
                        retry_after_interval = completed_at + timedelta(
                            seconds=self.coalesce_seconds
                        )
                        if subscription.next_sync_at is None or (
                            self._as_utc(subscription.next_sync_at) < retry_after_interval
                        ):
                            subscription.next_sync_at = retry_after_interval
                    await session.commit()
                    logger.info(
                        "Drive sync scheduler completed household_id=%s workspace_id=%s actor_email=%s "
                        "operation_id=%s processed_message_number=%s",
                        workspace_id,
                        workspace_id,
                        actor_email,
                        operation_id,
                        received_watermark,
                    )
            return True
        except Exception:
            logger.exception(
                "Drive sync scheduler failed household_id=%s workspace_id=%s actor_email=%s "
                "operation_id=%s",
                workspace_id,
                workspace_id,
                actor_email,
                operation_id,
            )
            await self._schedule_retry(
                subscription_id=subscription_id,
                operation_id=operation_id,
                workspace_id=workspace_id,
                actor_email=actor_email,
                lease_token=lease_token,
            )
            return True

    async def _claim_due(
        self, operation_id: str
    ) -> tuple[str, int, str, str, str, str] | None:
        now = self.clock()
        async with self.sessions() as session:
            due = await session.scalar(
                select(DriveChangeSubscription)
                .where(
                    DriveChangeSubscription.next_sync_at.is_not(None),
                    DriveChangeSubscription.next_sync_at <= now,
                    or_(
                        DriveChangeSubscription.sync_lease_until.is_(None),
                        DriveChangeSubscription.sync_lease_until <= now,
                    ),
                    or_(
                        DriveChangeSubscription.last_sync_at.is_(None),
                        DriveChangeSubscription.last_sync_at
                        <= now - timedelta(seconds=self.coalesce_seconds),
                    ),
                )
                .order_by(DriveChangeSubscription.next_sync_at, DriveChangeSubscription.id)
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            if due is None:
                return None
            due.sync_lease_until = now + timedelta(seconds=self.lease_seconds)
            due.sync_lease_token = str(uuid4())
            due.sync_attempt_count += 1
            user = await session.get(User, due.user_id)
            claim = (
                due.id,
                due.last_message_number,
                due.channel_id,
                due.sync_lease_token,
                due.user_id,
                due.workspace_id,
            )
            await session.commit()
            logger.info(
                "Drive sync scheduler claimed household_id=%s workspace_id=%s actor_email=%s "
                "operation_id=%s "
                "received_message_number=%s",
                due.workspace_id,
                due.workspace_id,
                user.email.strip().casefold() if user is not None else "unknown",
                operation_id,
                due.last_message_number,
            )
            return claim

    async def _schedule_retry(
        self,
        *,
        subscription_id: str,
        operation_id: str,
        workspace_id: str,
        actor_email: str,
        lease_token: str,
    ) -> None:
        async with self.sessions() as session:
            subscription = await session.scalar(
                select(DriveChangeSubscription)
                .where(DriveChangeSubscription.id == subscription_id)
                .with_for_update()
            )
            if subscription is None or subscription.sync_lease_token != lease_token:
                return
            exponent = max(0, subscription.sync_attempt_count - 1)
            delay = min(self.retry_base_seconds * (2**exponent), self.retry_max_seconds)
            retry_at = self.clock() + timedelta(seconds=delay)
            subscription.next_sync_at = retry_at
            subscription.sync_lease_until = None
            subscription.sync_lease_token = None
            await session.commit()
            logger.warning(
                "Drive sync retry scheduled household_id=%s workspace_id=%s actor_email=%s "
                "operation_id=%s retry_seconds=%s",
                workspace_id,
                workspace_id,
                actor_email,
                operation_id,
                delay,
            )

    async def run_forever(self) -> None:
        logger.info("Drive sync scheduler started scope=system operation_id=drive_sync_scheduler")
        while not self._stopping:
            claimed = await self.run_once()
            if not claimed and not self._stopping:
                await asyncio.sleep(self.poll_seconds)

    def stop(self) -> None:
        self._stopping = True

    @staticmethod
    def _as_utc(value: datetime) -> datetime:
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value

async def _run() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    scheduler = DriveSyncScheduler(
        sessions=session_factory,
        operations=get_workspace_service(),
        poll_seconds=settings.drive_sync_scheduler_poll_seconds,
        lease_seconds=settings.drive_sync_scheduler_lease_seconds,
        coalesce_seconds=settings.drive_sync_coalesce_seconds,
        retry_base_seconds=settings.drive_sync_retry_base_seconds,
        retry_max_seconds=settings.drive_sync_retry_max_seconds,
    )
    try:
        await scheduler.run_forever()
    finally:
        await engine.dispose()


def main() -> None:
    asyncio.run(_run())


if __name__ == "__main__":
    main()
