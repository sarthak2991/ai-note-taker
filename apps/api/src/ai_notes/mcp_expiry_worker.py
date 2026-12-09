"""Periodically reject expired MCP Add-to-Notes proposals."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from ai_notes.core.config import Settings, get_settings
from ai_notes.core.logging import configure_logging
from ai_notes.db.session import engine, session_factory
from ai_notes.db.models import ApprovalRequest, McpAddSession

logger = logging.getLogger(__name__)


async def expire_due_mcp_sessions_for_worker(
    session: AsyncSession, *, now: datetime | None = None
) -> int:
    """Expire due MCP sessions using only cleanup-required database columns."""
    current = now or datetime.now(UTC)
    session_table = McpAddSession.__table__
    approval_table = ApprovalRequest.__table__
    due_ids = list(
        await session.scalars(
            select(session_table.c.id)
            .where(session_table.c.expires_at <= current)
            .with_for_update()
        )
    )
    if not due_ids:
        return 0

    expired_ids = list(
        await session.scalars(
            update(session_table)
            .where(
                session_table.c.id.in_(due_ids),
                session_table.c.status == "active",
            )
            .values(
                status="expired",
                encrypted_selected_content=None,
                confirmation_token_hash=None,
            )
            .returning(session_table.c.id)
        )
    )
    await session.execute(
        update(approval_table)
        .where(
            approval_table.c.mcp_add_session_id.in_(due_ids),
            approval_table.c.status == "pending",
        )
        .values(status="rejected", decided_at=current, decided_by_user_id=None)
    )
    return len(expired_ids)


class McpExpiryWorker:
    """Clear expired MCP session content and reject its pending approvals."""

    def __init__(
        self,
        *,
        sessions: async_sessionmaker[AsyncSession],
        interval_seconds: int,
    ) -> None:
        self.sessions = sessions
        self.interval_seconds = interval_seconds
        self._stopping = False

    async def run_once(self) -> int | None:
        operation_id = str(uuid4())
        try:
            async with self.sessions() as session:
                expired_count = await expire_due_mcp_sessions_for_worker(session)
                await session.commit()
            logger.info(
                "MCP Add drafts expired scope=system operation_id=%s session_count=%s",
                operation_id,
                expired_count,
            )
            return expired_count
        except Exception:
            logger.exception(
                "MCP Add expiry failed scope=system operation_id=%s", operation_id
            )
            return None

    async def run_forever(self) -> None:
        logger.info("MCP expiry worker started scope=system operation_id=mcp_expiry_worker")
        while not self._stopping:
            await self.run_once()
            if not self._stopping:
                await asyncio.sleep(self.interval_seconds)

    def stop(self) -> None:
        self._stopping = True


def build_mcp_expiry_worker(settings: Settings) -> McpExpiryWorker:
    return McpExpiryWorker(
        sessions=session_factory,
        interval_seconds=settings.mcp_add_expiry_worker_interval_seconds,
    )


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    try:
        await build_mcp_expiry_worker(settings).run_forever()
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
