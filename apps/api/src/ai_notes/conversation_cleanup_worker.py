"""Periodically trash Drive transcripts for old, unlinked conversations."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import exists, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import load_only

from ai_notes.core.config import Settings, get_settings
from ai_notes.core.logging import configure_logging
from ai_notes.db.models import (
    AiConversation,
    AiRun,
    ApprovalRequest,
    DriveRoot,
    NoteConversationLink,
    User,
    WorkspaceMember,
    WorkspaceItemConversationLink,
)
from ai_notes.db.session import session_factory
from ai_notes.services.conversation_store import TRANSIENT_FILE_MARKER
from ai_notes.services.onboarding import OnboardingService

logger = logging.getLogger(__name__)
SAFE_APPROVAL_STATUSES = frozenset({"rejected"})


class ConversationCleanupWorker:
    """Clean up only old transcripts with no pending work or durable links."""

    def __init__(
        self,
        *,
        sessions: async_sessionmaker[AsyncSession],
        onboarding: OnboardingService,
        interval_seconds: int,
        grace_hours: int,
        batch_size: int,
    ) -> None:
        self.sessions = sessions
        self.onboarding = onboarding
        self.interval_seconds = interval_seconds
        self.grace_hours = grace_hours
        self.batch_size = batch_size
        self._stopping = False
        self._scan_offset = 0

    async def run_once(self) -> int:
        """Process one bounded candidate batch and return successful trash count."""
        operation_id = str(uuid4())
        cutoff = datetime.now(UTC) - timedelta(hours=self.grace_hours)
        cleaned = 0
        try:
            async with self.sessions() as session:
                candidates = list(
                    await session.scalars(
                        select(AiConversation)
                        .options(load_only(
                            AiConversation.id, AiConversation.workspace_id,
                            AiConversation.created_by_user_id, AiConversation.updated_at,
                            AiConversation.deleted_at,
                        ))
                        .where(
                            AiConversation.updated_at <= cutoff,
                            AiConversation.deleted_at.is_(None),
                            exists(
                                select(ApprovalRequest.id)
                                .join(AiRun, ApprovalRequest.ai_run_id == AiRun.id)
                                .where(AiRun.conversation_id == AiConversation.id)
                            ),
                            ~exists(
                                select(ApprovalRequest.id)
                                .join(AiRun, ApprovalRequest.ai_run_id == AiRun.id)
                                .where(
                                    AiRun.conversation_id == AiConversation.id,
                                    ApprovalRequest.status.not_in(SAFE_APPROVAL_STATUSES),
                                )
                            ),
                            ~exists(
                                select(NoteConversationLink.id).where(
                                    NoteConversationLink.conversation_id == AiConversation.id
                                )
                            ),
                            ~exists(
                                select(WorkspaceItemConversationLink.id).where(
                                    WorkspaceItemConversationLink.conversation_id == AiConversation.id
                                )
                            ),
                        )
                        .order_by(AiConversation.updated_at, AiConversation.id)
                        .offset(self._scan_offset)
                        .limit(self.batch_size)
                    )
                )
                if not candidates and self._scan_offset:
                    self._scan_offset = 0
                    return 0
                self._scan_offset += len(candidates)
                for conversation in candidates:
                    conversation_id = conversation.id
                    workspace_id = conversation.workspace_id
                    owner_user_id = await session.scalar(
                        select(WorkspaceMember.user_id)
                        .where(
                            WorkspaceMember.workspace_id == workspace_id,
                            WorkspaceMember.role == "owner",
                        )
                        .order_by(WorkspaceMember.created_at, WorkspaceMember.user_id)
                        .limit(1)
                    )
                    user = await session.scalar(
                        select(User).options(load_only(User.id, User.email))
                        .where(User.id == owner_user_id)
                    ) if owner_user_id else None
                    actor_email = user.email.strip().casefold() if user else "unknown"
                    try:
                        if user is None or not await self._eligible(session, conversation_id):
                            self._log_candidate(
                                "Conversation cleanup skipped", workspace_id,
                                actor_email, operation_id, conversation_id,
                            )
                            continue
                        root_id = await session.scalar(
                            select(DriveRoot.drive_file_id).where(
                                DriveRoot.workspace_id == workspace_id
                            )
                        )
                        if root_id is None:
                            continue
                        token = await self.onboarding.get_drive_access_token(session, user=user)
                        matches = []
                        for item in await self.onboarding.drive_gateway.list_children(
                            token, root_id, include_trashed=False
                        ):
                            props = item.app_properties or {}
                            if (
                                props.get("ai_notes_type") == TRANSIENT_FILE_MARKER
                                and props.get("conversation_id") == conversation_id
                                and not item.trashed
                            ):
                                matches.append(item)
                        if len(matches) != 1:
                            continue
                        await self.onboarding.drive_gateway.update_metadata(
                            token, matches[0].id, trashed=True
                        )
                        conversation.deleted_at = datetime.now(UTC)
                        await session.commit()
                        self._scan_offset = max(0, self._scan_offset - 1)
                        cleaned += 1
                        self._log_candidate(
                            "Conversation cleanup trashed", workspace_id,
                            actor_email, operation_id, conversation_id,
                        )
                    except Exception:
                        await session.rollback()
                        self._scan_offset = max(0, self._scan_offset - 1)
                        self._log_candidate(
                            "Conversation cleanup candidate failed", workspace_id,
                            actor_email, operation_id, conversation_id, exc_info=True,
                        )
            logger.info(
                "Conversation cleanup batch completed scope=system operation_id=%s "
                "candidate_count=%s trashed_count=%s",
                operation_id, len(candidates), cleaned,
            )
            return cleaned
        except Exception:
            logger.exception(
                "Conversation cleanup batch failed scope=system operation_id=%s", operation_id
            )
            return cleaned

    @staticmethod
    async def _eligible(session: AsyncSession, conversation_id: str) -> bool:
        if await session.scalar(
            select(NoteConversationLink.id)
            .where(NoteConversationLink.conversation_id == conversation_id)
            .limit(1)
        ):
            return False
        if await session.scalar(
            select(WorkspaceItemConversationLink.id)
            .where(WorkspaceItemConversationLink.conversation_id == conversation_id)
            .limit(1)
        ):
            return False
        run_ids = list(
            await session.scalars(select(AiRun.id).where(AiRun.conversation_id == conversation_id))
        )
        if not run_ids:
            return False
        statuses = list(
            await session.scalars(
                select(ApprovalRequest.status).where(ApprovalRequest.ai_run_id.in_(run_ids))
            )
        )
        return bool(statuses) and all(status in SAFE_APPROVAL_STATUSES for status in statuses)

    @staticmethod
    def _log_candidate(
        message: str,
        workspace_id: str,
        actor_email: str,
        operation_id: str,
        conversation_id: str,
        *,
        exc_info: bool = False,
    ) -> None:
        logger.warning(
            "%s household_id=%s actor_email=%s operation_id=%s conversation_id=%s",
            message, workspace_id, actor_email, operation_id, conversation_id,
            exc_info=exc_info,
        )

    async def run_forever(self) -> None:
        logger.info("Conversation cleanup worker started scope=system operation_id=conversation_cleanup")
        while not self._stopping:
            await self.run_once()
            if not self._stopping:
                await asyncio.sleep(self.interval_seconds)

    def stop(self) -> None:
        self._stopping = True


def build_conversation_cleanup_worker(settings: Settings) -> ConversationCleanupWorker:
    return ConversationCleanupWorker(
        sessions=session_factory,
        onboarding=OnboardingService(settings=settings),
        interval_seconds=settings.conversation_cleanup_worker_interval_seconds,
        grace_hours=settings.conversation_cleanup_grace_hours,
        batch_size=settings.conversation_cleanup_batch_size,
    )


async def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    await build_conversation_cleanup_worker(settings).run_forever()


if __name__ == "__main__":
    asyncio.run(main())
