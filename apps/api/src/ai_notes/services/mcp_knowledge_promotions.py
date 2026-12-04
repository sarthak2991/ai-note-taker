"""Server-side markers used to reject grounded MCP answers from note writes."""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import McpKnowledgeAnswerMarker, User, Workspace
from ai_notes.services.mcp_add_sessions import SelectedContent

logger = logging.getLogger(__name__)

PROMOTION_LIFETIME = timedelta(hours=24)


class McpKnowledgeAnswerMarkerError(ValueError):
    pass


class McpKnowledgeAnswerMarkerService:
    """Record grounded answers so Add-to-Notes can reject them by provenance or digest."""

    async def record_answer(
        self,
        session: AsyncSession,
        *,
        workspace: Workspace,
        user: User,
        answer_id: str,
        question: str,
        answer: str,
        now: datetime | None = None,
    ) -> None:
        if not answer.strip():
            raise McpKnowledgeAnswerMarkerError("mcp_answer_marker_answer_required")
        record = McpKnowledgeAnswerMarker(
            workspace_id=workspace.id,
            requested_by_user_id=user.id,
            answer_id=answer_id,
            question_digest=self._digest(question.strip()),
            answer_digest=self._digest(answer.strip()),
            token_hash=self._digest(answer_id),
            expires_at=(now or datetime.now(UTC)) + PROMOTION_LIFETIME,
        )
        session.add(record)
        await session.flush()
        self._log("MCP answer marker recorded", workspace, user, answer_id)

    async def filter_selected_content(
        self,
        session: AsyncSession,
        *,
        workspace: Workspace,
        user: User,
        selected_content: list[SelectedContent],
    ) -> tuple[list[SelectedContent], int]:
        digests = [self._digest(value.content.strip()) for value in selected_content]
        known_digests = set()
        if digests:
            known_digests = set(
                await session.scalars(
                    select(McpKnowledgeAnswerMarker.answer_digest).where(
                        McpKnowledgeAnswerMarker.workspace_id == workspace.id,
                        McpKnowledgeAnswerMarker.requested_by_user_id == user.id,
                        McpKnowledgeAnswerMarker.answer_digest.in_(digests),
                    )
                )
            )
        eligible = [
            value
            for value, digest in zip(selected_content, digests, strict=True)
            if value.origin != "ai_notes.ask_knowledge"
            and value.answer_id is None
            and digest not in known_digests
        ]
        filtered_count = len(selected_content) - len(eligible)
        if filtered_count:
            self._log("MCP content filtered", workspace, user, str(filtered_count))
        return eligible, filtered_count

    @staticmethod
    def _digest(value: str) -> str:
        return hashlib.sha256(value.encode()).hexdigest()

    @staticmethod
    def _log(message: str, workspace: Workspace, user: User, answer_id: str) -> None:
        logger.info(
            "%s workspace_id=%s actor_email=%s answer_id=%s",
            message,
            workspace.id,
            user.email.strip().casefold(),
            answer_id,
        )
