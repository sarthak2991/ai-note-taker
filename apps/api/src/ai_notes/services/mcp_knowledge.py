"""MCP-neutral grounded-answer service using the existing assistant contract."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import User, Workspace
from ai_notes.services.assistant import AssistantReply, AssistantService, Citation
from ai_notes.services.assistant_routes import AssistantRoute
from ai_notes.services.mcp_knowledge_promotions import McpKnowledgeAnswerMarkerService
from ai_notes.services.retrieval_strategy import RetrievalStrategy

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KnowledgeAnswer:
    origin: str
    answer_id: str
    answer: str | None
    citations: tuple[Citation, ...]
    retrieval_strategy: RetrievalStrategy
    status: str


class McpKnowledgeService:
    """Request grounded answers only; this service never enables general knowledge."""

    def __init__(
        self,
        *,
        assistant: AssistantService,
        answer_markers: McpKnowledgeAnswerMarkerService | None = None,
    ) -> None:
        self._assistant = assistant
        self._answer_markers = answer_markers

    async def answer(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        question: str,
        note_ids: list[str] | None = None,
        attachment_ids: list[str] | None = None,
        retrieval_strategy: RetrievalStrategy | None = None,
    ) -> KnowledgeAnswer:
        unique_notes = list(dict.fromkeys(note_ids or []))
        unique_attachments = list(dict.fromkeys(attachment_ids or []))
        reply = await self._assistant.submit(
            session,
            user=user,
            workspace=workspace,
            prompt=question,
            note_ids=unique_notes,
            source_note_ids=unique_notes,
            attachment_ids=unique_attachments,
            grounding_scope="selected" if (unique_notes or unique_attachments) else "workspace",
            explicit_route=AssistantRoute.ANSWER_FROM_NOTES.value,
            response_mode="notes",
            retrieval_strategy=retrieval_strategy,
            defer_conversation_persistence=True,
        )
        selected_strategy = reply.retrieval_strategy or retrieval_strategy or RetrievalStrategy.QA_HYBRID
        citations = self._authorized_citations(
            reply,
            selected_note_ids=set(unique_notes),
            selected_attachment_ids=set(unique_attachments),
        )
        if not reply.answer or not citations:
            self._log("MCP knowledge evidence unavailable", workspace, user, selected_strategy)
            return KnowledgeAnswer(
                origin="ai_notes.ask_knowledge",
                answer_id=str(uuid4()),
                answer=None,
                citations=(),
                retrieval_strategy=selected_strategy,
                status="no_evidence",
            )
        answer_id = str(uuid4())
        if self._answer_markers is not None:
            await self._answer_markers.record_answer(
                session,
                workspace=workspace,
                user=user,
                answer_id=answer_id,
                question=question,
                answer=reply.answer,
            )
        self._log("MCP knowledge answer grounded", workspace, user, selected_strategy)
        return KnowledgeAnswer(
            origin="ai_notes.ask_knowledge",
            answer_id=answer_id,
            answer=reply.answer,
            citations=citations,
            retrieval_strategy=selected_strategy,
            status="answered",
        )

    @staticmethod
    def _authorized_citations(
        reply: AssistantReply, *, selected_note_ids: set[str], selected_attachment_ids: set[str]
    ) -> tuple[Citation, ...]:
        if reply.route != AssistantRoute.ANSWER_FROM_NOTES.value:
            return ()
        verified = tuple(
            citation for citation in reply.citations if citation.verification == "verified"
        )
        if selected_note_ids or selected_attachment_ids:
            if any(
                (citation.note_id and citation.note_id not in selected_note_ids)
                or (
                    citation.attachment_id and citation.attachment_id not in selected_attachment_ids
                )
                for citation in verified
            ):
                return ()
        return verified

    @staticmethod
    def _log(message: str, workspace: Workspace, user: User, strategy: RetrievalStrategy) -> None:
        logger.info(
            "%s workspace_id=%s actor_email=%s strategy=%s",
            message,
            workspace.id,
            user.email.strip().casefold(),
            strategy,
        )
