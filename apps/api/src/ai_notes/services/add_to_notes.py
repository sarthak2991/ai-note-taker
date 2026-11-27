"""Proposal-only Add-to-Notes orchestration over encrypted host-selected sessions."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import ApprovalRequest, User, Workspace
from ai_notes.integrations.generative_ai import GroundingSource
from ai_notes.services.assistant import AssistantReply, AssistantService
from ai_notes.services.mcp_add_sessions import McpAddSessionService

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AddToNotesProposalResult:
    session_id: str
    proposals: tuple[AssistantReply, ...]


class AddToNotesService:
    """Create persisted update proposals only; approval and Drive execution stay unavailable."""

    def __init__(self, *, sessions: McpAddSessionService, assistant: AssistantService) -> None:
        self._sessions = sessions
        self._assistant = assistant

    async def propose(
        self,
        session: AsyncSession,
        *,
        workspace: Workspace,
        user: User,
        session_id: str,
        instruction: str,
        target_note_ids: list[str],
    ) -> AddToNotesProposalResult:
        if not instruction.strip():
            raise ValueError("add_to_notes_instruction_required")
        targets = list(dict.fromkeys(target_note_ids))
        if not targets:
            raise ValueError("add_to_notes_target_required")
        if len(targets) > 10:
            raise ValueError("add_to_notes_target_limit")
        selected = await self._sessions.read_content(
            session, workspace=workspace, user=user, session_id=session_id
        )
        sources = [
            GroundingSource(
                ref=f"host-session-{session_id}-{index}",
                note_id=None,
                attachment_id=None,
                drive_file_id="mcp-host-selected-content",
                name=item.source_label[:255] or "Host-selected content",
                revision_id=session_id,
                source_type="host_selected_content",
                content=item.content,
            )
            for index, item in enumerate(selected, start=1)
        ]
        proposals = await self._assistant.submit_note_updates(
            session,
            user=user,
            workspace=workspace,
            prompt=instruction,
            note_ids=targets,
            additional_sources=sources,
        )
        approval_ids = [proposal.approval_id for proposal in proposals if proposal.approval_id]
        if approval_ids and session is not None:
            approvals = list(
                await session.scalars(
                    select(ApprovalRequest).where(ApprovalRequest.id.in_(approval_ids))
                )
            )
            for approval in approvals:
                approval.mcp_add_session_id = session_id
        logger.info(
            "MCP proposals created workspace_id=%s actor_email=%s session_id=%s target_count=%s",
            workspace.id,
            user.email.strip().casefold(),
            session_id,
            len(targets),
        )
        return AddToNotesProposalResult(session_id=session_id, proposals=tuple(proposals))
