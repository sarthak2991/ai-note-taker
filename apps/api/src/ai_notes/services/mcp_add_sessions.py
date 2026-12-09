"""Encrypted, short-lived Add-to-Notes session storage without proposal generation."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.core.security import TokenCipher
from ai_notes.db.models import ApprovalRequest, McpAddSession, User, Workspace

logger = logging.getLogger(__name__)

MAX_ITEMS = 20
MAX_ITEM_CHARACTERS = 20_000
MAX_TOTAL_CHARACTERS = 100_000


class McpSessionError(ValueError):
    pass


class McpSessionNotFoundError(McpSessionError):
    pass


class McpSessionExpiredError(McpSessionError):
    pass


@dataclass(frozen=True)
class SelectedContent:
    source_label: str
    content: str
    role: str
    origin: str
    answer_id: str | None = None
    question: str | None = None
    answer: str | None = None


@dataclass(frozen=True)
class CreatedMcpSession:
    session: McpAddSession
    browser_state: str | None
    reused: bool


class McpAddSessionService:
    def __init__(self, *, cipher: TokenCipher, lifetime: timedelta = timedelta(minutes=30)) -> None:
        self._cipher = cipher
        self._lifetime = lifetime

    async def create(
        self,
        session: AsyncSession,
        *,
        workspace: Workspace,
        user: User,
        selected_content: list[SelectedContent],
        idempotency_key: str,
        now: datetime | None = None,
    ) -> CreatedMcpSession:
        serialized, item_count, character_count = self._validate(selected_content)
        if not idempotency_key.strip():
            raise McpSessionError("idempotency_key_required")
        idempotency_key_hash = self._digest(idempotency_key)
        existing = await session.scalar(
            select(McpAddSession).where(
                McpAddSession.workspace_id == workspace.id,
                McpAddSession.requested_by_user_id == user.id,
                McpAddSession.idempotency_key_hash == idempotency_key_hash,
            )
        )
        if existing is not None:
            await self._ensure_active(
                session, existing, workspace=workspace, user=user, now=now
            )
            browser_state = (
                self._cipher.decrypt(existing.encrypted_browser_state)
                if existing.encrypted_browser_state
                else secrets.token_urlsafe(32)
            )
            if not existing.encrypted_browser_state:
                existing.browser_state_hash = self._digest(browser_state)
                existing.encrypted_browser_state = self._cipher.encrypt(browser_state)
            return CreatedMcpSession(session=existing, browser_state=browser_state, reused=True)
        browser_state = secrets.token_urlsafe(32)
        created_at = now or datetime.now(UTC)
        record = McpAddSession(
            workspace_id=workspace.id,
            requested_by_user_id=user.id,
            encrypted_selected_content=self._cipher.encrypt(serialized),
            content_digest=self._digest(serialized),
            idempotency_key_hash=idempotency_key_hash,
            item_count=item_count,
            character_count=character_count,
            browser_state_hash=self._digest(browser_state),
            encrypted_browser_state=self._cipher.encrypt(browser_state),
            expires_at=created_at + self._lifetime,
        )
        session.add(record)
        await session.flush()
        self._log("MCP session storage created", workspace, user, record.id)
        return CreatedMcpSession(session=record, browser_state=browser_state, reused=False)

    async def read_content(
        self, session: AsyncSession, *, workspace: Workspace, user: User, session_id: str
    ) -> tuple[SelectedContent, ...]:
        record = await self._owner_record(
            session, workspace=workspace, user=user, session_id=session_id
        )
        await self._ensure_active(session, record, workspace=workspace, user=user)
        if not record.encrypted_selected_content:
            raise McpSessionExpiredError("mcp_session_content_unavailable")
        values = json.loads(self._cipher.decrypt(record.encrypted_selected_content))
        return tuple(SelectedContent(**value) for value in values)

    async def review_record(
        self, session: AsyncSession, *, workspace: Workspace, user: User, browser_state: str
    ) -> McpAddSession:
        """Resolve opaque browser state only for its authenticated owner."""
        record = await session.scalar(
            select(McpAddSession).where(
                McpAddSession.browser_state_hash == self._digest(browser_state),
                McpAddSession.workspace_id == workspace.id,
                McpAddSession.requested_by_user_id == user.id,
            )
        )
        if record is None:
            raise McpSessionNotFoundError("mcp_review_not_found")
        await self._ensure_active(session, record, workspace=workspace, user=user)
        return record

    async def browser_record(
        self, session: AsyncSession, *, browser_state: str
    ) -> tuple[McpAddSession, Workspace, User]:
        """Resolve the random browser capability, then enforce its owner's expiry."""
        record = await session.scalar(
            select(McpAddSession).where(
                McpAddSession.browser_state_hash == self._digest(browser_state)
            )
        )
        if record is None:
            raise McpSessionNotFoundError("mcp_review_not_found")
        workspace = await session.get(Workspace, record.workspace_id)
        user = await session.get(User, record.requested_by_user_id)
        if workspace is None or user is None:
            raise McpSessionNotFoundError("mcp_review_not_found")
        await self._ensure_active(session, record, workspace=workspace, user=user)
        return record, workspace, user

    async def replace_content(
        self,
        session: AsyncSession,
        *,
        workspace: Workspace,
        user: User,
        session_id: str,
        selected_content: list[SelectedContent],
    ) -> McpAddSession:
        """Replace owner-reviewed content and invalidate prior pending proposals."""
        serialized, item_count, character_count = self._validate(selected_content)
        record = await self._owner_record(
            session, workspace=workspace, user=user, session_id=session_id
        )
        await self._ensure_active(session, record, workspace=workspace, user=user)
        record.encrypted_selected_content = self._cipher.encrypt(serialized)
        record.content_digest = self._digest(serialized)
        record.item_count = item_count
        record.character_count = character_count
        self._log("MCP review content updated", workspace, user, record.id)
        return record

    async def mint_confirmation(
        self, session: AsyncSession, *, workspace: Workspace, user: User, session_id: str,
        approval_ids: list[str] | None = None,
        reviewed_approval_ids: list[str] | None = None,
        selected_approval_ids: list[str] | None = None,
    ) -> str:
        """Mint one owner-bound token for one exact reviewed and selected proposal set."""
        record = await self._owner_record(
            session, workspace=workspace, user=user, session_id=session_id
        )
        await self._ensure_active(session, record, workspace=workspace, user=user)
        reviewed, selected = self._decision_identifiers(
            approval_ids=approval_ids,
            reviewed_approval_ids=reviewed_approval_ids,
            selected_approval_ids=selected_approval_ids,
        )
        token = secrets.token_urlsafe(32)
        request_hash = self._digest(f"{token}:reviewed:{reviewed}:selected:{selected}")
        record.confirmation_token_hash = request_hash
        record.confirmation_request_hash = request_hash
        record.confirmation_result = None
        self._log("MCP confirmation token minted", workspace, user, record.id)
        return token

    async def consume_confirmation(
        self, session: AsyncSession, *, workspace: Workspace, user: User, session_id: str,
        approval_ids: list[str] | None = None, token: str = "",
        reviewed_approval_ids: list[str] | None = None,
        selected_approval_ids: list[str] | None = None,
    ) -> dict[str, object] | None:
        record = await self._owner_record(
            session, workspace=workspace, user=user, session_id=session_id
        )
        await self._ensure_active(session, record, workspace=workspace, user=user)
        reviewed, selected = self._decision_identifiers(
            approval_ids=approval_ids,
            reviewed_approval_ids=reviewed_approval_ids,
            selected_approval_ids=selected_approval_ids,
        )
        expected = self._digest(f"{token}:reviewed:{reviewed}:selected:{selected}")
        if record.confirmation_request_hash == expected and record.confirmation_result is not None:
            return record.confirmation_result
        if not record.confirmation_token_hash or not secrets.compare_digest(
            record.confirmation_token_hash, expected
        ):
            raise McpSessionError("mcp_confirmation_invalid")
        record.confirmation_token_hash = None
        self._log("MCP confirmation token consumed", workspace, user, record.id)
        return None

    async def store_confirmation_result(
        self, session: AsyncSession, *, workspace: Workspace, user: User, session_id: str,
        approval_ids: list[str] | None = None,
        token: str = "",
        result: dict[str, object] | None = None,
        reviewed_approval_ids: list[str] | None = None,
        selected_approval_ids: list[str] | None = None,
    ) -> None:
        record = await self._owner_record(
            session, workspace=workspace, user=user, session_id=session_id
        )
        reviewed, selected = self._decision_identifiers(
            approval_ids=approval_ids,
            reviewed_approval_ids=reviewed_approval_ids,
            selected_approval_ids=selected_approval_ids,
        )
        if record.confirmation_request_hash != self._digest(
            f"{token}:reviewed:{reviewed}:selected:{selected}"
        ):
            raise McpSessionError("mcp_confirmation_invalid")
        record.confirmation_result = result or {}

    async def expire_due(self, session: AsyncSession, *, now: datetime | None = None) -> int:
        return await expire_due_mcp_sessions(session, now=now)

    async def _owner_record(
        self, session: AsyncSession, *, workspace: Workspace, user: User, session_id: str
    ) -> McpAddSession:
        record = await session.scalar(
            select(McpAddSession).where(
                McpAddSession.id == session_id,
                McpAddSession.workspace_id == workspace.id,
                McpAddSession.requested_by_user_id == user.id,
            )
        )
        if record is None:
            raise McpSessionNotFoundError("mcp_session_not_found")
        return record

    async def _ensure_active(
        self,
        session: AsyncSession,
        record: McpAddSession,
        *,
        workspace: Workspace,
        user: User,
        now: datetime | None = None,
    ) -> None:
        current = now or datetime.now(UTC)
        expires_at = record.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if record.status != "active" or expires_at <= current:
            self._expire(record)
            await reject_expired_pending_approvals(
                session,
                workspace_id=workspace.id,
                session_ids=[record.id],
                actor_user_id=user.id,
                now=current,
            )
            await session.commit()
            raise McpSessionExpiredError("mcp_session_expired")

    @staticmethod
    def _expire(record: McpAddSession) -> None:
        record.status = "expired"
        record.encrypted_selected_content = None
        record.confirmation_token_hash = None

    @staticmethod
    def _digest(value: str) -> str:
        return hashlib.sha256(value.encode()).hexdigest()

    @staticmethod
    def _approval_identifiers(approval_ids: list[str]) -> str:
        identifiers = sorted(set(approval_ids))
        if not identifiers:
            raise McpSessionError("mcp_confirmation_approvals_required")
        return ":".join(identifiers)

    @classmethod
    def _decision_identifiers(
        cls,
        *,
        approval_ids: list[str] | None,
        reviewed_approval_ids: list[str] | None,
        selected_approval_ids: list[str] | None,
    ) -> tuple[str, str]:
        if reviewed_approval_ids is None:
            reviewed_approval_ids = approval_ids
        if selected_approval_ids is None:
            selected_approval_ids = approval_ids
        if not reviewed_approval_ids or not selected_approval_ids:
            raise McpSessionError("mcp_confirmation_approvals_required")
        if (
            len(set(reviewed_approval_ids)) != len(reviewed_approval_ids)
            or len(set(selected_approval_ids)) != len(selected_approval_ids)
        ):
            raise McpSessionError("mcp_confirmation_approvals_must_be_unique")
        if set(selected_approval_ids) - set(reviewed_approval_ids):
            raise McpSessionError("mcp_confirmation_selection_invalid")
        return (
            cls._approval_identifiers(reviewed_approval_ids),
            cls._approval_identifiers(selected_approval_ids),
        )

    @staticmethod
    def _validate(values: list[SelectedContent]) -> tuple[str, int, int]:
        if not values or len(values) > MAX_ITEMS:
            raise McpSessionError("selected_content_item_limit")
        normalized: list[dict[str, str]] = []
        total = 0
        for value in values:
            if not value.origin.strip():
                raise McpSessionError("origin_required")
            if (value.question is None) != (value.answer is None):
                raise McpSessionError("question_answer_must_be_provided_together")
            if value.origin == "ai_notes.ask_knowledge":
                raise McpSessionError("ask_knowledge_origin_rejected")
            if value.answer_id is not None:
                raise McpSessionError("assistant_answer_origin_rejected")
            if len(value.content) > MAX_ITEM_CHARACTERS:
                raise McpSessionError("selected_content_item_too_large")
            total += len(value.content)
            item = {
                "source_label": value.source_label,
                "content": value.content,
                "role": value.role,
                "origin": value.origin,
            }
            if value.answer_id is not None:
                item["answer_id"] = value.answer_id
            if value.question is not None:
                item["question"] = value.question
            if value.answer is not None:
                item["answer"] = value.answer
            normalized.append(item)
        if total > MAX_TOTAL_CHARACTERS:
            raise McpSessionError("selected_content_total_too_large")
        return json.dumps(normalized, ensure_ascii=False, separators=(",", ":")), len(values), total

    @staticmethod
    def _log(message: str, workspace: Workspace, user: User, session_id: str) -> None:
        logger.info(
            "%s workspace_id=%s actor_email=%s session_id=%s",
            message,
            workspace.id,
            user.email.strip().casefold(),
            session_id,
        )


async def reject_expired_pending_approvals(
    session: AsyncSession,
    *,
    workspace_id: str | None = None,
    approval_ids: list[str] | None = None,
    session_ids: list[str] | None = None,
    actor_user_id: str | None = None,
    now: datetime | None = None,
) -> int:
    """Expire Add-to-Notes drafts and reject their pending approvals together."""
    current = now or datetime.now(UTC)
    statement = (
        select(ApprovalRequest, McpAddSession)
        .join(McpAddSession, ApprovalRequest.mcp_add_session_id == McpAddSession.id)
        .where(ApprovalRequest.status == "pending")
    )
    if workspace_id is not None:
        statement = statement.where(ApprovalRequest.workspace_id == workspace_id)
    if approval_ids is not None:
        if not approval_ids:
            return 0
        statement = statement.where(ApprovalRequest.id.in_(approval_ids))
    if session_ids is not None:
        if not session_ids:
            return 0
        statement = statement.where(McpAddSession.id.in_(session_ids))
    rows = list(await session.execute(statement.with_for_update()))
    rejected = 0
    for approval, record in rows:
        expires_at = record.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at > current and record.status != "expired":
            continue
        approval.status = "rejected"
        approval.decided_at = current
        approval.decided_by_user_id = actor_user_id
        if record.status == "active":
            McpAddSessionService._expire(record)
        rejected += 1
    return rejected


async def expire_due_mcp_sessions(
    session: AsyncSession, *, now: datetime | None = None
) -> int:
    """Clear expired host content and reject all linked pending proposals."""
    current = now or datetime.now(UTC)
    records = list(
        await session.scalars(
            select(McpAddSession)
            .where(McpAddSession.status == "active", McpAddSession.expires_at <= current)
            .with_for_update()
        )
    )
    for record in records:
        McpAddSessionService._expire(record)
    await reject_expired_pending_approvals(session, now=current)
    return len(records)
