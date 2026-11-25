"""Encrypted, bounded LLM request/response audit records for internal debugging."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.core.security import TokenCipher
from ai_notes.db.models import AiRun, LlmAuditRecord, User, Workspace

_SECRET_KEYS = {"api_key", "authorization", "cookie", "headers", "x-api-key"}


def _sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _sanitize(item)
            for key, item in value.items()
            if str(key).casefold() not in _SECRET_KEYS
        }
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    return value


class LlmAuditService:
    def __init__(self, *, enabled: bool, cipher: TokenCipher | None) -> None:
        self.enabled = enabled
        self.cipher = cipher

    async def record_attempts(
        self,
        session: AsyncSession,
        *,
        workspace: Workspace,
        user: User,
        run: AiRun,
        attempts: Iterable[dict[str, Any]],
    ) -> None:
        if not self.enabled or self.cipher is None:
            return
        for number, attempt in enumerate(attempts, start=1):
            request = attempt.get("request")
            response = attempt.get("response")
            session.add(
                LlmAuditRecord(
                    workspace_id=workspace.id,
                    ai_run_id=run.id,
                    requested_by_user_id=user.id,
                    provider=str(attempt.get("provider", "unknown")),
                    model=str(attempt.get("model", "unknown")),
                    attempt_number=number,
                    validation=_sanitize(attempt.get("validation", {})),
                    encrypted_request=self._encrypt(request),
                    encrypted_response=self._encrypt(response),
                )
            )

    def decrypt(self, value: str | None) -> object | None:
        if value is None or self.cipher is None:
            return None
        return json.loads(self.cipher.decrypt(value))

    def _encrypt(self, value: object) -> str | None:
        if value is None or self.cipher is None:
            return None
        return self.cipher.encrypt(json.dumps(_sanitize(value), ensure_ascii=False, sort_keys=True))

    async def purge_expired(self, session: AsyncSession, *, cutoff) -> int:
        deleted = await session.execute(
            delete(LlmAuditRecord).where(LlmAuditRecord.created_at < cutoff)
        )
        return deleted.rowcount or 0

    async def records_for_workspace(
        self, session: AsyncSession, *, workspace_id: str, limit: int, offset: int
    ) -> list[LlmAuditRecord]:
        return list(
            await session.scalars(
                select(LlmAuditRecord)
                .where(LlmAuditRecord.workspace_id == workspace_id)
                .order_by(LlmAuditRecord.created_at.desc(), LlmAuditRecord.id.desc())
                .limit(limit)
                .offset(offset)
            )
        )
