"""Transactional quota reservations for synchronous personal-provider calls."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import ProviderQuotaLedger


class ProviderQuotaUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class QuotaReservation:
    ledger_id: str
    reserved_tokens: int


class ProviderQuotaService:
    """Coordinate token reservations across API processes without retaining API keys."""

    def __init__(self, *, fingerprint_secret: str) -> None:
        self._fingerprint_secret = fingerprint_secret.encode("utf-8")

    def fingerprint(self, api_key: str) -> str:
        return hmac.new(
            self._fingerprint_secret, api_key.encode("utf-8"), hashlib.sha256
        ).hexdigest()

    @staticmethod
    def _utc(value: datetime) -> datetime:
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)

    async def reserve(
        self,
        session: AsyncSession,
        *,
        provider: str,
        api_key: str,
        estimated_tokens: int,
        tokens_per_minute: int | None,
        requests_per_minute: int | None,
        tokens_per_day: int | None,
        requests_per_day: int | None,
    ) -> QuotaReservation:
        now = datetime.now(UTC)
        fingerprint = self.fingerprint(api_key)
        ledger = await session.scalar(
            select(ProviderQuotaLedger)
            .where(
                ProviderQuotaLedger.provider == provider,
                ProviderQuotaLedger.credential_fingerprint == fingerprint,
            )
            .with_for_update()
        )
        if ledger is None:
            ledger = ProviderQuotaLedger(
                provider=provider,
                credential_fingerprint=fingerprint,
                minute_started_at=now,
            )
            session.add(ledger)
            await session.flush()
        if now - self._utc(ledger.minute_started_at) >= timedelta(minutes=1):
            ledger.minute_started_at, ledger.minute_tokens, ledger.minute_requests = now, 0, 0
        if ledger.quota_day != now.date():
            ledger.quota_day, ledger.day_tokens, ledger.day_requests = now.date(), 0, 0
        if ledger.cooldown_until is not None and self._utc(ledger.cooldown_until) > now:
            raise ProviderQuotaUnavailableError("provider_cooldown_active")
        if (
            tokens_per_minute is not None
            and ledger.minute_tokens + estimated_tokens > tokens_per_minute
        ):
            raise ProviderQuotaUnavailableError("provider_token_quota_unavailable")
        if requests_per_minute is not None and ledger.minute_requests >= requests_per_minute:
            raise ProviderQuotaUnavailableError("provider_request_quota_unavailable")
        if tokens_per_day is not None and ledger.day_tokens + estimated_tokens > tokens_per_day:
            raise ProviderQuotaUnavailableError("provider_daily_token_quota_unavailable")
        if requests_per_day is not None and ledger.day_requests >= requests_per_day:
            raise ProviderQuotaUnavailableError("provider_daily_request_quota_unavailable")
        ledger.minute_tokens += estimated_tokens
        ledger.minute_requests += 1
        ledger.day_tokens += estimated_tokens
        ledger.day_requests += 1
        await session.commit()
        return QuotaReservation(ledger.id, estimated_tokens)

    async def complete(
        self, session: AsyncSession, *, reservation: QuotaReservation, actual_tokens: int | None
    ) -> None:
        ledger = await session.get(ProviderQuotaLedger, reservation.ledger_id, with_for_update=True)
        if ledger is None:
            return
        ledger.minute_tokens = max(0, ledger.minute_tokens - reservation.reserved_tokens)
        ledger.minute_tokens += (
            actual_tokens if actual_tokens is not None else reservation.reserved_tokens
        )
        ledger.day_tokens = max(0, ledger.day_tokens - reservation.reserved_tokens)
        ledger.day_tokens += actual_tokens if actual_tokens is not None else reservation.reserved_tokens
        ledger.consecutive_failures = 0
        ledger.cooldown_until = None
        await session.commit()

    async def fail(self, session: AsyncSession, *, reservation: QuotaReservation) -> None:
        ledger = await session.get(ProviderQuotaLedger, reservation.ledger_id, with_for_update=True)
        if ledger is None:
            return
        ledger.consecutive_failures += 1
        delay = min(60, 20 * ledger.consecutive_failures)
        ledger.cooldown_until = datetime.now(UTC) + timedelta(seconds=delay)
        await session.commit()
