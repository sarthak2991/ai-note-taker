"""Gemini structured chunk-card adapter with conservative sequential quotas."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import httpx
from pydantic import ValidationError

from ai_notes.integrations.groq_chunk_cards import (
    ChunkCardQuotaError,
    ProviderAuthenticationError,
    _Cards,
    _request_payload,
    _safe_validation_summary,
)

logger = logging.getLogger(__name__)


@dataclass
class _Usage:
    minute_started: datetime
    day_started: datetime
    minute_tokens: int = 0
    minute_requests: int = 0
    day_requests: int = 0


class GeminiChunkCardProvider:
    """One-request-at-a-time Gemini card provider; the caller owns sequencing."""

    provider_name = "gemini"
    model = "gemini-3.1-flash-lite"

    def __init__(
        self,
        *,
        api_key: str,
        models: list[str],
        tokens_per_minute: int = 250_000,
        requests_per_minute: int = 15,
        requests_per_day: int = 500,
        target_input_tokens: int = 45_000,
        output_tokens_per_chunk: int = 160,
        client: httpx.AsyncClient | None = None,
        before_request: Callable[[dict[str, object]], Awaitable[None]] | None = None,
    ) -> None:
        self.api_key, self.models, self.model = api_key, models, models[0]
        self.tokens_per_minute, self.requests_per_minute = tokens_per_minute, requests_per_minute
        self.requests_per_day, self.target_input_tokens = requests_per_day, target_input_tokens
        now = datetime.now(UTC)
        self.output_tokens_per_chunk, self.client, self.before_request, self._usage = (
            output_tokens_per_chunk,
            client,
            before_request,
            _Usage(now, now),
        )
        self.last_response: dict[str, object] | None = None

    def estimate_input_tokens(self, *, chunks: list[dict[str, object]]) -> int:
        return max(
            1,
            len(
                json.dumps(
                    _request_payload(
                        model=self.model,
                        chunks=chunks,
                        max_completion_tokens=len(chunks) * self.output_tokens_per_chunk,
                    ),
                    ensure_ascii=False,
                )
            )
            // 4,
        )

    def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool:
        now = datetime.now(UTC)
        if now - self._usage.minute_started >= timedelta(minutes=1):
            self._usage.minute_started = now
            self._usage.minute_tokens = 0
            self._usage.minute_requests = 0
        if now.date() != self._usage.day_started.date():
            self._usage.day_started = now
            self._usage.day_requests = 0
        total = estimated_input_tokens + chunk_count * self.output_tokens_per_chunk
        return (
            estimated_input_tokens <= self.target_input_tokens
            and total <= 1_000_000
            and total <= self.tokens_per_minute - self._usage.minute_tokens
            and self._usage.minute_requests < self.requests_per_minute
            and self._usage.day_requests < self.requests_per_day
        )

    async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        self.last_response = None
        estimate = self.estimate_input_tokens(chunks=chunks)
        if not self.can_accept(estimated_input_tokens=estimate, chunk_count=len(chunks)):
            raise ChunkCardQuotaError(60)
        owns = self.client is None
        client = self.client or httpx.AsyncClient(timeout=120)
        try:
            last_error: Exception | None = None
            for model in self.models:
                try:
                    payload = _request_payload(
                        model=model,
                        chunks=chunks,
                        max_completion_tokens=len(chunks) * self.output_tokens_per_chunk,
                    )
                    messages = payload["messages"]
                    body = {
                        "systemInstruction": {"parts": [{"text": messages[0]["content"]}]},
                        "contents": [{"role": "user", "parts": [{"text": messages[1]["content"]}]}],
                        "generationConfig": {
                            "temperature": 0,
                            "maxOutputTokens": payload["max_completion_tokens"],
                            "responseMimeType": "application/json",
                            "thinkingConfig": {"thinkingLevel": "MINIMAL"},
                        },
                    }
                    if self.before_request is not None:
                        await self.before_request(body)
                    response = await client.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                        headers={"x-goog-api-key": self.api_key},
                        json=body,
                    )
                    response.raise_for_status()
                    data = response.json()
                    self.last_response = data if isinstance(data, dict) else None
                    cards = _Cards.model_validate_json(data["candidates"][0]["content"]["parts"][0]["text"]).cards
                    self.model = model
                    break
                except httpx.HTTPStatusError as error:
                    if error.response.status_code in {401, 403}:
                        raise ProviderAuthenticationError("gemini", error.response.status_code) from error
                    logger.warning(
                        "Gemini card request failed scope=system "
                        "operation_id=chunk_card_generation provider=gemini model=%s error_type=%s "
                        "validation=not_applicable",
                        model,
                        type(error).__name__,
                    )
                    last_error = error
                except (
                    httpx.HTTPError,
                    KeyError,
                    IndexError,
                    TypeError,
                    ValidationError,
                    ValueError,
                ) as error:
                    logger.warning(
                        "Gemini card request failed scope=system "
                        "operation_id=chunk_card_generation "
                        "provider=gemini model=%s error_type=%s validation=%s",
                        model,
                        type(error).__name__,
                        _safe_validation_summary(error)
                        if isinstance(error, ValidationError)
                        else "not_applicable",
                    )
                    last_error = error
            else:
                raise RuntimeError("gemini_chunk_card_request_failed") from last_error
        except ProviderAuthenticationError:
            raise
        except RuntimeError as error:
            raise RuntimeError("gemini_chunk_card_request_failed") from error
        finally:
            if owns:
                await client.aclose()
        self._usage.minute_tokens += estimate + len(chunks) * self.output_tokens_per_chunk
        self._usage.minute_requests += 1
        self._usage.day_requests += 1
        return [{**card.model_dump(), "_model": model} for card in cards]
