"""Quota-aware Groq adapter for asynchronous ingestion card generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class ChunkCardQuotaError(RuntimeError):
    """No configured Free-tier model can accept the work before the reset."""

    def __init__(self, retry_after_seconds: int = 60) -> None:
        super().__init__("groq_ingestion_quota_unavailable")
        self.retry_after_seconds = retry_after_seconds


MAX_DOCUMENT_OUTLINE_CHARACTERS = 16_000


@dataclass(frozen=True)
class GroqModelLimit:
    model: str
    context_tokens: int = 131_072
    max_completion_tokens: int = 65_536


@dataclass
class _Usage:
    minute_started: datetime
    day_started: datetime
    minute_tokens: int = 0
    day_tokens: int = 0
    minute_requests: int = 0
    day_requests: int = 0


class _Card(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    description: str = Field(min_length=1, max_length=800)
    importance: str = Field(pattern="^(core|supporting|boilerplate)$")
    coverage_roles: list[str] = Field(default_factory=list, max_length=4)


class _Cards(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cards: list[_Card]


class GroqChunkCardProvider:
    """Use the two approved GPT-OSS models without making ingestion best effort."""

    provider_name = "groq"

    def __init__(
        self,
        *,
        api_key: str | None,
        models: list[str],
        base_url: str,
        timeout_seconds: float,
        tokens_per_minute: int,
        tokens_per_day: int,
        requests_per_minute: int,
        requests_per_day: int,
        output_tokens_per_chunk: int,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key, self.models, self.base_url = (
            api_key,
            tuple(dict.fromkeys(models)),
            base_url.rstrip("/"),
        )
        self.model = self.models[0] if self.models else "unconfigured"
        self.timeout_seconds, self.client = timeout_seconds, client
        self.tokens_per_minute, self.tokens_per_day = tokens_per_minute, tokens_per_day
        self.requests_per_minute, self.requests_per_day = requests_per_minute, requests_per_day
        self.output_tokens_per_chunk = output_tokens_per_chunk
        now = datetime.now(UTC)
        self._usage = {model: _Usage(now, now) for model in self.models}

    def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool:
        return any(
            self._eligible(model, estimated_input_tokens, chunk_count) for model in self.models
        )

    def _eligible(self, model: str, input_tokens: int, chunk_count: int) -> bool:
        usage = self._usage[model]
        now = datetime.now(UTC)
        if now - usage.minute_started >= timedelta(minutes=1):
            usage.minute_started, usage.minute_tokens, usage.minute_requests = now, 0, 0
        if now.date() != usage.day_started.date():
            usage.day_started, usage.day_tokens, usage.day_requests = now, 0, 0
        total = input_tokens + chunk_count * self.output_tokens_per_chunk
        return (
            total + 700 <= GroqModelLimit(model).context_tokens
            and total <= self.tokens_per_minute - usage.minute_tokens
            and total <= self.tokens_per_day - usage.day_tokens
            and usage.minute_requests < self.requests_per_minute
            and usage.day_requests < self.requests_per_day
        )

    async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        if not self.api_key or not self.models:
            raise ChunkCardQuotaError(300)
        input_tokens = sum(max(1, len(str(chunk.get("text", ""))) // 4) for chunk in chunks) + 700
        model = next(
            (
                candidate
                for candidate in self.models
                if self._eligible(candidate, input_tokens, len(chunks))
            ),
            None,
        )
        if model is None:
            raise ChunkCardQuotaError(60)
        outline = _bounded_outline(chunks)
        request_chunks = [
            {
                "chunk_id": str(chunk["chunk_id"]),
                "heading": str(chunk.get("heading") or "Untitled"),
                "text": str(chunk.get("text") or ""),
            }
            for chunk in chunks
        ]
        card_schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["cards"],
            "properties": {
                "cards": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["chunk_id", "description", "importance", "coverage_roles"],
                        "properties": {
                            "chunk_id": {"type": "string"},
                            "description": {"type": "string", "minLength": 1, "maxLength": 800},
                            "importance": {
                                "type": "string",
                                "enum": ["core", "supporting", "boilerplate"],
                            },
                            "coverage_roles": {
                                "type": "array",
                                "maxItems": 4,
                                "items": {"type": "string"},
                            },
                        },
                    },
                }
            },
        }
        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "chunk_cards", "strict": True, "schema": card_schema},
            },
            "messages": [
                {
                    "role": "system",
                    "content": (
                        'Return JSON only: {"cards":[{"chunk_id":"...",'
                        '"description":"...","importance":'
                        '"core|supporting|boilerplate","coverage_roles":'
                        '["definition|mechanism|example|limitation|conclusion"]}]}. '
                        "Keep each description between 1 and 800 characters. "
                        "Choose at most four coverage roles per card. "
                        "Create one factual card per supplied chunk. Use the document outline "
                        "and section context; never copy source text or invent IDs."
                    ),
                },
                {
                    "role": "user",
                    "content": "DOCUMENT OUTLINE: "
                    + json.dumps(outline, ensure_ascii=False)
                    + "\nSECTION CHUNKS: "
                    + json.dumps(request_chunks, ensure_ascii=False),
                },
            ],
        }
        owns_client = self.client is None
        client = self.client or httpx.AsyncClient(timeout=self.timeout_seconds)
        try:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if response.status_code == 429:
                raise ChunkCardQuotaError(int(response.headers.get("retry-after", "60")))
            response.raise_for_status()
            data = response.json()
            raw = data["choices"][0]["message"]["content"]
            output = _Cards.model_validate_json(raw)
        except (
            httpx.HTTPError,
            KeyError,
            TypeError,
            json.JSONDecodeError,
            ValidationError,
        ) as error:
            raise RuntimeError("groq_chunk_card_request_failed") from error
        finally:
            if owns_client:
                await client.aclose()
        usage = data.get("usage", {}) if isinstance(data, dict) else {}
        consumed = int(
            usage.get("total_tokens", input_tokens + len(chunks) * self.output_tokens_per_chunk)
        )
        state = self._usage[model]
        state.minute_tokens += consumed
        state.day_tokens += consumed
        state.minute_requests += 1
        state.day_requests += 1
        # Groq reports remaining TPM/RPD in these headers. They are more
        # authoritative than our Free-tier seed whenever present.
        try:
            remaining_tokens = int(response.headers["x-ratelimit-remaining-tokens"])
            state.minute_tokens = max(
                state.minute_tokens, self.tokens_per_minute - remaining_tokens
            )
        except (KeyError, ValueError):
            pass
        try:
            remaining_requests = int(response.headers["x-ratelimit-remaining-requests"])
            state.day_requests = max(state.day_requests, self.requests_per_day - remaining_requests)
        except (KeyError, ValueError):
            pass
        return [
            {**card.model_dump(), "_model": model}
            for card in output.cards
            if card.chunk_id in {str(chunk["chunk_id"]) for chunk in chunks}
        ]


def _bounded_outline(chunks: list[dict[str, object]]) -> list[str]:
    """Keep context useful while preventing a large outline from dominating a request."""
    source_outline = chunks[0].get("document_outline", ()) if chunks else ()
    active_headings = [str(chunk.get("heading") or "Untitled") for chunk in chunks]
    outline: list[str] = []
    for heading in dict.fromkeys([*active_headings, *(str(item) for item in source_outline)]):
        projected_size = len(json.dumps([*outline, heading], ensure_ascii=False))
        if outline and projected_size > MAX_DOCUMENT_OUTLINE_CHARACTERS:
            break
        outline.append(heading)
    return outline
