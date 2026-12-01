"""Quota-aware Groq adapter for asynchronous ingestion card generation."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger(__name__)

CHUNK_CARD_SYSTEM_PROMPT = """You are a factual knowledge-card extraction system.

Given a set of document chunks, generate exactly one knowledge card per supplied chunk.

Return valid JSON only, following this schema:

{
  "cards": [
    {
      "chunk_id": "...",
      "description": "...",
      "has_equation": false,
      "has_table": false,
      "importance": "core",
      "coverage_roles": ["definition"],
      "topics": ["topic one"]
    }
  ]
}

### Description rules

- Write 1–2 concise, factual sentences (1–400 characters total).
- Capture the chunk's central information, preserving important technical terms and distinctions.
- Use the section path only to interpret the chunk's context.
- Base every factual claim on the supplied chunk; do not introduce external knowledge or unsupported inferences.
- Paraphrase rather than copy source sentences.
- If the chunk is incomplete or ambiguous, describe only what can be established reliably.
- Avoid generic descriptions such as "This section discusses..." when a specific factual statement is possible.

### Retrieval metadata

- `has_equation`: true only when the chunk contains a mathematical equation, formula, or symbol.
- `has_table`: true only when the chunk contains tabular data or a table.

### Importance classification

Choose exactly one:

- **core:** Essential concepts, principal findings, central mechanisms, or key conclusions.
- **supporting:** Evidence, examples, explanations, implementation details, or secondary findings that support central concepts.
- **boilerplate:** Administrative, repetitive, navigational, or non-substantive content.

Assign importance based on the chunk's contribution to the document, not its length or technical complexity.

### Coverage roles

Choose 1–4 distinct roles from:

- **definition:** Introduces or characterizes a concept, term, or entity.
- **mechanism:** Explains how or why a process, method, or relationship works.
- **example:** Provides a concrete instance, experiment, application, or illustration.
- **limitation:** Describes restrictions, weaknesses, assumptions, or failure conditions.
- **conclusion:** States a result, finding, implication, or takeaway.

Assign only roles directly supported by the chunk. Do not force additional roles.

### Topics

- Extract up to 5 short, distinct topics or answerable questions directly supported by the chunk.
- Use specific noun phrases, not generic labels such as "overview" or "details".
- Return an empty list only when no useful topic can be established.

### Output constraints

- Produce exactly one card for each supplied chunk.
- Preserve each chunk_id exactly as provided.
- Preserve the input chunk order.
- Do not invent chunk IDs.
- Do not merge or omit chunks.
- Use only the specified JSON keys.
- Do not include Markdown, comments, explanations, or text outside the JSON object."""


class ChunkCardQuotaError(RuntimeError):
    """No configured Free-tier model can accept the work before the reset."""

    def __init__(self, retry_after_seconds: int = 60) -> None:
        super().__init__("groq_ingestion_quota_unavailable")
        self.retry_after_seconds = retry_after_seconds


class ProviderAuthenticationError(RuntimeError):
    """The configured provider credential was rejected by the provider."""

    def __init__(self, provider_name: str, status_code: int) -> None:
        super().__init__(f"{provider_name}_authentication_failed")
        self.provider_name = provider_name
        self.status_code = status_code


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
    description: str = Field(min_length=1, max_length=400)
    has_equation: bool = False
    has_table: bool = False
    importance: str = Field(pattern="^(core|supporting|boilerplate)$")
    coverage_roles: list[str] = Field(default_factory=list, max_length=4)
    topics: list[str] = Field(default_factory=list, max_length=5)


class _Cards(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cards: list[_Card]


def _safe_validation_summary(error: ValidationError) -> str:
    """Describe schema failures without retaining a model's potentially private output."""
    details = []
    for item in error.errors(include_input=False)[:5]:
        location = ".".join(str(part) for part in item["loc"])
        details.append(f"{location}: {item['type']}")
    return "; ".join(details) or "unknown_validation_error"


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
        target_input_tokens: int | None = None,
        client: httpx.AsyncClient | None = None,
        before_request: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        provider_name: str = "groq",
    ) -> None:
        self.api_key, self.models, self.base_url = (
            api_key,
            tuple(dict.fromkeys(models)),
            base_url.rstrip("/"),
        )
        self.model = self.models[0] if self.models else "unconfigured"
        self.timeout_seconds, self.client = timeout_seconds, client
        self.provider_name = provider_name
        self.before_request = before_request
        self.last_response: dict[str, Any] | None = None
        self.tokens_per_minute, self.tokens_per_day = tokens_per_minute, tokens_per_day
        self.requests_per_minute, self.requests_per_day = requests_per_minute, requests_per_day
        self.output_tokens_per_chunk = output_tokens_per_chunk
        self.target_input_tokens = target_input_tokens
        now = datetime.now(UTC)
        self._usage = {model: _Usage(now, now) for model in self.models}

    def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool:
        return any(
            self._eligible(model, estimated_input_tokens, chunk_count) for model in self.models
        )

    def estimate_input_tokens(self, *, chunks: list[dict[str, object]]) -> int:
        """Estimate the actual serialized prompt, excluding reserved completion tokens."""
        payload = _request_payload(
            model=self.model,
            chunks=chunks,
            max_completion_tokens=self._max_completion_tokens(self.model, chunks),
            provider_name=self.provider_name,
        )
        return max(1, len(json.dumps(payload, ensure_ascii=False)) // 4)

    def _max_completion_tokens(self, model: str, chunks: list[dict[str, object]]) -> int:
        return min(
            len(chunks) * self.output_tokens_per_chunk,
            GroqModelLimit(model).max_completion_tokens,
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
            (self.target_input_tokens is None or input_tokens <= self.target_input_tokens)
            and
            total + 700 <= GroqModelLimit(model).context_tokens
            and total <= self.tokens_per_minute - usage.minute_tokens
            and total <= self.tokens_per_day - usage.day_tokens
            and usage.minute_requests < self.requests_per_minute
            and usage.day_requests < self.requests_per_day
        )

    async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        self.last_response = None
        if not self.api_key or not self.models:
            raise ChunkCardQuotaError(300)
        input_tokens = self.estimate_input_tokens(chunks=chunks)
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
        payload = _request_payload(
            model=model,
            chunks=chunks,
            max_completion_tokens=self._max_completion_tokens(model, chunks),
            provider_name=self.provider_name,
        )
        owns_client = self.client is None
        client = self.client or httpx.AsyncClient(timeout=self.timeout_seconds)
        try:
            if self.before_request is not None:
                await self.before_request(payload)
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
            self.last_response = data if isinstance(data, dict) else None
            raw = data["choices"][0]["message"]["content"]
            output = _Cards.model_validate_json(raw)
        except httpx.HTTPError as error:
            if isinstance(error, httpx.HTTPStatusError) and error.response.status_code in {401, 403}:
                raise ProviderAuthenticationError(self.provider_name, error.response.status_code) from error
            logger.warning(
                "Chunk-card request failed scope=system operation_id=chunk_card_generation "
                "provider=%s model=%s error_type=%s validation=not_applicable",
                self.provider_name,
                model,
                type(error).__name__,
            )
            raise RuntimeError("groq_chunk_card_request_failed") from error
        except (
            KeyError,
            TypeError,
            json.JSONDecodeError,
            ValidationError,
        ) as error:
            logger.warning(
                "Chunk-card request failed scope=system operation_id=chunk_card_generation "
                "provider=%s model=%s error_type=%s validation=%s",
                self.provider_name,
                model,
                type(error).__name__,
                _safe_validation_summary(error)
                if isinstance(error, ValidationError)
                else "not_applicable",
            )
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


def _request_payload(
    *,
    model: str,
    chunks: list[dict[str, object]],
    max_completion_tokens: int,
    provider_name: str = "groq",
) -> dict[str, Any]:
    """Build the exact card request used both for token estimation and submission."""
    request_chunks = [
        {
            "chunk_id": str(chunk["chunk_id"]),
            "section_path": str(chunk.get("heading") or "Untitled"),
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
                    "required": [
                        "chunk_id", "description", "has_equation", "has_table", "importance",
                        "coverage_roles",
                        "topics",
                    ],
                    "properties": {
                        "chunk_id": {"type": "string"},
                        "description": {"type": "string", "minLength": 1, "maxLength": 400},
                        "has_equation": {"type": "boolean"},
                        "has_table": {"type": "boolean"},
                        "importance": {
                            "type": "string",
                            "enum": ["core", "supporting", "boilerplate"],
                        },
                        "coverage_roles": {
                            "type": "array",
                            "maxItems": 4,
                            "items": {"type": "string"},
                        },
                        "topics": {
                            "type": "array",
                            "maxItems": 5,
                            "items": {"type": "string", "minLength": 1, "maxLength": 160},
                        },
                    },
                },
            }
        },
    }
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0,
        "max_completion_tokens": max_completion_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "chunk_cards", "strict": True, "schema": card_schema},
        },
        "messages": [
            {
                "role": "system",
                "content": CHUNK_CARD_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": "SECTION CHUNKS: " + json.dumps(request_chunks, ensure_ascii=False),
            },
        ],
    }
    if provider_name == "openrouter":
        payload["reasoning_effort"] = "none"
    elif provider_name == "nvidia_nim":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload
