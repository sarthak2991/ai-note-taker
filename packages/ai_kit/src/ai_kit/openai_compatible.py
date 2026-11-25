"""Reusable JSON client for OpenAI-compatible chat-completions APIs."""

import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from ai_kit.config import ChatProviderConfig

logger = logging.getLogger(__name__)


class ProviderConfigurationError(RuntimeError):
    pass


class ModelRequestError(RuntimeError):
    pass


MODEL_FAILURE_COOLDOWN_SECONDS = 20
MODEL_FAILURE_MAX_COOLDOWN_SECONDS = 60


@dataclass(frozen=True)
class ModelResponse:
    content: str
    model: str
    usage: dict[str, int | str]
    raw: dict[str, Any]


@dataclass
class _ModelHealth:
    failures: int = 0
    unhealthy_until: float = 0.0
    last_used_at: float = 0.0


class OpenAICompatibleJsonClient:
    """Call a configurable chat endpoint with bounded model fallback.

    The caller owns prompts and validation, keeping this package independent of
    any application's domain model.
    """

    def __init__(
        self,
        config: ChatProviderConfig,
        *,
        client: httpx.AsyncClient | None = None,
        before_request: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> None:
        self.config = config
        self.models = tuple(
            dict.fromkeys(model.strip() for model in config.models if model.strip())
        )
        self.model = self.models[0] if self.models else "unconfigured"
        self.base_url = config.base_url.rstrip("/")
        self.api_key = config.api_key
        self.timeout_seconds = config.timeout_seconds
        self.max_retries = config.max_retries
        self.client = client
        self.before_request = before_request
        self.last_response: dict[str, Any] | None = None
        self._health = {model: _ModelHealth() for model in self.models}

    async def complete_json(
        self,
        *,
        messages: list[dict[str, str]],
        api_key: str | None = None,
        temperature: float = 0,
        extra_body: dict[str, Any] | None = None,
    ) -> ModelResponse:
        active_key = api_key or self.api_key
        if not active_key:
            raise ProviderConfigurationError("Provider API key is not configured.")
        if not self.models:
            raise ProviderConfigurationError("No provider models are configured.")
        payload: dict[str, Any] = {
            "temperature": temperature,
            "response_format": {"type": "json_object"},
            "messages": messages,
            **(extra_body or {}),
        }
        raw, model = await self.dispatch(payload, active_key)
        usage_value = raw.get("usage")
        usage = usage_value if isinstance(usage_value, dict) else {}
        filtered_usage = {
            key: value
            for key, value in usage.items()
            if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
            and isinstance(value, int | str)
        }
        return ModelResponse(self.output_text(raw), model, filtered_usage, raw)

    async def dispatch(
        self, payload: dict[str, Any], api_key: str
    ) -> tuple[dict[str, Any], str]:
        attempted: set[str] = set()
        errors: list[Exception] = []
        for _ in range(min(len(self.models), self.max_retries + 1)):
            model = self._select_model(attempted)
            if model is None:
                break
            attempted.add(model)
            try:
                result = await self._post({**payload, "model": model}, api_key)
            except ModelRequestError as error:
                self._record_failure(model)
                logger.warning(
                    "Model request failed scope=system operation_id=model_dispatch "
                    "model=%s error_type=%s",
                    model,
                    type(error.__cause__ or error).__name__,
                )
                errors.append(error)
                continue
            self._record_success(model)
            return result, model
        raise ModelRequestError("Request failed for all configured models.") from (
            errors[-1] if errors else None
        )

    async def _post(self, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        self.last_response = None
        owns_client = self.client is None
        client = self.client or httpx.AsyncClient(timeout=self.timeout_seconds)
        try:
            try:
                if self.before_request is not None:
                    await self.before_request(payload)
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
            except httpx.RequestError as error:
                raise ModelRequestError("Provider request failed.") from error
            if response.status_code >= 400:
                detail = self._safe_error_detail(response)
                raise ModelRequestError(
                    f"Provider request failed with status {response.status_code}"
                    f"{f': {detail}' if detail else '.'}"
                )
            try:
                data = response.json()
            except json.JSONDecodeError as error:
                raise ModelRequestError("Provider returned invalid JSON.") from error
            if not isinstance(data, dict):
                raise ModelRequestError("Provider returned an invalid response.")
            self.last_response = data
            return data
        finally:
            if owns_client:
                await client.aclose()

    def _select_model(self, attempted: set[str]) -> str | None:
        now = time.monotonic()
        candidates = [
            (health.last_used_at, health.failures, model)
            for model, health in self._health.items()
            if model not in attempted and health.unhealthy_until <= now
        ]
        if not candidates:
            return None
        candidates.sort()
        return candidates[0][2]

    def _record_success(self, model: str) -> None:
        health = self._health[model]
        health.failures = 0
        health.unhealthy_until = 0
        health.last_used_at = time.monotonic()

    def _record_failure(self, model: str) -> None:
        health = self._health[model]
        health.failures += 1
        health.last_used_at = time.monotonic()
        health.unhealthy_until = health.last_used_at + min(
            MODEL_FAILURE_MAX_COOLDOWN_SECONDS,
            MODEL_FAILURE_COOLDOWN_SECONDS * health.failures,
        )

    @staticmethod
    def output_text(payload: dict[str, Any]) -> str:
        try:
            content = payload["choices"][0]["message"]["content"]
        except (IndexError, KeyError, TypeError) as error:
            raise ModelRequestError("Provider response did not contain output text.") from error
        if not isinstance(content, str):
            raise ModelRequestError("Provider response did not contain output text.")
        return content

    @staticmethod
    def _safe_error_detail(response: httpx.Response) -> str | None:
        """Return a bounded provider error reason without retaining credential values."""
        try:
            payload = response.json()
        except json.JSONDecodeError:
            return None
        error = payload.get("error") if isinstance(payload, dict) else None
        detail = error.get("message") if isinstance(error, dict) else None
        if not isinstance(detail, str):
            return None
        normalized = " ".join(detail.split())[:180]
        return re.sub(
            r"(?i)\\b(bearer|token|api[ _-]?key)\\b\\s+[^\\s,;]+",
            r"\\1 [redacted]",
            normalized,
        )
