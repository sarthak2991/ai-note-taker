# ruff: noqa: E501

import json
import logging
import re
import time
from contextvars import ContextVar
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from ai_kit import ChatProviderConfig
from ai_kit.openai_compatible import (
    ModelRequestError,
    OpenAICompatibleJsonClient,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.services import assistant_prompts
from ai_notes.services.assistant_outputs import (
    AnswerRetrievalOutput,
    EvaluationRouterBatchOutput,
    EvaluationUpdateBatchOutput,
    EvaluationMcpUpdateBatchOutput,
    UpdateTargetExtractionOutput,
    UnmappedUpdateRoutingOutput,
    parse_route_output,
)
from ai_notes.services.assistant_routes import AssistantRoute
from ai_notes.services.provider_quota import ProviderQuotaService, ProviderQuotaUnavailableError

logger = logging.getLogger(__name__)
_best_fit_manages_provider_failure_logs: ContextVar[bool] = ContextVar(
    "best_fit_manages_provider_failure_logs", default=False
)


CREATE_NOTE_SYSTEM_PROMPT = assistant_prompts.CREATE_NOTE_SYSTEM_PROMPT
MERGE_NOTE_SYSTEM_PROMPT = assistant_prompts.MERGE_NOTE_SYSTEM_PROMPT
GENERAL_ANSWER_SYSTEM_PROMPT = assistant_prompts.GENERAL_ANSWER_SYSTEM_PROMPT
GROUNDED_ANSWER_SYSTEM_PROMPT = assistant_prompts.GROUNDED_ANSWER_SYSTEM_PROMPT
UPDATE_NOTE_SYSTEM_PROMPT = assistant_prompts.UPDATE_NOTE_SYSTEM_PROMPT
COMBINED_ANSWER_SYSTEM_PROMPT = assistant_prompts.COMBINED_ANSWER_SYSTEM_PROMPT


def assistant_system_prompt(*, route: AssistantRoute) -> str:
    """Select the least-privileged instruction set for an assistant route."""
    return assistant_prompts.assistant_system_prompt(route=route)


class GenerativeAiError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.metadata = metadata or {}


class GenerativeAiAuthenticationError(GenerativeAiError):
    """A provider rejected the configured assistant credential."""

    def __init__(self, provider_name: str, status_code: int) -> None:
        super().__init__(f"{provider_name}_authentication_failed")
        self.provider_name = provider_name
        self.status_code = status_code


class GenerativeAiConfigurationError(GenerativeAiError):
    pass


class NoEnabledEligibleModelError(GenerativeAiConfigurationError):
    code = "no_enabled_eligible_model"


@dataclass(frozen=True)
class GroundingSource:
    ref: str
    note_id: str | None
    drive_file_id: str
    name: str
    revision_id: str | None
    content: str
    attachment_id: str | None = None
    source_type: str = "note"
    section_path: tuple[str, ...] = ()
    line_start: int | None = None
    line_end: int | None = None
    parent_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ImageInput:
    """A bounded image supplied to a vision-capable update request."""

    mime_type: str
    data: bytes


@dataclass(frozen=True)
class GeneratedCitation:
    source_ref: str
    name: str | None = None
    url: str | None = None


@dataclass(frozen=True)
class GeneratedProposal:
    operation: str
    target_id: str | None
    name: str | None
    content: str | None
    tag_ids: tuple[str, ...]
    preview: str
    reason: str
    source_refs: tuple[str, ...] = ()
    patches: tuple["SectionPatch", ...] = ()


@dataclass(frozen=True)
class SectionPatch:
    section: str
    operation: str
    content: str
    source_refs: tuple[str, ...] = ()
    text_anchor: str | None = None


@dataclass(frozen=True)
class GeneratedResult:
    kind: str
    answer: str | None = None
    citations: tuple[GeneratedCitation, ...] = ()
    proposal: GeneratedProposal | None = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class RuleForCombination:
    """A scoped rule supplied to the local policy-combination model."""

    id: str
    version: int
    scope_type: str
    priority: int
    instruction: str


class GenerativeAiProvider(Protocol):
    provider_name: str
    model: str

    async def generate(
        self,
        *,
        prompt: str,
        route: AssistantRoute,
        sources: list[GroundingSource],
        instructions: list[str],
        safety_identifier: str,
        api_key: str | None = None,
        api_keys: dict[str, str] | None = None,
        conversation_context: list[str] | None = None,
        allow_general_knowledge: bool = False,
        images: list[ImageInput] | None = None,
        max_completion_tokens: int | None = None,
        include_default_create_guidance: bool = False,
    ) -> GeneratedResult: ...


class _CitationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_ref: str = Field(min_length=1, max_length=80)
    name: str | None = Field(default=None, max_length=200)
    url: str | None = Field(default=None, max_length=2_048)


class _ProposalOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: str
    target_id: str | None
    name: str | None
    content: str | None
    tag_ids: list[str]
    preview: str
    reason: str
    source_refs: list[str] = Field(default_factory=list)
    patches: list["_SectionPatchOutput"] = Field(default_factory=list)


class _SectionPatchOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    section: str = Field(min_length=1)
    operation: str = Field(pattern="^(add|replace|remove)$")
    content: str = ""
    source_refs: list[str] = Field(default_factory=list)
    text_anchor: str | None = Field(default=None, min_length=8, max_length=20_000)


class _AssistantOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str = Field(pattern="^(answer|proposal)$")
    answer: str | None
    citations: list[_CitationOutput]
    proposal: _ProposalOutput | None


class GroqChatProvider(OpenAICompatibleJsonClient):
    """Groq Chat Completions adapter with bounded model fallback."""

    provider_name = "groq"

    def __init__(
        self,
        *,
        api_key: str | None,
        models: list[str],
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_seconds: float = 120.0,
        max_completion_tokens: int = 2_048,
        context_window_tokens: int = 131_072,
        tokens_per_minute: int | None = None,
        requests_per_minute: int | None = None,
        tokens_per_day: int | None = None,
        requests_per_day: int | None = None,
        max_retries: int = 2,
        client: httpx.AsyncClient | None = None,
        provider_name: str = "groq",
        supports_vision: bool = False,
    ) -> None:
        super().__init__(
            ChatProviderConfig(
                api_key=api_key,
                models=tuple(models),
                base_url=base_url,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            ),
            client=client,
        )
        self.max_completion_tokens = max_completion_tokens
        self.provider_name = provider_name
        self.supports_vision = supports_vision
        self.context_window_tokens = context_window_tokens
        self.tokens_per_minute = tokens_per_minute
        self.requests_per_minute = requests_per_minute
        self.tokens_per_day = tokens_per_day
        self.requests_per_day = requests_per_day
        self._quota_window_started = time.monotonic()
        self._quota_tokens_used = 0

    def create_input_token_capacity(
        self, *, completion_tokens: int, safety_margin_tokens: int
    ) -> int:
        """Return the conservative input capacity shared by every fallback model.

        The configured per-minute allowance is a per-request ceiling: a request
        larger than it cannot be admitted even before considering the context
        window.  Operators can omit it for providers without a known quota.
        """
        total_limit = self.context_window_tokens
        if self.tokens_per_minute is not None:
            if time.monotonic() - self._quota_window_started >= 60:
                self._quota_window_started = time.monotonic()
                self._quota_tokens_used = 0
            total_limit = min(total_limit, max(0, self.tokens_per_minute - self._quota_tokens_used))
        return total_limit - completion_tokens - safety_margin_tokens

    async def generate(
        self,
        *,
        prompt: str,
        route: AssistantRoute,
        sources: list[GroundingSource],
        instructions: list[str],
        safety_identifier: str,
        api_key: str | None = None,
        api_keys: dict[str, str] | None = None,
        conversation_context: list[str] | None = None,
        allow_general_knowledge: bool = False,
        images: list[ImageInput] | None = None,
        max_completion_tokens: int | None = None,
        include_default_create_guidance: bool = False,
    ) -> GeneratedResult:
        self.last_request = None
        active_key = (api_keys or {}).get(self.provider_name) or api_key or self.api_key
        if not active_key:
            raise GenerativeAiConfigurationError(f"{self.provider_name} API key is not configured.")
        if not self.models:
            raise GenerativeAiConfigurationError(f"No {self.provider_name} models are configured.")

        messages = assistant_prompts.build_legacy_messages(
            route=route,
            prompt=prompt,
            sources=sources,
            instructions=instructions,
            conversation_context=conversation_context,
            images=images,
            include_default_create_guidance=include_default_create_guidance,
        )
        payload = {
            "temperature": 0,
            "max_completion_tokens": max_completion_tokens or self.max_completion_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": messages.system},
                {"role": "user", "content": messages.user},
            ],
        }
        if route != AssistantRoute.GENERAL_ANSWER:
            if self.provider_name == "openrouter":
                payload["reasoning_effort"] = "none"
            elif self.provider_name == "nvidia_nim":
                payload["chat_template_kwargs"] = {"enable_thinking": False}
        self.last_request = payload
        response_data, model = await self._dispatch(payload, active_key)
        raw_text = self._output_text(response_data)
        try:
            output = parse_route_output(route=route, raw_text=raw_text)
        except ValidationError as error:
            raise GenerativeAiError(
                f"{self.provider_name} returned an invalid structured response."
            ) from error
        if isinstance(output, AnswerRetrievalOutput):
            return GeneratedResult(
                kind="answer", answer=output.model_dump_json(), metadata={"model": model}
            )
        proposal = (
            GeneratedProposal(
                operation=output.proposal.operation,
                target_id=output.proposal.target_id,
                name=output.proposal.name,
                content=output.proposal.content,
                tag_ids=tuple(output.proposal.tag_ids),
                preview=output.proposal.preview,
                reason=output.proposal.reason,
                source_refs=tuple(output.proposal.source_refs),
                patches=tuple(
                    SectionPatch(
                        value.section,
                        value.operation,
                        value.content,
                        tuple(value.source_refs),
                        value.text_anchor,
                    )
                    for value in output.proposal.patches
                ),
            )
            if output.proposal
            else None
        )
        usage = response_data.get("usage") if isinstance(response_data.get("usage"), dict) else {}
        metadata = {
            key: value
            for key, value in usage.items()
            if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
            and isinstance(value, int | str)
        }
        prompt_details = usage.get("prompt_tokens_details")
        if isinstance(prompt_details, dict) and isinstance(
            prompt_details.get("cached_tokens"), int | str
        ):
            metadata["cached_tokens"] = prompt_details["cached_tokens"]
        metadata["model"] = model
        total_tokens = metadata.get("total_tokens")
        if isinstance(total_tokens, int):
            self._quota_tokens_used += total_tokens
        answer = (
            output.model_dump_json()
            if isinstance(
                output,
                (
                    EvaluationRouterBatchOutput,
                    EvaluationUpdateBatchOutput,
                    EvaluationMcpUpdateBatchOutput,
                    UpdateTargetExtractionOutput,
                    UnmappedUpdateRoutingOutput,
                ),
            )
            else output.answer
        )
        return GeneratedResult(
            kind=output.kind,
            answer=answer,
            citations=tuple(
                GeneratedCitation(value.source_ref, name=value.name, url=value.url)
                for value in output.citations
            ),
            proposal=proposal,
            metadata=metadata,
        )
    async def _dispatch(self, payload: dict[str, Any], api_key: str) -> tuple[dict[str, Any], str]:
        """Keep the AI Notes error contract over the reusable transport."""
        try:
            return await self.dispatch(payload, api_key)
        except ModelRequestError as error:
            raise GenerativeAiError(
                f"{self.provider_name} request failed for all configured models."
            ) from error

    @staticmethod
    def _output_text(payload: dict[str, Any]) -> str:
        try:
            return OpenAICompatibleJsonClient.output_text(payload)
        except ModelRequestError as error:
            raise GenerativeAiError("Provider response did not contain output text.") from error


class BestFitGenerativeAiProvider:
    """Choose the smallest configured provider that can fit an exact request estimate."""

    provider_name = "best_fit"

    def __init__(
        self,
        providers: list[Any],
        *,
        quota_service: ProviderQuotaService | None = None,
    ) -> None:
        self.providers = providers
        self.model = "best-fit"
        self.last_provider: Any | None = None
        self.last_response: dict[str, Any] | None = None
        self.last_attempts: list[dict[str, Any]] = []
        self._before_request = None
        self._attempt_observer: Callable[[dict[str, Any]], None] | None = None
        self.quota_service = quota_service

    def set_attempt_observer(
        self, observer: Callable[[dict[str, Any]], None] | None
    ) -> None:
        """Set an optional observer notified after each provider attempt is recorded."""
        self._attempt_observer = observer

    @property
    def before_request(self):
        return self._before_request

    @before_request.setter
    def before_request(self, callback) -> None:
        self._before_request = callback
        for provider in self.providers:
            provider.before_request = callback

    def create_input_token_capacity(
        self, *, completion_tokens: int, safety_margin_tokens: int
    ) -> int:
        capacities = [
            provider.create_input_token_capacity(
                completion_tokens=completion_tokens,
                safety_margin_tokens=safety_margin_tokens,
            )
            for provider in self.providers
        ]
        return max(capacities, default=0)

    async def generate(self, **kwargs: Any) -> GeneratedResult:
        self.last_response = None
        self.last_attempts = []
        quota_session = kwargs.pop("quota_session", None)
        enabled_models = kwargs.pop("enabled_models", None)
        log_context = kwargs.pop("log_context", None)
        log_scope = self._log_scope(log_context)
        api_keys = kwargs.get("api_keys") or {}
        completion = int(
            kwargs.get("max_completion_tokens")
            or max(
                (getattr(provider, "max_completion_tokens", 2_048) for provider in self.providers),
                default=2_048,
            )
        )
        estimated_input = self._estimate(kwargs)
        images = kwargs.get("images") or []
        candidates = []
        for index, provider in enumerate(self.providers):
            if (
                isinstance(enabled_models, dict)
                and provider.provider_name in enabled_models
                and provider.model not in enabled_models[provider.provider_name]
            ):
                continue
            if provider.provider_name not in api_keys and not provider.api_key:
                continue
            if images and not provider.supports_vision:
                continue
            capacity = provider.create_input_token_capacity(
                completion_tokens=completion, safety_margin_tokens=512
            )
            if estimated_input <= capacity:
                candidates.append((capacity, index, provider))
        if not candidates:
            if isinstance(enabled_models, dict):
                raise NoEnabledEligibleModelError(
                    "No enabled eligible model is configured for this request."
                )
            raise GenerativeAiConfigurationError("No configured provider can fit this request.")
        failures: list[str] = []
        last_error_code: str | None = None
        last_error_metadata: dict[str, object] = {}
        for _, _, provider in sorted(candidates, key=lambda value: (value[0], value[1])):
            reservation = None
            active_key = api_keys.get(provider.provider_name) or provider.api_key
            if self.quota_service is not None and isinstance(quota_session, AsyncSession):
                if active_key:
                    try:
                        reservation = await self.quota_service.reserve(
                            quota_session,
                            provider=provider.provider_name,
                            api_key=active_key,
                            estimated_tokens=estimated_input + completion,
                            tokens_per_minute=provider.tokens_per_minute,
                            requests_per_minute=provider.requests_per_minute,
                            tokens_per_day=provider.tokens_per_day,
                            requests_per_day=provider.requests_per_day,
                        )
                    except ProviderQuotaUnavailableError:
                        failures.append(provider.provider_name)
                        continue
            try:
                self.last_provider = provider
                logging_token = _best_fit_manages_provider_failure_logs.set(True)
                try:
                    result = await provider.generate(**{**kwargs, "api_key": active_key})
                finally:
                    _best_fit_manages_provider_failure_logs.reset(logging_token)
                self._record_attempt(provider)
                if reservation is not None:
                    total_tokens = result.metadata.get("total_tokens")
                    await self.quota_service.complete(
                        quota_session,
                        reservation=reservation,
                        actual_tokens=total_tokens if isinstance(total_tokens, int) else None,
                    )
                self.model = str(result.metadata.get("model", provider.model))
                response_fields = getattr(provider, "last_response", None)
                response_fields = response_fields if isinstance(response_fields, dict) else {}
                response_status = response_fields.get("error_status")
                response_finish = response_fields.get("finish_reason")
                safe_response_finish = (
                    re.sub(r"[^a-zA-Z0-9_-]", "_", response_finish[:64])
                    if isinstance(response_finish, str) and response_finish
                    else "unknown"
                )
                raw_response_state = (
                    "recorded"
                    if isinstance(response_fields.get("content"), str)
                    else "not_captured"
                )
                logger.info(
                    "Best-fit provider selected %s provider=%s model=%s "
                    "disposition=selected fallback_count=%s status=%s "
                    "finish_reason=%s raw_response=%s",
                    log_scope,
                    provider.provider_name,
                    self.model,
                    len(failures),
                    response_status if isinstance(response_status, int) else "unknown",
                    safe_response_finish,
                    raw_response_state,
                )
                return GeneratedResult(
                    kind=result.kind,
                    answer=result.answer,
                    citations=result.citations,
                    proposal=result.proposal,
                    metadata={
                        **result.metadata,
                        "selected_provider": provider.provider_name,
                        "estimated_input_tokens": estimated_input,
                        "fallback_count": len(failures),
                        "fallback_providers": ",".join(failures),
                    },
                )
            except GenerativeAiAuthenticationError as error:
                self._record_attempt(provider, error)
                self._log_attempt(
                    provider,
                    error,
                    log_scope=log_scope,
                    disposition="terminal",
                )
                if reservation is not None:
                    persisted = await self._fail_reservation(
                        quota_session, reservation=reservation, provider_name=provider.provider_name
                    )
                    if not persisted:
                        raise GenerativeAiError(
                            "Provider quota accounting is unavailable."
                        ) from error
                raise
            except GenerativeAiError as error:
                self._record_attempt(provider, error)
                last_error_code = error.error_code or last_error_code
                if error.metadata:
                    last_error_metadata = error.metadata
                if reservation is not None:
                    persisted = await self._fail_reservation(
                        quota_session, reservation=reservation, provider_name=provider.provider_name
                    )
                    if not persisted:
                        raise GenerativeAiError(
                            "Provider quota accounting is unavailable."
                        ) from error
                failures.append(provider.provider_name)
                self._log_attempt(
                    provider,
                    error,
                    log_scope=log_scope,
                    disposition="fallback",
                )
            except (httpx.HTTPError, OSError, TimeoutError) as error:
                self._record_attempt(provider, error)
                if reservation is not None:
                    persisted = await self._fail_reservation(
                        quota_session, reservation=reservation, provider_name=provider.provider_name
                    )
                    if not persisted:
                        raise GenerativeAiError(
                            "Provider quota accounting is unavailable."
                        ) from error
                failures.append(provider.provider_name)
                self._log_attempt(
                    provider,
                    error,
                    log_scope=log_scope,
                    disposition="fallback",
                )
            except Exception as error:
                # Preserve audit visibility for control-flow and programming
                # errors, but never mistake them for provider failures.
                self._record_attempt(provider, error)
                self._log_attempt(
                    provider,
                    error,
                    log_scope=log_scope,
                    disposition="aborted",
                )
                raise
        raise GenerativeAiError(
            "All eligible assistant providers failed.",
            error_code=last_error_code,
            metadata=last_error_metadata,
        )

    async def _fail_reservation(
        self,
        quota_session: AsyncSession | None,
        *,
        reservation: object,
        provider_name: str,
    ) -> bool:
        if self.quota_service is None or not isinstance(quota_session, AsyncSession):
            return True
        try:
            await self.quota_service.fail(quota_session, reservation=reservation)
            return True
        except Exception as error:
            try:
                await quota_session.rollback()
            except Exception:
                logger.exception(
                    "Provider quota rollback failed scope=system "
                    "operation_id=best_fit_generation provider=%s",
                    provider_name,
                )
            logger.exception(
                "Provider quota failure update failed scope=system "
                "operation_id=best_fit_generation provider=%s error_type=%s",
                provider_name,
                type(error).__name__,
            )
            return False

    def _record_attempt(
        self, provider: Any, error: Exception | None = None
    ) -> None:
        """Preserve each provider result before a fallback changes the active provider."""
        raw_response = getattr(provider, "last_response", None)
        response = raw_response if isinstance(raw_response, dict) else None
        raw_request = getattr(provider, "last_request", None)
        request = raw_request if isinstance(raw_request, dict) else None
        if response is not None:
            self.last_response = response
        attempt = {
            "provider": provider.provider_name,
            "model": provider.model,
            "response": response,
            "request": request,
            "validation": (
                {
                    "status": "error",
                    "error": {
                        "type": type(error).__name__,
                        **(
                            {"code": error.error_code}
                            if isinstance(error, GenerativeAiError) and error.error_code
                            else {}
                        ),
                    },
                }
                if error is not None
                else {"status": "success"}
            ),
        }
        self.last_attempts.append(attempt)
        if self._attempt_observer is not None:
            self._attempt_observer(attempt)

    @staticmethod
    def _log_scope(context: object) -> str:
        if isinstance(context, dict):
            household_id = context.get("household_id")
            actor_email = context.get("actor_email")
            operation_id = context.get("operation_id")
            if all(isinstance(value, str) and value for value in (household_id, actor_email, operation_id)):
                safe_actor = actor_email.strip().casefold()
                safe_operation = re.sub(r"[^a-zA-Z0-9_.:-]", "_", operation_id[:100])
                return (
                    f"household_id={household_id} actor_email={safe_actor} "
                    f"operation_id={safe_operation}"
                )
        return "scope=system operation_id=best_fit_generation"

    @staticmethod
    def _log_attempt(
        provider: Any,
        error: Exception,
        *,
        log_scope: str,
        disposition: str,
    ) -> None:
        response = getattr(provider, "last_response", None)
        response = response if isinstance(response, dict) else {}
        error_code = response.get("error_code")
        if not isinstance(error_code, str) and isinstance(error, GenerativeAiError):
            error_code = error.error_code
        allowed_codes = {
            "provider_timeout",
            "provider_truncated",
            "provider_incomplete",
            "invalid_structured_response",
            "invalid_request_error",
            "rate_limit_exceeded",
            "insufficient_quota",
            "model_not_found",
            "authentication_error",
            "permission_error",
        }
        safe_error_code = (
            error_code
            if isinstance(error_code, str) and error_code in allowed_codes
            else "unknown"
        )
        finish_reason = response.get("finish_reason")
        if not isinstance(finish_reason, str) and isinstance(error, GenerativeAiError):
            finish_reason = error.metadata.get("finish_reason")
        safe_finish_reason = (
            re.sub(r"[^a-zA-Z0-9_-]", "_", finish_reason[:64])
            if isinstance(finish_reason, str) and finish_reason
            else "unknown"
        )
        status_code = response.get("error_status")
        if not isinstance(status_code, int):
            candidate_status = getattr(error, "status_code", None)
            status_code = candidate_status if isinstance(candidate_status, int) else None
        error_type = type(error).__name__
        safe_error_type = re.sub(r"[^a-zA-Z0-9_]", "_", error_type[:64]) or "provider_error"
        raw_response_state = (
            "recorded" if isinstance(response.get("content"), str) else "not_captured"
        )
        logger.info(
            "Best-fit provider attempt failed %s provider=%s model=%s "
            "disposition=%s reason=%s error_code=%s status=%s finish_reason=%s "
            "raw_response=%s",
            log_scope,
            getattr(provider, "provider_name", "unknown"),
            getattr(provider, "model", "unknown"),
            disposition,
            safe_error_code if safe_error_code != "unknown" else safe_error_type,
            safe_error_code,
            status_code if status_code is not None else "unknown",
            safe_finish_reason,
            raw_response_state,
        )

    @staticmethod
    def _estimate(values: dict[str, Any]) -> int:
        sources = values.get("sources") or []
        serializable = {
            "prompt": values.get("prompt", ""),
            "route": str(values.get("route", "")),
            "instructions": values.get("instructions") or [],
            "conversation": values.get("conversation_context") or [],
            "sources": [source.__dict__ for source in sources],
        }
        # Provider image tokenization is resolution-based rather than base64-byte based.
        image_tokens = 2_048 * len(values.get("images") or [])
        return max(
            1,
            len(json.dumps(serializable, default=str, ensure_ascii=False)) // 4 + image_tokens,
        )

# End of provider definitions.
