"""Disabled LangChain implementation of the existing provider contract."""
# ruff: noqa: E501

import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import replace

import httpx
from openai import APITimeoutError, LengthFinishReasonError

from ai_notes.integrations.generative_ai import (
    _best_fit_manages_provider_failure_logs,
    GeneratedCitation,
    GeneratedProposal,
    GeneratedResult,
    GenerativeAiAuthenticationError,
    GenerativeAiConfigurationError,
    GenerativeAiError,
    GroundingSource,
    ImageInput,
    SectionPatch,
)
from ai_notes.integrations.langchain_models import LangChainModelConfig, LangChainModelFactory
from ai_notes.services.assistant_outputs import (
    AnswerRetrievalOutput,
    EvaluationRouterBatchOutput,
    EvaluationUpdateBatchOutput,
    EvaluationMcpUpdateBatchOutput,
    RetrievalFilterOutput,
    UpdateTargetExtractionOutput,
    UnmappedUpdateRoutingOutput,
    route_output_schema,
)
from ai_notes.services.assistant_prompts import build_legacy_messages
from ai_notes.services.assistant_routes import AssistantRoute

logger = logging.getLogger(__name__)


def _is_timeout_error(error: BaseException) -> bool:
    """Recognize provider timeouts even when LangChain wraps the transport error."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        candidate = pending.pop()
        if id(candidate) in seen:
            continue
        seen.add(id(candidate))
        if isinstance(candidate, (APITimeoutError, httpx.TimeoutException, TimeoutError)):
            return True
        for nested in (candidate.__cause__, candidate.__context__):
            if nested is not None:
                pending.append(nested)
    return False


def _provider_error_details(error: Exception) -> tuple[int | None, str | None]:
    """Extract safe diagnostic identifiers without retaining provider response text."""
    status = getattr(error, "status_code", None)
    status_code = status if isinstance(status, int) else None
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        return status_code, None
    payload = body.get("error", body)
    if not isinstance(payload, dict):
        return status_code, None
    code = payload.get("code") or payload.get("type")
    return status_code, code if isinstance(code, str) else None


def _completion_fields(completion: object, *, include_content: bool) -> dict[str, object]:
    """Extract bounded completion metadata; response text is opt-in for local audit only."""
    usage = getattr(completion, "usage", None)
    result: dict[str, object] = {
        "usage": {
            key: value
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if isinstance((value := getattr(usage, key, None)), int)
        }
    }
    choices = getattr(completion, "choices", None)
    if isinstance(choices, (list, tuple)) and choices:
        choice = choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        if isinstance(finish_reason, str) and finish_reason:
            result["finish_reason"] = finish_reason
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        if include_content and isinstance(content, str):
            result["content"] = content
    return result


class LangChainGenerativeAiProvider:
    """Provider adapter with no retries; dispatcher retains quota and fallback ownership."""

    def __init__(self, *, config: LangChainModelConfig, factory: LangChainModelFactory | None = None) -> None:
        self.config = config
        self.factory = factory or LangChainModelFactory()
        self.provider_name = config.provider
        # BestFitGenerativeAiProvider checks this legacy-compatible attribute
        # before considering request-scoped entries from ``api_keys``. LangChain
        # credentials intentionally remain request-scoped, so this is never set
        # to a real key.
        self.api_key: str | None = None
        self.model = config.model
        self.max_completion_tokens = config.max_completion_tokens
        self.context_window_tokens = config.context_window_tokens
        self.tokens_per_minute = config.tokens_per_minute
        self.requests_per_minute = config.requests_per_minute
        self.tokens_per_day = config.tokens_per_day
        self.requests_per_day = config.requests_per_day
        self.supports_vision = config.supports_vision
        self.before_request: Callable[[dict[str, object]], Awaitable[None]] | None = None
        self.capture_raw_response = False
        self.last_request: dict[str, object] | None = None
        self.last_response: dict[str, object] | None = None

    def create_input_token_capacity(self, *, completion_tokens: int, safety_margin_tokens: int) -> int:
        return self.context_window_tokens - completion_tokens - safety_margin_tokens

    async def generate(self, *, prompt: str, route: AssistantRoute, sources: list[GroundingSource], instructions: list[str], safety_identifier: str, api_key: str | None = None, api_keys: dict[str, str] | None = None, conversation_context: list[str] | None = None, allow_general_knowledge: bool = False, images: list[ImageInput] | None = None, max_completion_tokens: int | None = None, include_default_create_guidance: bool = False) -> GeneratedResult:
        self.last_response = None
        key = (api_keys or {}).get(self.provider_name) or api_key
        if not key:
            raise GenerativeAiConfigurationError(f"{self.provider_name} API key is not configured.")
        messages = build_legacy_messages(route=route, prompt=prompt, sources=sources, instructions=instructions, conversation_context=conversation_context, images=images, include_default_create_guidance=include_default_create_guidance)
        self.last_request = {
            "route": route.value,
            "model": self.model,
            "messages": [
                {"role": "system", "content": messages.system},
                {"role": "user", "content": messages.user},
            ],
        }
        try:
            config = replace(
                self.config,
                max_completion_tokens=max_completion_tokens or self.max_completion_tokens,
                disable_reasoning=(
                    self.provider_name in {"nvidia_nim", "openrouter"}
                    and route != AssistantRoute.GENERAL_ANSWER
                ),
            )
            if self.before_request is not None:
                await self.before_request(self.last_request)
            model = self.factory.create(config=config, api_key=key)
            structured_model = model.with_structured_output(
                route_output_schema(route),
                method=config.structured_output,  # type: ignore[arg-type]
                include_raw=True,
            )
            structured = await structured_model.ainvoke([
                ("system", messages.system), ("user", messages.user)
            ])
            if not isinstance(structured, dict):
                raise TypeError("Structured LangChain response must include raw and parsed values.")
            response = structured.get("raw")
            output = structured.get("parsed")
            if response is None:
                raise ValueError("Provider did not return a parseable structured response.")
            raw_content = getattr(response, "content", "")
            raw = raw_content if isinstance(raw_content, str) else json.dumps(raw_content)
            response_metadata = getattr(response, "response_metadata", {})
            if not isinstance(response_metadata, dict):
                response_metadata = {}
            usage = response_metadata.get("token_usage", {})
            finish_reason = response_metadata.get("finish_reason")
            finish_reason = finish_reason if isinstance(finish_reason, str) else None
            self.last_response = {
                "model": self.model,
                "usage": usage if isinstance(usage, dict) else {},
                **(
                    {"finish_reason": finish_reason}
                    if finish_reason
                    else {}
                ),
                **({"content": raw} if self.capture_raw_response else {}),
            }
            if finish_reason and finish_reason.casefold() not in {"stop", "stop_sequence"}:
                code = (
                    "provider_truncated"
                    if finish_reason.casefold() in {"length", "max_tokens"}
                    else "provider_incomplete"
                )
                self.last_response["error_code"] = code
                raise GenerativeAiError(
                    f"{self.provider_name} returned an incomplete response.",
                    error_code=code,
                    metadata={"finish_reason": finish_reason},
                )
            if structured.get("parsing_error") is not None:
                self.last_response["error_code"] = "invalid_structured_response"
                raise GenerativeAiError(
                    f"{self.provider_name} returned an invalid structured response.",
                    error_code="invalid_structured_response",
                )
            if output is None:
                self.last_response["error_code"] = "invalid_structured_response"
                raise ValueError("Provider did not return a parseable structured response.")
        except GenerativeAiError:
            raise
        except LengthFinishReasonError as error:
            completion = getattr(error, "completion", None)
            finish_reason = "length"
            self.last_response = {
                "model": self.model,
                **_completion_fields(
                    completion,
                    include_content=self.capture_raw_response,
                ),
                "finish_reason": finish_reason,
                "error_code": "provider_truncated",
            }
            raise GenerativeAiError(
                f"{self.provider_name} returned an incomplete response.",
                error_code="provider_truncated",
                metadata={"finish_reason": finish_reason},
            ) from error
        except (ValueError, TypeError) as error:
            if self.last_response is not None:
                self.last_response.setdefault("error_code", "invalid_structured_response")
            raise GenerativeAiError(
                f"{self.provider_name} returned an invalid structured response.",
                error_code="invalid_structured_response",
            ) from error
        except Exception as error:
            status_code, provider_code = _provider_error_details(error)
            completion = getattr(error, "completion", None)
            timeout = _is_timeout_error(error)
            error_code = "provider_timeout" if timeout else provider_code
            self.last_response = {
                "model": self.model,
                "error_status": status_code,
                **(
                    _completion_fields(
                        completion,
                        include_content=self.capture_raw_response,
                    )
                    if completion is not None
                    else {}
                ),
                **({"error_code": error_code} if error_code else {}),
            }
            if not _best_fit_manages_provider_failure_logs.get():
                logger.warning(
                    "LLM provider request failed scope=system operation_id=assistant_generation "
                    "provider=%s model=%s error_type=%s status=%s error_code=%s",
                    self.provider_name,
                    self.model,
                    type(error).__name__,
                    status_code if status_code is not None else "unknown",
                    error_code or "unknown",
                )
            if timeout:
                raise GenerativeAiError(
                    f"{self.provider_name} request timed out.",
                    error_code="provider_timeout",
                ) from error
            diagnostic = (
                f" (HTTP {status_code}{f', {provider_code}' if provider_code else ''})"
                if status_code is not None
                else ""
            )
            if status_code in {401, 403}:
                raise GenerativeAiAuthenticationError(self.provider_name, status_code) from error
            raise GenerativeAiError(f"{self.provider_name} request failed{diagnostic}.") from error
        if isinstance(
            output,
            (
                RetrievalFilterOutput,
                AnswerRetrievalOutput,
                EvaluationRouterBatchOutput,
                EvaluationUpdateBatchOutput,
                EvaluationMcpUpdateBatchOutput,
                UpdateTargetExtractionOutput,
                UnmappedUpdateRoutingOutput,
            ),
        ):
            return GeneratedResult(kind="answer", answer=output.model_dump_json(), metadata={key: value for key, value in usage.items() if key in {"prompt_tokens", "completion_tokens", "total_tokens"} and isinstance(value, int)} | {"model": self.model} | ({"finish_reason": finish_reason} if isinstance(finish_reason, str) else {}))
        proposal = None
        if getattr(output, "proposal", None):
            value = output.proposal
            proposal = GeneratedProposal(value.operation, value.target_id, value.name, value.content, tuple(value.tag_ids), value.preview, value.reason, tuple(value.source_refs), tuple(SectionPatch(item.section, item.operation, item.content, tuple(item.source_refs), item.text_anchor) for item in value.patches))
        return GeneratedResult(kind=output.kind, answer=output.answer, citations=tuple(GeneratedCitation(item.source_ref, item.name, str(item.url) if item.url else None) for item in output.citations), proposal=proposal, metadata={key: value for key, value in usage.items() if key in {"prompt_tokens", "completion_tokens", "total_tokens"} and isinstance(value, int)} | {"model": self.model} | ({"finish_reason": finish_reason} if isinstance(finish_reason, str) else {}))
