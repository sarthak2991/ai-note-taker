import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_notes.services.assistant_router import AssistantRoute


class GenerativeAiError(RuntimeError):
    pass


class GenerativeAiConfigurationError(GenerativeAiError):
    pass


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


@dataclass(frozen=True)
class GeneratedCitation:
    source_ref: str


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


@dataclass(frozen=True)
class GeneratedResult:
    kind: str
    answer: str | None = None
    citations: tuple[GeneratedCitation, ...] = ()
    proposal: GeneratedProposal | None = None
    metadata: dict[str, int | str] = field(default_factory=dict)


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
    ) -> GeneratedResult: ...


class _CitationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_ref: str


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


class _AssistantOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str = Field(pattern="^(answer|proposal)$")
    answer: str | None
    citations: list[_CitationOutput]
    proposal: _ProposalOutput | None


@dataclass
class _ModelHealth:
    failures: int = 0
    unhealthy_until: float = 0.0
    last_used_at: float = 0.0


class GroqChatProvider:
    """Groq Chat Completions adapter with bounded model fallback."""

    provider_name = "groq"

    def __init__(
        self,
        *,
        api_key: str | None,
        models: list[str],
        base_url: str = "https://api.groq.com/openai/v1",
        timeout_seconds: float = 120.0,
        max_retries: int = 2,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.api_key = api_key
        self.models = tuple(dict.fromkeys(model.strip() for model in models if model.strip()))
        self.model = self.models[0] if self.models else "unconfigured"
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.client = client
        self._health = {model: _ModelHealth() for model in self.models}

    async def generate(
        self,
        *,
        prompt: str,
        route: AssistantRoute,
        sources: list[GroundingSource],
        instructions: list[str],
        safety_identifier: str,
        api_key: str | None = None,
    ) -> GeneratedResult:
        active_key = api_key or self.api_key
        if not active_key:
            raise GenerativeAiConfigurationError("Groq API key is not configured.")
        if not self.models:
            raise GenerativeAiConfigurationError("No Groq models are configured.")

        source_text = "\n\n".join(
            f"SOURCE {source.ref}\nname: {source.name}\nnote_id: {source.note_id}\n"
            f"revision: {source.revision_id or 'unknown'}\n"
            f"section: {' > '.join(source.section_path) or 'none'}\n"
            f"lines: {source.line_start or 'unknown'}-{source.line_end or 'unknown'}\n"
            f"content:\n{source.content}"
            for source in sources
        )
        rule_text = "\n".join(f"- {value}" for value in instructions) or "- None"
        system = (
            "You are the AI Notes assistant. Use only the supplied sources. Never invent a "
            "source reference. For read-only work, return kind=answer and cite every source used. "
            "For change requests, return kind=proposal and exactly one operation. Do not claim a "
            "change was executed. Allowed proposal operations are create_note, update_note, "
            "trash_note, create_topic, and assign_tags. Update-note proposals must include the "
            "source_refs that support the change."
        )
        user = (
            f"ROUTE: {route.value}\nRULES:\n{rule_text}\n\nSOURCES:\n"
            f"{source_text or '(no sources)'}\n\nREQUEST:\n{prompt}"
        )
        payload = {
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        response_data, model = await self._dispatch(payload, active_key)
        raw_text = self._output_text(response_data)
        try:
            output = _AssistantOutput.model_validate_json(raw_text)
        except ValidationError as error:
            raise GenerativeAiError("Groq returned an invalid structured response.") from error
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
        metadata["model"] = model
        return GeneratedResult(
            kind=output.kind,
            answer=output.answer,
            citations=tuple(GeneratedCitation(value.source_ref) for value in output.citations),
            proposal=proposal,
            metadata=metadata,
        )

    async def _dispatch(self, payload: dict[str, Any], api_key: str) -> tuple[dict[str, Any], str]:
        attempted: set[str] = set()
        errors: list[Exception] = []
        for _ in range(min(len(self.models), self.max_retries + 1)):
            model = self._select_model(attempted)
            if model is None:
                break
            attempted.add(model)
            try:
                result = await self._post({**payload, "model": model}, api_key)
            except GenerativeAiError as error:
                self._record_failure(model)
                errors.append(error)
                continue
            self._record_success(model)
            return result, model
        raise GenerativeAiError("Groq request failed for all configured models.") from (
            errors[-1] if errors else None
        )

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

    async def _post(self, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        owns_client = self.client is None
        client = self.client or httpx.AsyncClient(timeout=self.timeout_seconds)
        try:
            try:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
            except httpx.RequestError as error:
                raise GenerativeAiError("Groq request failed.") from error
            if response.status_code >= 400:
                raise GenerativeAiError(f"Groq request failed with status {response.status_code}.")
            try:
                data = response.json()
            except json.JSONDecodeError as error:
                raise GenerativeAiError("Groq returned invalid JSON.") from error
            if not isinstance(data, dict):
                raise GenerativeAiError("Groq returned an invalid response.")
            return data
        finally:
            if owns_client:
                await client.aclose()

    def _record_success(self, model: str) -> None:
        health = self._health[model]
        health.failures = 0
        health.unhealthy_until = 0
        health.last_used_at = time.monotonic()

    def _record_failure(self, model: str) -> None:
        health = self._health[model]
        health.failures += 1
        health.last_used_at = time.monotonic()
        health.unhealthy_until = health.last_used_at + min(60, 5 * health.failures)

    @staticmethod
    def _output_text(payload: dict[str, Any]) -> str:
        try:
            content = payload["choices"][0]["message"]["content"]
        except (IndexError, KeyError, TypeError) as error:
            raise GenerativeAiError("Groq response did not contain output text.") from error
        if not isinstance(content, str):
            raise GenerativeAiError("Groq response did not contain output text.")
        return content
