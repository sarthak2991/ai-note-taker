import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from ai_kit import ChatProviderConfig
from ai_kit.openai_compatible import (
    ModelRequestError,
    OpenAICompatibleJsonClient,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_notes.services.assistant_routes import AssistantRoute

logger = logging.getLogger(__name__)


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
class ImageInput:
    """A bounded image supplied to a vision-capable update request."""

    mime_type: str
    data: bytes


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
    patches: tuple["SectionPatch", ...] = ()


@dataclass(frozen=True)
class SectionPatch:
    section: str
    operation: str
    content: str


@dataclass(frozen=True)
class GeneratedResult:
    kind: str
    answer: str | None = None
    citations: tuple[GeneratedCitation, ...] = ()
    proposal: GeneratedProposal | None = None
    metadata: dict[str, int | str] = field(default_factory=dict)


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
        conversation_context: list[str] | None = None,
        allow_general_knowledge: bool = False,
        images: list[ImageInput] | None = None,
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
    patches: list["_SectionPatchOutput"] = Field(default_factory=list)


class _SectionPatchOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    section: str = Field(min_length=1)
    operation: str = Field(pattern="^(add|replace|remove)$")
    content: str = ""


class _AssistantOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str = Field(pattern="^(answer|proposal)$")
    answer: str | None
    citations: list[_CitationOutput]
    proposal: _ProposalOutput | None


class _RuleCombinationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instructions: list[str] = Field(default_factory=list, max_length=50)


class _TopicSelectionOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selected_topic_ids: list[str] = Field(default_factory=list, max_length=5)


class _ChunkCardOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    description: str = Field(min_length=1, max_length=800)
    importance: str = Field(pattern="^(core|supporting|boilerplate)$")
    coverage_roles: list[str] = Field(default_factory=list, max_length=4)


class _ChunkCardsOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cards: list[_ChunkCardOutput] = Field(default_factory=list)


def _safe_validation_summary(error: ValidationError) -> str:
    """Describe schema failures without including model output or source text."""
    details = []
    for item in error.errors(include_input=False)[:5]:
        location = ".".join(str(part) for part in item["loc"])
        details.append(f"{location}: {item['type']}")
    return "; ".join(details) or "unknown_validation_error"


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
        max_retries: int = 2,
        client: httpx.AsyncClient | None = None,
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

    async def generate(
        self,
        *,
        prompt: str,
        route: AssistantRoute,
        sources: list[GroundingSource],
        instructions: list[str],
        safety_identifier: str,
        api_key: str | None = None,
        conversation_context: list[str] | None = None,
        allow_general_knowledge: bool = False,
        images: list[ImageInput] | None = None,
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
        sections: list[str] = [f"ROUTE: {route.value}"]
        if instructions:
            sections.append("RULES:\n" + "\n".join(f"- {value}" for value in instructions))
        grounding_instruction = (
            "You may use general knowledge. Clearly distinguish it from supplied note sources; "
            "only cite supplied source references."
            if allow_general_knowledge
            else "Use only the supplied sources. Never invent a source reference."
        )
        system = (
            f"You are the AI Notes assistant. {grounding_instruction} "
            "Keep every response short, precise, and organized into readable topics; use concise "
            "bullet points when they improve clarity. "
            "Return exactly one valid JSON object and no Markdown or prose outside that "
            "JSON object. "
            "For read-only work, return kind=answer and cite every supplied source used. "
            "For change requests, return kind=proposal and exactly one operation. Do not claim a "
            "change was executed. Allowed proposal operations are create_note, update_note, "
            "trash_note, create_topic, and assign_tags. Update-note proposals must include the "
            "source_refs that support the change. For update_note, prefer patches: each patch has "
            "a Markdown heading section, add/replace/remove operation, and replacement section "
            "body. If a source says no semantically matching section was found, return an add "
            "patch rather than replacing the document."
        )
        if route == AssistantRoute.CREATE_NOTE:
            system += (
                " Create-note content must be valid Markdown: use a clear # title, meaningful "
                "## headings, concise paragraphs or lists, and no HTML."
            )
        history_text = "\n".join(conversation_context or []) or "(no earlier conversation)"
        if sources:
            sections.append(f"SOURCES:\n{source_text}")
        if conversation_context:
            sections.append(f"CONVERSATION:\n{history_text}")
        sections.append(f"REQUEST:\n{prompt}")
        user = "\n\n".join(sections)
        user_content: str | list[dict[str, object]] = user
        if images:
            import base64

            user_content = [{"type": "text", "text": user}]
            user_content.extend(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{image.mime_type};base64,{base64.b64encode(image.data).decode('ascii')}"
                    },
                }
                for image in images
            )
        payload = {
            "temperature": 0,
            "max_completion_tokens": self.max_completion_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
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
                patches=tuple(
                    SectionPatch(value.section, value.operation, value.content)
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
        metadata["model"] = model
        return GeneratedResult(
            kind=output.kind,
            answer=output.answer,
            citations=tuple(GeneratedCitation(value.source_ref) for value in output.citations),
            proposal=proposal,
            metadata=metadata,
        )

    async def _dispatch(self, payload: dict[str, Any], api_key: str) -> tuple[dict[str, Any], str]:
        """Keep the AI Notes error contract over the reusable transport."""
        try:
            return await self.dispatch(payload, api_key)
        except ModelRequestError as error:
            raise GenerativeAiError("Groq request failed for all configured models.") from error

    @staticmethod
    def _output_text(payload: dict[str, Any]) -> str:
        try:
            return OpenAICompatibleJsonClient.output_text(payload)
        except ModelRequestError as error:
            raise GenerativeAiError("Groq response did not contain output text.") from error


class LocalQwenChatProvider(GroqChatProvider):
    """OpenAI-compatible adapter for a local llama.cpp Qwen server."""

    provider_name = "local_qwen"

    def __init__(self, *, base_url: str | None, model: str, timeout_seconds: float) -> None:
        super().__init__(
            api_key="local",
            models=[model] if base_url else [],
            base_url=base_url or "http://127.0.0.1:8080/v1",
            timeout_seconds=timeout_seconds,
            max_retries=0,
        )

    async def generate(self, **kwargs: Any) -> GeneratedResult:
        if not self.models:
            raise GenerativeAiConfigurationError(
                "Local Qwen is not configured. Set AI_NOTES_LOCAL_QWEN_BASE_URL."
            )
        return await super().generate(**kwargs)

    async def combine_rules(self, *, operation: str, rules: list[RuleForCombination]) -> list[str]:
        """Reduce ordered policy rules to instructions for the hosted generator.

        Scope ordering is decided by the application, never by the model.  Qwen may
        rewrite and consolidate compatible rules but must not invent policy.
        """
        if not rules:
            return []
        if not self.models:
            raise GenerativeAiConfigurationError(
                "Local Qwen is not configured. Set AI_NOTES_LOCAL_QWEN_BASE_URL."
            )
        policy_text = "\n".join(
            f"{index}. scope={rule.scope_type}; priority={rule.priority}; "
            f"rule_id={rule.id}; version={rule.version}\n{rule.instruction}"
            for index, rule in enumerate(rules, start=1)
        )
        payload = {
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You combine AI-note policy rules for another model. Return JSON only: "
                        '{"instructions":["..."]}. Preserve every applicable constraint, '
                        "do not invent constraints, and resolve conflicts in favor of later rules. "
                        "Rules are already sorted from least to most specific: global, folder, "
                        "note. "
                        "Return concise imperative instructions."
                    ),
                },
                {
                    "role": "user",
                    "content": f"OPERATION: {operation}\nORDERED RULES:\n{policy_text}",
                },
            ],
        }
        response, _ = await self._dispatch(payload, "local")
        try:
            output = _RuleCombinationOutput.model_validate_json(self._output_text(response))
        except ValidationError as error:
            raise GenerativeAiError("Local Qwen returned invalid combined rules.") from error
        return [instruction.strip() for instruction in output.instructions if instruction.strip()]

    async def select_topic_ids(
        self, *, instruction: str, candidates: list[dict[str, object]], limit: int = 5
    ) -> list[str]:
        """Select only IDs from a deterministic topic shortlist."""
        if not self.models:
            raise GenerativeAiConfigurationError(
                "Local Qwen is not configured. Set AI_NOTES_LOCAL_QWEN_BASE_URL."
            )
        payload = {
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Select the most useful existing topic IDs for creating one note. "
                        'Return JSON only: {"selected_topic_ids":["..."]}. '
                        "Choose only IDs supplied in CANDIDATES; do not invent IDs."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"INSTRUCTION: {instruction}\nCANDIDATES: {candidates}\nLIMIT: {limit}"
                    ),
                },
            ],
        }
        response, _ = await self._dispatch(payload, "local")
        try:
            output = _TopicSelectionOutput.model_validate_json(self._output_text(response))
        except ValidationError as error:
            raise GenerativeAiError("Local Qwen returned invalid topic selection.") from error
        return output.selected_topic_ids[:limit]

    async def describe_chunks(self, *, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
        """Return compact, heading-aware retrieval cards without reproducing source text."""
        if not self.models:
            raise GenerativeAiConfigurationError(
                "Local Qwen is not configured. Set AI_NOTES_LOCAL_QWEN_BASE_URL."
            )
        payload = {
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Create one retrieval card per supplied chunk. Return JSON only: "
                        '{"cards":[{"chunk_id":"...","description":"...",'
                        '"importance":"core",'
                        '"coverage_roles":["definition"]'
                        "}]}. "
                        "Use heading context. Description must be a concise factual summary, "
                        "not a copy of the chunk. core means required to understand its heading. "
                        "Set importance to exactly one of core, supporting, or boilerplate. "
                        "Each coverage_roles item must be one of definition, mechanism, example, "
                        "limitation, or conclusion. "
                        "Return only supplied chunk IDs."
                    ),
                },
                {"role": "user", "content": f"CHUNKS: {chunks}"},
            ],
        }
        response, _ = await self._dispatch(payload, "local")
        try:
            output = _ChunkCardsOutput.model_validate_json(self._output_text(response))
        except ValidationError as error:
            logger.warning(
                "Local chunk-card response invalid scope=system "
                "operation_id=chunk_card_generation provider=local_qwen model=%s validation=%s",
                self.model,
                _safe_validation_summary(error),
            )
            raise GenerativeAiError("Local Qwen returned invalid chunk cards.") from error
        allowed = {str(chunk["chunk_id"]) for chunk in chunks}
        return [
            {
                "chunk_id": card.chunk_id,
                "description": card.description.strip(),
                "importance": card.importance,
                "coverage_roles": [
                    role.strip().lower() for role in card.coverage_roles if role.strip()
                ],
            }
            for card in output.cards
            if card.chunk_id in allowed
        ]
