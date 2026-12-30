import hashlib
import json
import logging
import math
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import (
    AiConversation,
    AiRun,
    ApprovalExecution,
    ApprovalRequest,
    NoteConversationLink,
    User,
    Workspace,
)
from ai_notes.integrations.generative_ai import (
    BestFitGenerativeAiProvider,
    GeneratedCitation,
    GeneratedProposal,
    GeneratedResult,
    GenerativeAiConfigurationError,
    NoEnabledEligibleModelError,
    GenerativeAiError,
    GenerativeAiProvider,
    GroundingSource,
    ImageInput,
    SectionPatch,
)
from ai_notes.services.ai_credentials import (
    GEMINI_PROVIDER,
    NVIDIA_NIM_PROVIDER,
    OPENROUTER_PROVIDER,
    AiCredentialService,
)
from ai_notes.services.assistant_routes import AssistantRoute
from ai_notes.services.assistant_prompts import (
    CREATE_SECTION_DRAFT_GUIDANCE,
    build_legacy_messages,
)
from ai_notes.services.chunk_cards import CardContextBuilder
from ai_notes.services.ingestion import supports_ingestion_mime_type
from ai_notes.services.llm_audit import LlmAuditService
from ai_notes.services.mcp_add_sessions import (
    McpAddSessionService,
    reject_expired_pending_approvals,
)
from ai_notes.services.retrieval import (
    RetrievalService,
    RetrievedChunk,
    UpdateChunkMapping,
    map_update_chunks,
)
from ai_notes.services.retrieval_strategy import (
    RetrievalDecision,
    RetrievalStrategy,
    RetrievalStrategyRouter,
)
from ai_notes.services.user_ai_preferences import (
    enabled_model_map,
    is_model_enabled,
    parse_user_ai_preferences,
)
from ai_notes.services.workspace import (
    AttachmentView,
    NoteView,
    WorkspaceContentError,
    WorkspaceConflictError,
    WorkspaceItemNotFoundError,
    WorkspaceService,
)

logger = logging.getLogger(__name__)


def _format_chunk_grounding_content(*, description: str, text: str) -> str:
    """Format a chunk description and its original text for create and update grounding."""
    return f"Chunk description: {description}\n\nOriginal text:\n{text}"


def _format_update_target_content(
    *,
    section_path: tuple[str, ...],
    section_content: str,
    mapped_documents: list[tuple[str, RetrievedChunk]],
) -> str:
    """Serialize one note section with all mapped document evidence.

    Mapping scores are useful for deterministic retrieval, but they are not
    authoring context. The provider needs the editable section and the evidence
    selected for it, grouped together so the pair cannot be split across calls.
    """
    lines = [
        "SOURCE NOTE CHUNK",
        f"section heading/path: {' > '.join(section_path) or 'Document'}",
        "section content:",
        section_content,
    ]
    if mapped_documents:
        lines.extend(("", "MAPPED DOCUMENT CHUNKS:"))
        for source_ref, document in mapped_documents:
            lines.extend(
                (
                    f"DOCUMENT SOURCE {source_ref}",
                    f"section heading/path: {' > '.join(document.section_path) or 'Document'}",
                    "content:",
                    _format_chunk_grounding_content(
                        description=document.card_description,
                        text=document.text,
                    ),
                )
            )
    return "\n".join(lines)


READ_ROUTES = {
    AssistantRoute.ANSWER_FROM_NOTES,
    AssistantRoute.GENERAL_ANSWER,
    AssistantRoute.COMBINED_ANSWER,
}
PROPOSAL_OPERATIONS = {
    AssistantRoute.CREATE_NOTE: "create_note",
    AssistantRoute.UPDATE_NOTE: "update_note",
    AssistantRoute.TRASH_NOTE: "trash_note",
}

ACTION_COMMAND_ROUTES = {
    "/create": AssistantRoute.CREATE_NOTE,
    "/update": AssistantRoute.UPDATE_NOTE,
}
DEFAULT_ACTION_PROMPTS = {
    AssistantRoute.CREATE_NOTE: (
        "Create a clear, well-structured note from the selected context. "
        "If no context is selected, create a useful note appropriate to the workspace."
    ),
    AssistantRoute.UPDATE_NOTE: (
        "Update the selected note using the selected context. Preserve accurate existing "
        "content and make only well-supported improvements."
    ),
}
ADD_TO_NOTE_PROMPT_PREFIX = (
    "Incorporate this assistant answer into the selected note where it improves the document. "
    "Preserve accurate existing content and return a complete proposed revision.\n\n"
    "ANSWER TO INCORPORATE:\n"
)
ANSWER_MODE_ROUTES = {
    "notes": AssistantRoute.ANSWER_FROM_NOTES,
    "general": AssistantRoute.GENERAL_ANSWER,
    "combined": AssistantRoute.COMBINED_ANSWER,
}


class AssistantError(RuntimeError):
    pass


class AssistantUnavailableError(AssistantError):
    pass


class AssistantConflictError(AssistantError):
    pass


class AssistantNotFoundError(AssistantError):
    pass


class NoIndexedEvidenceError(AssistantError):
    """The request is valid but selected sources have no indexed evidence."""


class NoWorkspaceEvidenceError(AssistantError):
    """The request is valid but the workspace has no indexed evidence."""


class AssistantIndexingError(AssistantError):
    """Selected source content is still being indexed."""


class AssistantContextLimitError(AssistantError):
    """The selected evidence exceeds the assistant context budget."""


class AssistantCapacityError(AssistantError):
    """No configured provider can fit the requested assistant operation."""


class AssistantUnsupportedError(AssistantError):
    """The requested assistant action or response mode is unsupported."""


class MissingSupportingCitationsError(GenerativeAiError):
    """An update proposal cannot be used without validated supporting citations."""

    def __init__(self) -> None:
        super().__init__(
            "A note update proposal requires supporting citations.",
            error_code="missing_supporting_citations",
        )


@dataclass
class _AuditedProvider:
    provider: GenerativeAiProvider
    audit: LlmAuditService | None
    session: AsyncSession
    workspace: Workspace
    user: User
    run: AiRun
    enabled_models: dict[str, frozenset[str]] | None = None

    @property
    def provider_name(self) -> str:
        return self.provider.provider_name

    @property
    def model(self) -> str:
        return self.provider.model

    def create_input_token_capacity(
        self, *, completion_tokens: int, safety_margin_tokens: int
    ) -> int:
        return self.provider.create_input_token_capacity(  # type: ignore[attr-defined]
            completion_tokens=completion_tokens,
            safety_margin_tokens=safety_margin_tokens,
        )

    async def generate(self, **kwargs: object) -> GeneratedResult:
        result: GeneratedResult | None = None
        try:
            kwargs["quota_session"] = self.session
            if self.enabled_models is not None:
                kwargs["enabled_models"] = self.enabled_models
            if isinstance(self.provider, BestFitGenerativeAiProvider):
                kwargs["log_context"] = {
                    "household_id": self.workspace.id,
                    "actor_email": self.user.email.strip().casefold(),
                    "operation_id": self.run.id,
                }
            result = await self.provider.generate(**kwargs)  # type: ignore[arg-type]
            selected_provider = result.metadata.get("selected_provider", self.provider_name)
            selected_model = result.metadata.get("model", self.model)
            fallback_count = result.metadata.get("fallback_count", 0)
            logger.info(
                "Assistant response provider selected household_id=%s actor_email=%s "
                "run_id=%s provider=%s model=%s fallback_count=%s",
                self.workspace.id,
                self.user.email.strip().casefold(),
                self.run.id,
                selected_provider if isinstance(selected_provider, str) else "unknown",
                selected_model if isinstance(selected_model, str) else "unknown",
                fallback_count if isinstance(fallback_count, int) else 0,
            )
            return result
        except GenerativeAiConfigurationError as error:
            if self.enabled_models is not None:
                logger.info(
                    "User model preference rejected workspace_id=%s actor_email=%s reason=%s",
                    self.workspace.id,
                    self.user.email.strip().casefold(),
                    str(error),
                )
            raise
        finally:
            attempts = getattr(self.provider, "last_attempts", ())
            if isinstance(attempts, list):
                normalized_email = self.user.email.strip().casefold()
                for attempt in attempts:
                    if not isinstance(attempt, dict):
                        continue
                    validation = attempt.get("validation")
                    response = attempt.get("response")
                    if not isinstance(validation, dict):
                        continue
                    validation_status = validation.get("status")
                    if validation_status not in {"error", "success"}:
                        continue
                    response = response if isinstance(response, dict) else {}
                    finish_reason = response.get("finish_reason")
                    safe_finish_reason = (
                        re.sub(r"[^a-zA-Z0-9_-]", "_", finish_reason[:64])
                        if isinstance(finish_reason, str) and finish_reason
                        else "none"
                    )
                    error = validation.get("error")
                    error = error if isinstance(error, dict) else {}
                    error_code = response.get("error_code", error.get("code"))
                    safe_error_code = (
                        error_code
                        if error_code in {
                            "provider_timeout",
                            "provider_truncated",
                            "provider_incomplete",
                            "invalid_structured_response",
                        }
                        else "none"
                    )
                    error_type = error.get("type")
                    safe_error_type = (
                        error_type
                        if error_type in {
                            "GenerativeAiError",
                            "GenerativeAiAuthenticationError",
                            "TimeoutError",
                            "HTTPStatusError",
                            "ConnectError",
                            "ReadTimeout",
                            "OSError",
                        }
                        else "none"
                    )
                    provider_name = attempt.get("provider")
                    provider_model = attempt.get("model")
                    is_selected = (
                        validation_status == "success"
                        and result is not None
                        and result.metadata.get("selected_provider", self.provider_name)
                        == provider_name
                    )
                    disposition = (
                        "selected"
                        if is_selected
                        else "fallback"
                        if validation_status == "error" and result is not None
                        else "failed"
                        if validation_status == "error"
                        else "completed"
                    )
                    logger.info(
                        "Assistant provider attempt resolved household_id=%s "
                        "actor_email=%s run_id=%s provider=%s model=%s "
                        "disposition=%s reason=%s error_code=%s finish_reason=%s",
                        self.workspace.id,
                        normalized_email,
                        self.run.id,
                        provider_name if isinstance(provider_name, str) else "unknown",
                        provider_model if isinstance(provider_model, str) else "unknown",
                        disposition,
                        safe_error_code if safe_error_code != "none" else safe_error_type,
                        safe_error_code,
                        safe_finish_reason,
                    )
            if self.audit is not None and isinstance(attempts, list):
                await self.audit.record_attempts(
                    self.session,
                    workspace=self.workspace,
                    user=self.user,
                    run=self.run,
                    attempts=attempts,
                )


@dataclass(frozen=True)
class Citation:
    source_ref: str
    note_id: str | None
    attachment_id: str | None
    source_type: str
    drive_file_id: str | None
    name: str
    revision_id: str | None
    section_path: tuple[str, ...] = ()
    line_start: int | None = None
    line_end: int | None = None
    url: str | None = None
    verification: str = "verified"


@dataclass(frozen=True)
class AssistantReply:
    conversation_id: str
    run_id: str
    route: str
    kind: str
    answer: str | None
    citations: tuple[Citation, ...]
    approval_id: str | None
    proposal: dict[str, object] | None
    response_mode: str = "notes"
    retrieval_strategy: RetrievalStrategy | None = None


@dataclass(frozen=True)
class UpdateCandidate:
    chunk_id: str
    note_id: str
    name: str
    section_path: tuple[str, ...]
    line_start: int | None
    line_end: int | None
    excerpt: str


@dataclass(frozen=True)
class UpdateTargetContext:
    item_contents: tuple[tuple[str, str, tuple[str, ...]], ...]


class AssistantService:
    def __init__(
        self,
        *,
        workspace_service: WorkspaceService,
        provider: GenerativeAiProvider,
        vision_provider: GenerativeAiProvider | None = None,
        credential_service: AiCredentialService | None = None,
        max_context_characters: int = 120_000,
        retrieval_service: RetrievalService | None = None,
        retrieval_limit: int = 8,
        qa_post_rrf_cosine_threshold: float = 0.60,
        rule_context_characters: int = 10_000,
        card_context_builder: CardContextBuilder | None = None,
        create_target_total_tokens: int = 50_000,
        create_reserved_completion_tokens: int = 300,
        extracted_update_reserved_completion_tokens: int = 400,
        create_safety_margin_tokens: int = 512,
        create_evidence_batch_characters: int | None = None,
        llm_audit: LlmAuditService | None = None,
        mcp_add_sessions: McpAddSessionService | None = None,
    ) -> None:
        self.workspace_service = workspace_service
        self.provider = provider
        self.vision_provider = vision_provider
        self.credential_service = credential_service
        self.max_context_characters = max_context_characters
        self.retrieval_service = retrieval_service
        self.retrieval_limit = retrieval_limit
        self.qa_post_rrf_cosine_threshold = qa_post_rrf_cosine_threshold
        self.rule_context_characters = rule_context_characters
        self.card_context_builder = card_context_builder
        self.create_target_total_tokens = create_target_total_tokens
        self.create_reserved_completion_tokens = create_reserved_completion_tokens
        self.extracted_update_reserved_completion_tokens = extracted_update_reserved_completion_tokens
        self.create_safety_margin_tokens = create_safety_margin_tokens
        # Kept only for the local-lab compatibility path; API create uses tokens.
        self.create_evidence_batch_characters = create_evidence_batch_characters
        self.llm_audit = llm_audit
        self.mcp_add_sessions = mcp_add_sessions

    def supported_model_map(self) -> dict[str, set[str]]:
        """Return the server allowlist without exposing provider credentials."""

        providers = getattr(self.provider, "providers", (self.provider,))
        result: dict[str, set[str]] = {}
        for provider in providers:
            name = str(getattr(provider, "provider_name", "")).strip().casefold()
            model = str(getattr(provider, "model", "")).strip()
            if name and model:
                result.setdefault(name, set()).add(model)
        return result

    async def available_models(
        self, session: AsyncSession, *, user: User
    ) -> list[dict[str, object]]:
        """Describe selectable models and whether this user has their key."""

        providers = getattr(self.provider, "providers", (self.provider,))
        configured: dict[str, bool] = {}
        if self.credential_service is not None:
            for provider_name in self.supported_model_map():
                try:
                    configured[provider_name] = (
                        await self.credential_service.provider_key(
                            session, user=user, provider=provider_name
                        )
                        is not None
                    )
                except ValueError:
                    configured[provider_name] = False
        return [
            {
                "provider": str(provider.provider_name),
                "model": str(provider.model),
                "supports_vision": bool(getattr(provider, "supports_vision", False)),
                "configured": configured.get(str(provider.provider_name), False),
            }
            for provider in providers
        ]

    async def submit(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        prompt: str,
        note_ids: list[str],
        add_to_note_answer: str | None = None,
        source_note_ids: list[str] | None = None,
        attachment_ids: list[str] | None = None,
        selected_chunk_ids: list[str] | None = None,
        selected_document_chunk_ids: list[str] | None = None,
        create_knowledge_scope: str | None = None,
        grounding_scope: str = "selected",
        explicit_route: str | None = None,
        conversation_id: str | None = None,
        draft_approval_id: str | None = None,
        response_mode: str | None = None,
        provider: GenerativeAiProvider | None = None,
        allow_no_change: bool = False,
        additional_sources: list[GroundingSource] | None = None,
        retrieval_strategy: RetrievalStrategy | None = None,
        expected_create_name: str | None = None,
        defer_conversation_persistence: bool = False,
        progress: Callable[[str, int | None, int | None], Awaitable[None]] | None = None,
    ) -> AssistantReply:
        raw_prompt = prompt.strip()
        route, prompt, effective_response_mode = self._resolve_request(
            prompt=prompt, explicit_route=explicit_route, response_mode=response_mode
        )
        if progress and route == AssistantRoute.ANSWER_FROM_NOTES:
            await progress("Finding relevant sources", None, None)
        elif progress and route == AssistantRoute.COMBINED_ANSWER:
            await progress("Finding relevant sources", None, None)
        elif progress and route == AssistantRoute.GENERAL_ANSWER:
            await progress("Preparing answer", None, None)
        elif progress and route == AssistantRoute.CREATE_NOTE and attachment_ids:
            await progress("Checking selected documents", None, None)
        elif progress and route == AssistantRoute.UPDATE_NOTE:
            await progress("Finding matching notes", None, None)
        if add_to_note_answer is not None:
            if route != AssistantRoute.UPDATE_NOTE:
                raise AssistantError("An answer can only be added to a note with an update action.")
            prompt = self._build_add_to_note_prompt(add_to_note_answer)
        uses_default_create_request = (
            route == AssistantRoute.CREATE_NOTE
            and self._is_default_create_request(raw_prompt, explicit_route)
        )
        workspace_default_create_instruction = (
            workspace.default_create_instruction.strip()
            if workspace.default_create_instruction and workspace.default_create_instruction.strip()
            else None
        )
        if uses_default_create_request:
            prompt = (
                workspace_default_create_instruction
                if workspace_default_create_instruction
                else DEFAULT_ACTION_PROMPTS[AssistantRoute.CREATE_NOTE]
            )
        if (
            create_knowledge_scope is not None
        ) and route != AssistantRoute.CREATE_NOTE:
            raise AssistantError("A destination can only be selected when creating a note.")
        active_provider = provider or self.provider
        preferences = parse_user_ai_preferences(user.ai_preferences)
        selected_models = enabled_model_map(preferences)
        if grounding_scope not in {"selected", "workspace"}:
            raise AssistantError("Grounding scope must be selected or workspace.")
        if grounding_scope == "workspace" and route not in READ_ROUTES:
            raise AssistantError("Workspace grounding is available only for read-only requests.")
        if retrieval_strategy is not None and route != AssistantRoute.ANSWER_FROM_NOTES:
            raise AssistantError("A retrieval strategy is available only for notes answers.")
        unique_note_ids = list(dict.fromkeys(note_ids))
        unique_source_note_ids = list(dict.fromkeys(source_note_ids or unique_note_ids))
        if route == AssistantRoute.UPDATE_NOTE:
            unique_source_note_ids = list(
                dict.fromkeys([*unique_note_ids, *unique_source_note_ids])
            )
        unique_attachment_ids = list(dict.fromkeys(attachment_ids or []))
        images: list[ImageInput] = []
        if route == AssistantRoute.UPDATE_NOTE and unique_attachment_ids:
            for attachment_id in unique_attachment_ids:
                attachment = await self.workspace_service.get_attachment(
                    session, user=user, workspace=workspace, attachment_id=attachment_id
                )
                if attachment.mime_type.startswith("image/"):
                    raise AssistantError("Images cannot be used as update sources.")
        if route == AssistantRoute.CREATE_NOTE and unique_source_note_ids:
            raise AssistantError(
                "Notes cannot be used as create sources. Select indexed attachments instead."
            )
        source_count = (
            len(dict.fromkeys(source_note_ids or [])) + len(unique_attachment_ids)
            if route == AssistantRoute.UPDATE_NOTE
            else len(unique_source_note_ids) + len(unique_attachment_ids)
        )
        if source_count > 10:
            raise AssistantError("Select at most 10 sources per assistant request.")
        if route == AssistantRoute.CREATE_NOTE:
            stale_create_sources: list[str] = []
            for attachment_id in unique_attachment_ids:
                attachment = await self.workspace_service.get_attachment(
                    session, user=user, workspace=workspace, attachment_id=attachment_id
                )
                if not supports_ingestion_mime_type(attachment.mime_type):
                    raise AssistantError(
                        "Only indexed supported attachments can be used as create sources."
                    )
                current = await self.workspace_service.ensure_attachment_ingestion(
                    session, user=user, workspace=workspace, attachment_id=attachment_id
                )
                if current.extraction_status != "indexed":
                    stale_create_sources.append(current.name)
            if stale_create_sources:
                await session.commit()
                names = ", ".join(stale_create_sources[:3])
                more = f" and {len(stale_create_sources) - 3} more" if len(stale_create_sources) > 3 else ""
                raise AssistantIndexingError(
                    f"{names}{more} are queued for indexing or already indexing. Try again after some time."
                )
        if route == AssistantRoute.UPDATE_NOTE:
            await self._ensure_update_inputs_current(
                session, user=user, workspace=workspace,
                note_ids=list(dict.fromkeys([*unique_note_ids, *unique_source_note_ids])),
                attachment_ids=unique_attachment_ids,
            )
        if route in {AssistantRoute.ANSWER_FROM_NOTES, AssistantRoute.COMBINED_ANSWER}:
            # Note context is implicit: selected sources win, otherwise search the workspace.
            grounding_scope = (
                "selected" if (unique_note_ids or unique_attachment_ids) else "workspace"
            )
        elif route == AssistantRoute.GENERAL_ANSWER:
            grounding_scope = "general"
        if (
            route
            in {
                AssistantRoute.UPDATE_NOTE,
                AssistantRoute.TRASH_NOTE,
            }
            and not unique_note_ids
        ):
            raise AssistantError("Select at least one note for this assistant action.")

        conversation = await self._conversation(
            session,
            user=user,
            workspace=workspace,
            conversation_id=conversation_id,
            prompt=prompt,
        )
        prior_context = await self._conversation_context(
            session, user=user, workspace=workspace, conversation_id=conversation.id, route=route
        )
        # Update evidence is mapped in _sources(); conversation_context is only
        # explicitly selected pending-draft authoring context. Do not implicitly
        # inject prior chat messages into an update request.
        conversation_context = await self._selected_draft_context(
            session, user=user, workspace=workspace, approval_id=draft_approval_id
        )
        if route in READ_ROUTES or route in {
            AssistantRoute.CREATE_NOTE,
            AssistantRoute.UPDATE_NOTE,
        }:
            conversation_context = [*prior_context, *conversation_context]
        router_api_keys: dict[str, str] = {}
        if route == AssistantRoute.ANSWER_FROM_NOTES and retrieval_strategy is None and self.credential_service:
            groq_key = await self.credential_service.groq_key(session, user=user)
            if groq_key:
                router_api_keys["groq"] = groq_key
            provider_key = getattr(self.credential_service, "provider_key", None)
            if provider_key:
                for provider_name in (GEMINI_PROVIDER, NVIDIA_NIM_PROVIDER, OPENROUTER_PROVIDER):
                    value = await provider_key(session, user=user, provider=provider_name)
                    if value:
                        router_api_keys[provider_name] = value
        safety_identifier = hashlib.sha256(user.id.encode()).hexdigest()
        effective_retrieval_strategy = retrieval_strategy
        answer_topics: tuple[str, ...] = ()
        answer_document_title: str | None = None
        answer_section_topic: str | None = None
        answer_has_equation = False
        answer_has_table = False
        if route == AssistantRoute.ANSWER_FROM_NOTES:
            preprocessed_decision = RetrievalStrategyRouter.preprocess_answer_query(prompt)
            if effective_retrieval_strategy is None:
                router_key_missing = self.credential_service is not None and (
                    (active_provider.provider_name == "groq" and not router_api_keys.get("groq"))
                    or (active_provider.provider_name == "best_fit" and not router_api_keys)
                )
                query_decision = (
                    preprocessed_decision
                    if router_key_missing
                    else await self._answer_retrieval_decision(
                        provider=active_provider, prompt=prompt, workspace=workspace, user=user,
                        safety_identifier=safety_identifier, api_key=router_api_keys.get("groq"),
                        api_keys=router_api_keys, enabled_models=selected_models,
                        session=session,
                    )
                )
                effective_retrieval_strategy = query_decision.strategy
            else:
                query_decision = preprocessed_decision
            if query_decision.constraints.document_title is None and preprocessed_decision.constraints.document_title:
                query_decision = replace(
                    query_decision,
                    constraints=replace(
                        query_decision.constraints,
                        document_title=preprocessed_decision.constraints.document_title,
                    ),
                )
        if route == AssistantRoute.ANSWER_FROM_NOTES:
            answer_topics = tuple(dict.fromkeys(
                topic for topic in (
                    query_decision.constraints.section_topic, *query_decision.topics
                ) if topic
            ))
            answer_document_title = query_decision.constraints.document_title
            answer_section_topic = query_decision.constraints.section_topic
            answer_has_equation = query_decision.constraints.has_equation
            answer_has_table = query_decision.constraints.has_table
        if progress and route == AssistantRoute.CREATE_NOTE:
            await progress("Finding supporting content", None, None)
        elif progress and route == AssistantRoute.UPDATE_NOTE and attachment_ids:
            await progress("Matching supporting content", None, None)
        sources = await self._sources(
            session,
            user=user,
            workspace=workspace,
            note_ids=unique_source_note_ids,
            attachment_ids=unique_attachment_ids,
            prompt=prompt,
            grounding_scope=grounding_scope,
            route=route,
            target_note_ids=set(unique_note_ids),
            selected_chunk_ids=set(selected_chunk_ids or ()),
            selected_document_chunk_ids=set(selected_document_chunk_ids or ()),
            require_indexed=route == AssistantRoute.CREATE_NOTE,
            retrieval_strategy=effective_retrieval_strategy,
            retrieval_topics=answer_topics,
            retrieval_document_title=answer_document_title,
            retrieval_section_topic=answer_section_topic,
            retrieval_has_equation=answer_has_equation,
            retrieval_has_table=answer_has_table,
            additional_sources=additional_sources if route == AssistantRoute.UPDATE_NOTE else None,
        )
        if additional_sources and route != AssistantRoute.UPDATE_NOTE:
            sources.extend(additional_sources)
        rules_file = (
            await self._rules_file(
                session,
                user=user,
                workspace=workspace,
                sources=sources,
                use_workspace_root=grounding_scope == "workspace",
            )
            if route != AssistantRoute.GENERAL_ANSWER
            else None
        )
        references = [
            {
                "source_ref": source.ref,
                "note_id": source.note_id,
                "attachment_id": source.attachment_id,
                "source_type": source.source_type,
                "drive_file_id": source.drive_file_id,
                "revision_id": source.revision_id,
            }
            for source in sources
        ]
        if rules_file:
            references.append({"rules_file": "RULES.md"})
        references.append({"grounding_scope": grounding_scope})
        references.append({"response_mode": response_mode or route.value})
        run = AiRun(
            workspace_id=workspace.id,
            conversation_id=conversation.id,
            requested_by_user_id=user.id,
            operation=route.value,
            status="running",
            provider=active_provider.provider_name,
            model=active_provider.model,
            input_references=references,
        )
        session.add(run)
        await session.commit()
        active_provider = _AuditedProvider(
            provider=active_provider,
            audit=self.llm_audit,
            session=session,
            workspace=workspace,
            user=user,
            run=run,
            enabled_models=(
                selected_models or None if getattr(active_provider, "providers", None) else None
            ),
        )

        try:
            instructions = await self._combined_instructions(route=route, rules_file=rules_file)
            include_default_create_guidance = (
                uses_default_create_request
                and not workspace_default_create_instruction
                and not instructions
            )
            if route in {AssistantRoute.CREATE_NOTE, AssistantRoute.UPDATE_NOTE}:
                run.input_references = [
                    *references,
                    {
                        "rules_source": "RULES.md" if rules_file else None,
                        "effective_instruction_count": len(instructions),
                    },
                ]
                await session.commit()
            provider_api_key: str | None = None
            provider_api_keys: dict[str, str] = dict(router_api_keys)
            if self.credential_service and not router_api_keys:
                groq_key = await self.credential_service.groq_key(session, user=user)
                if groq_key:
                    provider_api_keys["groq"] = groq_key
                provider_key = getattr(self.credential_service, "provider_key", None)
                if provider_key:
                    for provider_name in (GEMINI_PROVIDER, NVIDIA_NIM_PROVIDER, OPENROUTER_PROVIDER):
                        value = await provider_key(session, user=user, provider=provider_name)
                        if value:
                            provider_api_keys[provider_name] = value
            if active_provider.provider_name == "groq":
                provider_api_key = provider_api_keys.get("groq")
                if not provider_api_key:
                    raise AssistantUnavailableError("Add your personal Groq API key before using the assistant.")
            elif active_provider.provider_name == "best_fit" and not provider_api_keys:
                raise AssistantUnavailableError("Add at least one personal AI provider key.")
            if route == AssistantRoute.COMBINED_ANSWER:
                if progress:
                    await progress("Generating answer", None, None)
                note_answer = await active_provider.generate(
                    prompt=prompt,
                    route=AssistantRoute.ANSWER_FROM_NOTES,
                    sources=sources,
                    instructions=instructions,
                    safety_identifier=safety_identifier,
                    api_key=provider_api_key,
                    api_keys=provider_api_keys,
                    conversation_context=conversation_context,
                    images=images,
                )
                general_answer = await active_provider.generate(
                    prompt=prompt,
                    route=AssistantRoute.GENERAL_ANSWER,
                    sources=[],
                    instructions=instructions,
                    safety_identifier=safety_identifier,
                    api_key=provider_api_key,
                    api_keys=provider_api_keys,
                    conversation_context=conversation_context,
                    allow_general_knowledge=True,
                )
                synthesis_prompt = (
                    "Answer the request by combining these drafts. Prefer cited note facts when "
                    "they conflict. "
                    f"Label any general explanation or example as general AI context.\n\n"
                    f"NOTE DRAFT:\n{note_answer.answer or ''}\n\n"
                    f"GENERAL DRAFT:\n{general_answer.answer or ''}\n\nREQUEST:\n{prompt}"
                )
                generated = await active_provider.generate(
                    prompt=synthesis_prompt,
                    route=route,
                    sources=sources,
                    instructions=instructions,
                    safety_identifier=safety_identifier,
                    api_key=provider_api_key,
                    api_keys=provider_api_keys,
                    conversation_context=conversation_context,
                    allow_general_knowledge=True,
                )
            elif route == AssistantRoute.CREATE_NOTE:
                if self.card_context_builder and unique_attachment_ids:
                    filters = await self._create_retrieval_filters(
                        provider=active_provider,
                        prompt=prompt,
                        safety_identifier=safety_identifier,
                        api_key=provider_api_key,
                        api_keys=provider_api_keys,
                    )
                    selected_path = filters.pop("retrieval_path")
                    topics = filters.pop("topics")
                    selected_attachment_revisions, selected_attachment_metadata = (
                        await self._selected_attachment_context(
                            session,
                            user=user,
                            workspace=workspace,
                            attachment_ids=unique_attachment_ids,
                        )
                    )
                    context_arguments = {
                        "workspace_id": workspace.id,
                        "attachment_revisions": selected_attachment_revisions,
                        "instruction": prompt,
                        "query_vector": (
                            self.retrieval_service.encode_query(prompt)
                            if self.retrieval_service else ()
                        ),
                    }
                    selected_context = (
                        await self.card_context_builder.build_topic_hybrid_context(
                            session, topics=topics, **context_arguments
                        )
                        if selected_path == RetrievalStrategy.TOPIC_HYBRID.value
                        else await self.card_context_builder.build_broad_document_context(
                            session, topics=topics, **context_arguments
                        )
                    )
                    if selected_context is None or not selected_context.chunks:
                        raise NoIndexedEvidenceError(
                            "No indexed evidence matched the selected-document retrieval filters. "
                            "Refine the request or select different sources."
                        )
                    RetrievalStrategyRouter.log_candidate_count(
                        workspace_id=workspace.id,
                        actor_email=user.email,
                        strategy=RetrievalStrategy(selected_path),
                        candidate_count=len(selected_context.chunks),
                    )
                    sources = [
                        GroundingSource(
                            ref=f"chunk-{chunk.id}",
                            note_id=None,
                            attachment_id=attachment_id,
                            source_type=source_type,
                            drive_file_id=selected_attachment_metadata[attachment_id].drive_file_id,
                            name=selected_attachment_metadata[attachment_id].name,
                            revision_id=revision_id,
                            content=_format_chunk_grounding_content(
                                description=description,
                                text=chunk.text,
                            ),
                            section_path=tuple(chunk.section_path or ()),
                            line_start=chunk.line_start,
                            line_end=chunk.line_end,
                            parent_ids=selected_attachment_metadata[attachment_id].parent_ids,
                        )
                        for (
                            chunk,
                            _,
                            attachment_id,
                            source_type,
                            revision_id,
                            description,
                        ) in selected_context.chunks
                        if attachment_id
                    ]
                    self._log("Selected create retrieval evidence", workspace, user, run.id)
                    logger.info(
                        "Create retrieval route resolved workspace_id=%s actor_email=%s "
                        "item_id=%s selected_path=%s",
                        workspace.id,
                        user.email.strip().casefold(),
                        run.id,
                        selected_path,
                    )
                if progress:
                    await progress("Drafting note", None, None)
                generated = await self._generate_create_proposal(
                    provider=active_provider,
                    prompt=prompt,
                    sources=sources,
                    instructions=instructions,
                    safety_identifier=safety_identifier,
                    api_key=provider_api_key,
                    api_keys=provider_api_keys,
                    conversation_context=conversation_context,
                    include_default_create_guidance=include_default_create_guidance,
                )
            elif route == AssistantRoute.UPDATE_NOTE:
                if progress:
                    await progress("Drafting changes", None, None)
                generated = await self._generate_update_proposal(
                    provider=active_provider,
                    prompt=prompt,
                    sources=sources,
                    instructions=instructions,
                    safety_identifier=safety_identifier,
                    api_key=provider_api_key,
                    api_keys=provider_api_keys,
                    conversation_context=conversation_context,
                )
            else:
                if progress and route in READ_ROUTES:
                    await progress("Generating answer", None, None)
                generated = await active_provider.generate(
                    prompt=prompt,
                    route=route,
                    sources=sources,
                    instructions=instructions,
                    safety_identifier=safety_identifier,
                    api_key=provider_api_key,
                    api_keys=provider_api_keys,
                    conversation_context=conversation_context,
                    allow_general_knowledge=route == AssistantRoute.GENERAL_ANSWER,
                    images=images,
                    max_completion_tokens=(
                        self._action_completion_tokens(len(sources))
                        if route == AssistantRoute.UPDATE_NOTE
                        else None
                    ),
                )
            if progress:
                if route in READ_ROUTES:
                    await progress("Saving response", None, None)
                elif route == AssistantRoute.CREATE_NOTE:
                    await progress("Saving proposal", None, None)
                elif route == AssistantRoute.UPDATE_NOTE:
                    await progress("Saving proposals", None, None)
            reply = await self._persist_result(
                session,
                user=user,
                workspace=workspace,
                conversation=conversation,
                run=run,
                prompt=prompt,
                route=route,
                sources=sources,
                generated=generated,
                retrieval_strategy=effective_retrieval_strategy,
                allow_no_change=allow_no_change,
                create_knowledge_scope=create_knowledge_scope,
                expected_create_name=expected_create_name,
                defer_conversation_persistence=defer_conversation_persistence,
                response_mode=effective_response_mode
                or (
                    "general"
                    if route == AssistantRoute.GENERAL_ANSWER
                    else "combined"
                    if route == AssistantRoute.COMBINED_ANSWER
                    else "notes"
                ),
            )
            if progress:
                if route in READ_ROUTES:
                    await progress("Answer ready", None, None)
                elif route == AssistantRoute.CREATE_NOTE:
                    await progress("Ready for review", None, None)
                elif route == AssistantRoute.UPDATE_NOTE:
                    await progress("Ready for review", None, None)
        except GenerativeAiError as error:
            run.status = "failed"
            run.error_code = error.error_code or "provider_error"
            run.completed_at = datetime.now(UTC)
            await session.commit()
            logger.info(
                "Assistant provider request failed household_id=%s actor_email=%s "
                "run_id=%s error_code=%s finish_reason=%s",
                workspace.id,
                user.email.strip().casefold(),
                run.id,
                run.error_code,
                re.sub(
                    r"[^a-zA-Z0-9_-]",
                    "_",
                    str(error.metadata.get("finish_reason", "unknown"))[:64],
                ),
            )
            raise
        except Exception:
            run.status = "failed"
            run.error_code = "execution_error"
            run.completed_at = datetime.now(UTC)
            await session.commit()
            self._log("Assistant request execution failed", workspace, user, run.id)
            raise
        self._log("Assistant request processing completed", workspace, user, run.id)
        return reply

    async def _answer_retrieval_decision(
        self, *, provider: GenerativeAiProvider, prompt: str, workspace: Workspace,
        user: User, safety_identifier: str, api_key: str | None,
        api_keys: dict[str, str], enabled_models: dict[str, frozenset[str]],
        session: AsyncSession,
    ) -> RetrievalDecision:
        operation_id = str(uuid4())
        try:
            provider_options: dict[str, object] = {}
            if getattr(provider, "providers", None):
                provider_options = {
                    "enabled_models": enabled_models or None,
                    "quota_session": session,
                    "log_context": {
                        "household_id": workspace.id,
                        "actor_email": user.email.strip().casefold(),
                        "operation_id": operation_id,
                    },
                }
            result = await provider.generate(
                prompt=prompt, route=AssistantRoute.ANSWER_RETRIEVAL_ROUTER,
                sources=[], instructions=[], safety_identifier=safety_identifier,
                api_key=api_key, api_keys=api_keys, allow_general_knowledge=False,
                max_completion_tokens=800, **provider_options,
            )
            if result.kind != "answer":
                raise ValueError("invalid_answer_router_kind")
            decision = RetrievalStrategyRouter.from_answer_output(json.loads(result.answer or ""))
            logger.info(
                "Answer retrieval route selected household_id=%s actor_email=%s operation_id=%s strategy=%s",
                workspace.id, user.email.strip().casefold(), operation_id, decision.strategy.value,
            )
            return decision
        except Exception as error:
            decision = RetrievalStrategyRouter.preprocess_answer_query(prompt)
            logger.warning(
                "Answer retrieval fallback selected household_id=%s actor_email=%s operation_id=%s error_type=%s strategy=%s",
                workspace.id, user.email.strip().casefold(), operation_id,
                type(error).__name__, decision.strategy.value,
            )
            return decision

    async def _create_retrieval_filters(
        self,
        *,
        provider: GenerativeAiProvider,
        prompt: str,
        available_document_titles: Iterable[str] = (),
        safety_identifier: str,
        api_key: str | None,
        api_keys: dict[str, str],
    ) -> dict[str, str | bool | list[str] | None]:
        """Route retrieval and extract the requested metadata constraints."""
        result = await provider.generate(
            prompt=prompt,
            route=AssistantRoute.CREATE_RETRIEVAL_FILTER,
            sources=[],
            instructions=[],
            safety_identifier=safety_identifier,
            api_key=api_key,
            api_keys=api_keys,
            allow_general_knowledge=False,
            max_completion_tokens=1600,
        )
        try:
            decision = RetrievalStrategyRouter.from_untrusted_output(
                json.loads(result.answer or "")
            )
        except (json.JSONDecodeError, ValueError) as error:
            raise GenerativeAiError("Create retrieval router returned invalid filters.") from error
        return {
            **decision.constraints.as_card_filters(),
            "retrieval_path": decision.strategy.value,
            "topics": list(decision.topics),
        }

    async def _update_retrieval_decision(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        prompt: str,
    ) -> RetrievalDecision:
        """Route selected update-document retrieval with the requester's credentials."""
        if self.credential_service is None:
            raise AssistantUnavailableError(
                "Add a personal AI provider key before using document retrieval for updates."
            )
        api_keys: dict[str, str] = {}
        groq_key = await self.credential_service.groq_key(session, user=user)
        if groq_key:
            api_keys["groq"] = groq_key
        provider_key = getattr(self.credential_service, "provider_key", None)
        if provider_key:
            for provider_name in (
                GEMINI_PROVIDER,
                NVIDIA_NIM_PROVIDER,
                OPENROUTER_PROVIDER,
            ):
                value = await provider_key(session, user=user, provider=provider_name)
                if value:
                    api_keys[provider_name] = value
        if self.provider.provider_name == "groq" and not api_keys.get("groq"):
            raise AssistantUnavailableError(
                "Add your personal Groq API key before using the assistant."
            )
        if self.provider.provider_name == "best_fit" and not api_keys:
            raise AssistantUnavailableError("Add at least one personal AI provider key.")
        preferences = parse_user_ai_preferences(user.ai_preferences)
        enabled_models = enabled_model_map(preferences)
        operation_id = str(uuid4())
        provider_kwargs: dict[str, object] = {
            "prompt": prompt,
            "route": AssistantRoute.CREATE_RETRIEVAL_FILTER,
            "sources": [],
            "instructions": [],
            "safety_identifier": hashlib.sha256(user.id.encode()).hexdigest(),
            "api_key": api_keys.get("groq"),
            "api_keys": api_keys,
            "allow_general_knowledge": False,
            "max_completion_tokens": 1600,
        }
        if getattr(self.provider, "providers", None):
            provider_kwargs["enabled_models"] = enabled_models
            provider_kwargs["quota_session"] = session
        if self.provider.provider_name == "best_fit":
            provider_kwargs["log_context"] = {
                "household_id": workspace.id,
                "actor_email": user.email.strip().casefold(),
                "operation_id": operation_id,
            }
        result = await self.provider.generate(**provider_kwargs)  # type: ignore[arg-type]
        try:
            decision = RetrievalStrategyRouter.from_untrusted_output(
                json.loads(result.answer or "")
            )
        except (json.JSONDecodeError, ValueError) as error:
            raise GenerativeAiError("Update retrieval router returned invalid filters.") from error
        logger.info(
            "Update retrieval decision routed household_id=%s actor_email=%s operation_id=%s strategy=%s",
            workspace.id,
            user.email.strip().casefold(),
            operation_id,
            decision.strategy,
        )
        return decision

    async def _generate_create_proposal(
        self,
        *,
        provider: GenerativeAiProvider,
        prompt: str,
        sources: list[GroundingSource],
        instructions: list[str],
        safety_identifier: str,
        api_key: str | None,
        conversation_context: list[str],
        api_keys: dict[str, str] | None = None,
        include_default_create_guidance: bool = False,
    ) -> GeneratedResult:
        """Draft oversized create requests section by section within provider budgets."""
        batches = self._source_batches(
            provider,
            sources,
            prompt=prompt,
            instructions=instructions,
            conversation_context=conversation_context,
            route=AssistantRoute.CREATE_NOTE,
            max_source_count=max(1, 16_384 // self.create_reserved_completion_tokens),
            completion_tokens_per_source=self.create_reserved_completion_tokens,
            include_default_create_guidance=include_default_create_guidance,
        )
        if len(batches) == 1:
            return await provider.generate(
                prompt=prompt,
                route=AssistantRoute.CREATE_NOTE,
                sources=sources,
                instructions=instructions,
                safety_identifier=safety_identifier,
                api_key=api_key,
                api_keys=api_keys or {},
                conversation_context=conversation_context,
                max_completion_tokens=self._create_action_completion_tokens(len(sources)),
                include_default_create_guidance=include_default_create_guidance,
            )
        section_groups: dict[
            tuple[str, str | None, tuple[str, ...]], list[GroundingSource]
        ] = {}
        for source in sources:
            document_id = (
                source.attachment_id
                or source.drive_file_id
                or source.note_id
                or source.ref
            )
            group_key = (document_id, source.revision_id, tuple(source.section_path))
            section_groups.setdefault(group_key, []).append(source)

        completed_sections: list[
            tuple[tuple[str, str | None], tuple[str, ...], GeneratedProposal]
        ] = []
        draft_call_count = 0
        last_call_metadata: dict[str, object] = {}
        for group_key, section_sources in section_groups.items():
            document_identity = group_key[:2]
            section_path = group_key[2]
            section_prompt = self._create_section_prompt(prompt, section_path)
            remaining = list(section_sources)
            unfinished_content: str | None = None
            carried_refs: tuple[str, ...] = ()
            section_proposal: GeneratedProposal | None = None
            while remaining:
                request_prompt = (
                    f"{section_prompt}\n\nContinue only this unfinished section. "
                    "Return its complete revised content; do not repeat any other section."
                    if unfinished_content is not None
                    else section_prompt
                )
                continuation_source = None
                request_sources = list(remaining)
                continuation_output_reserve = 0
                if unfinished_content is not None:
                    continuation_source = GroundingSource(
                        ref="continuation-draft",
                        note_id=None,
                        drive_file_id="generated-section-draft",
                        name=f"Unfinished section: {' > '.join(section_path) or 'Document'}",
                        revision_id="draft",
                        content=(
                            "UNFINISHED SECTION DRAFT; revise and return this section in full:\n"
                            f"{unfinished_content}\n\n"
                            "ORIGINAL SOURCE REFS:\n" + "\n".join(carried_refs)
                        ),
                        source_type="draft",
                        section_path=section_path,
                    )
                    request_sources.insert(0, continuation_source)
                    continuation_output_reserve = (len(unfinished_content) + 3) // 4
                    if (
                        continuation_output_reserve
                        + 2 * self.create_reserved_completion_tokens
                        > 16_384
                    ):
                        raise AssistantCapacityError(
                            "The unfinished create section and one new source exceed output capacity."
                        )
                max_source_count = max(
                    1,
                    (16_384 - continuation_output_reserve)
                    // self.create_reserved_completion_tokens,
                )
                next_batches = self._source_batches(
                    provider,
                    request_sources,
                    prompt=request_prompt,
                    instructions=instructions,
                    conversation_context=[],
                    max_source_count=max_source_count,
                    completion_tokens_per_source=self.create_reserved_completion_tokens,
                    completion_tokens_overhead=continuation_output_reserve,
                    include_default_create_guidance=include_default_create_guidance,
                )
                batch = next_batches[0]
                raw_batch = (
                    batch[1:]
                    if continuation_source is not None and batch and batch[0] is continuation_source
                    else batch
                )
                if not raw_batch:
                    raise AssistantContextLimitError(
                        "A new create evidence chunk cannot fit with its unfinished section draft."
                    )
                result = await provider.generate(
                    prompt=request_prompt,
                    route=AssistantRoute.CREATE_NOTE,
                    sources=batch,
                    instructions=instructions,
                    safety_identifier=safety_identifier,
                    api_key=api_key,
                    api_keys=api_keys or {},
                    conversation_context=[],
                    max_completion_tokens=min(
                        16_384,
                        len(batch) * self.create_reserved_completion_tokens
                        + continuation_output_reserve,
                    ),
                    include_default_create_guidance=include_default_create_guidance,
                )
                draft_call_count += 1
                last_call_metadata = dict(result.metadata)
                if result.kind != "proposal" or result.proposal is None:
                    raise GenerativeAiError("Provider did not return a create-note section draft.")
                if result.proposal.operation != "create_note":
                    raise GenerativeAiError(
                        "Provider returned an invalid create-note section operation."
                    )
                allowed_refs = set(carried_refs) | {source.ref for source in raw_batch}
                if continuation_source is not None:
                    allowed_refs.add(continuation_source.ref)
                unknown_refs = set(result.proposal.source_refs) - allowed_refs
                if unknown_refs:
                    raise GenerativeAiError("Provider cited an unknown create-note source.")
                resolved_refs = tuple(
                    dict.fromkeys(
                        reference
                        for item_ref in result.proposal.source_refs
                        for reference in (
                            carried_refs if item_ref == "continuation-draft" else (item_ref,)
                        )
                    )
                )
                carried_refs = resolved_refs
                unfinished_content = result.proposal.content or result.proposal.preview
                if not unfinished_content.strip():
                    raise GenerativeAiError("Provider returned an empty create-note section.")
                section_proposal = result.proposal
                remaining = remaining[len(raw_batch):]
            if section_proposal is not None:
                completed_sections.append(
                    (
                        document_identity,
                        section_path,
                        replace(
                            section_proposal,
                            content=unfinished_content,
                            source_refs=carried_refs,
                        ),
                    )
                )

        first_proposal = completed_sections[0][2]
        name = next(
            (
                proposal.name.strip()
                for _, _, proposal in completed_sections
                if proposal.name and proposal.name.strip()
            ),
            "Untitled note",
        )
        suppress_title = bool(
            re.search(r"\b(no|without|omit|skip)\s+(?:a\s+)?title\b", prompt, re.IGNORECASE)
        )
        suppress_headings = bool(
            re.search(
                r"\b(no|without|omit|skip)\s+(?:any\s+)?(?:section\s+)?headings\b",
                prompt,
                re.IGNORECASE,
            )
        )
        content_sections: list[str] = []
        previous_path: tuple[str, ...] = ()
        previous_document: tuple[str, str | None] | None = None
        for document_identity, path, item in completed_sections:
            if document_identity != previous_document:
                previous_path = ()
            content_sections.append(
                self._format_create_section(
                    path,
                    item.content or "",
                    name=name,
                    previous_path=previous_path,
                    include_heading=not suppress_headings,
                )
            )
            previous_path = path
            previous_document = document_identity
        source_refs = tuple(
            dict.fromkeys(
                reference
                for _, _, proposal in completed_sections
                for reference in proposal.source_refs
            )
        )
        content_body = "\n\n".join(content_sections)
        content = (
            f"# {name}\n\n{content_body}"
            if not suppress_title
            else content_body
        )
        proposal = GeneratedProposal(
            operation="create_note",
            target_id=None,
            name=name,
            content=content,
            tag_ids=tuple(dict.fromkeys(
                tag for _, _, item in completed_sections for tag in item.tag_ids
            )),
            preview=" ".join(
                dict.fromkeys(
                    item.preview.strip()
                    for _, _, item in completed_sections
                    if item.preview.strip()
                )
            ),
            reason=first_proposal.reason,
            source_refs=source_refs,
        )
        return GeneratedResult(
            kind="proposal",
            proposal=proposal,
            metadata={
                **last_call_metadata,
                "create_evidence_batches": draft_call_count,
                "create_sections": len(completed_sections),
            },
        )

    @staticmethod
    def _create_section_prompt(prompt: str, section_path: tuple[str, ...]) -> str:
        path = " > ".join(section_path) or "Document"
        format_override = []
        if re.search(r"\b(no|without|omit|skip)\s+(?:a\s+)?title\b", prompt, re.IGNORECASE):
            format_override.append("Do not add a document title.")
        if re.search(
            r"\b(no|without|omit|skip)\s+(?:any\s+)?(?:section\s+)?headings\b",
            prompt,
            re.IGNORECASE,
        ):
            format_override.append(
                "Do not add section headings; return only the requested body format."
            )
        overrides = "\n".join(format_override)
        return (
            f"{prompt}\n\n{CREATE_SECTION_DRAFT_GUIDANCE}\n"
            f"SECTION PATH TO DRAFT: {path}"
            + (f"\nFORMAT OVERRIDE FROM USER REQUEST:\n{overrides}" if overrides else "")
        )

    @staticmethod
    def _format_create_section(
        section_path: tuple[str, ...],
        content: str,
        *,
        name: str,
        previous_path: tuple[str, ...] = (),
        include_heading: bool = True,
    ) -> str:
        """Add deterministic section headings while retaining generated body headings."""
        lines = content.strip().splitlines()
        path_labels = set(section_path) | {name}
        while lines:
            heading = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", lines[0])
            heading_level = re.match(r"^\s{0,3}(#{1,6})", lines[0]) if heading else None
            if heading and (
                (heading_level is not None and len(heading_level.group(1)) == 1)
                or heading.group(1).strip() in path_labels
            ):
                lines.pop(0)
                while lines and not lines[0].strip():
                    lines.pop(0)
                continue
            break
        common_prefix_length = 0
        for previous, current in zip(previous_path, section_path):
            if previous != current:
                break
            common_prefix_length += 1
        heading_lines = (
            [
                f"{'#' * min(6, index + 2)} {label}"
                for index, label in enumerate(
                    section_path[common_prefix_length:], start=common_prefix_length
                )
            ]
            if include_heading
            else []
        )
        if include_heading and not section_path:
            heading_lines = ["## Content"]
        body = "\n".join(lines).strip()
        parts = []
        if heading_lines:
            parts.append("\n".join(heading_lines))
        if body:
            parts.append(body)
        return "\n\n".join(parts)

    def _update_extraction_provider_cap(self) -> int:
        """Return the largest completion request supported by an eligible provider."""
        if isinstance(self.provider, BestFitGenerativeAiProvider):
            configured_caps = [
                int(getattr(provider, "max_completion_tokens"))
                for provider in self.provider.providers
                if getattr(provider, "max_completion_tokens", None) is not None
            ]
            if not configured_caps:
                return 16_384
            return max(1, max(configured_caps))
        configured_cap = getattr(self.provider, "max_completion_tokens", None)
        if configured_cap is None:
            # Lightweight/local adapters may not expose a model limit. Preserve their
            # historical contract while configured hosted providers use their declared cap.
            return 16_384
        return max(1, int(configured_cap))

    @staticmethod
    def _update_extraction_desired_tokens(sources: list[GroundingSource]) -> int:
        """Estimate uncapped extraction output at 40% of source token count."""
        source_characters = sum(len(source.content) for source in sources)
        approximate_input_tokens = math.ceil(source_characters / 4)
        return max(1, math.ceil(approximate_input_tokens * 0.4))

    def _update_extraction_completion_tokens(
        self, sources: list[GroundingSource]
    ) -> int:
        """Apply a 500-token per-batch floor within provider limits."""
        return min(
            self._update_extraction_provider_cap(),
            max(500, self._update_extraction_desired_tokens(sources)),
        )

    def _fragment_update_extraction_sources(
        self, sources: list[GroundingSource]
    ) -> list[GroundingSource]:
        """Split any single source whose desired output exceeds provider capacity."""
        cap = self._update_extraction_provider_cap()
        max_characters = max(4, math.floor(cap * 10))
        fragments: list[GroundingSource] = []
        original_refs = [source.ref for source in sources]
        if len(original_refs) != len(set(original_refs)):
            raise GenerativeAiError("Update item extraction received duplicate item references.")
        for source in sources:
            if self._update_extraction_desired_tokens([source]) <= cap:
                fragments.append(source)
                continue
            content = source.content
            part_index = 1
            while content:
                end = min(len(content), max_characters)
                if end < len(content):
                    boundary = max(
                        content.rfind("\n", 0, end),
                        content.rfind(" ", 0, end),
                    )
                    if boundary > 0:
                        end = boundary + 1
                fragments.append(
                    replace(
                        source,
                        ref=f"{source.ref}::fragment-{part_index}",
                        content=content[:end],
                    )
                )
                content = content[end:]
                part_index += 1
        fragment_refs = [source.ref for source in fragments]
        if len(fragment_refs) != len(set(fragment_refs)):
            raise GenerativeAiError("Update item extraction generated duplicate fragment references.")
        return fragments

    def _source_batches(
        self,
        provider: GenerativeAiProvider,
        sources: list[GroundingSource],
        *,
        prompt: str,
        instructions: list[str],
        conversation_context: list[str],
        max_source_count: int | None = None,
        completion_tokens_per_source: int = 160,
        completion_tokens_overhead: int = 0,
        completion_tokens_for_sources: Callable[[list[GroundingSource]], int] | None = None,
        completion_tokens_required_for_sources: Callable[[list[GroundingSource]], int] | None = None,
        route: AssistantRoute = AssistantRoute.CREATE_NOTE,
        include_default_create_guidance: bool = False,
    ) -> list[list[GroundingSource]]:
        """Pack complete source records within a serialized-request token budget."""
        if not sources:
            return [[]]
        batches: list[list[GroundingSource]] = []
        batch: list[GroundingSource] = []
        for source in sources:
            candidate = [*batch, source]
            exceeds_legacy_character_budget = (
                self.create_evidence_batch_characters is not None
                and sum(len(value.content) for value in candidate)
                > self.create_evidence_batch_characters
            )
            if batch and (
                (max_source_count is not None and len(candidate) > max_source_count)
                or exceeds_legacy_character_budget
                or (
                    completion_tokens_required_for_sources is not None
                    and completion_tokens_required_for_sources(candidate)
                    > self._update_extraction_provider_cap()
                )
                or self._create_request_tokens(
                    candidate,
                    prompt=prompt,
                    instructions=instructions,
                    conversation_context=conversation_context,
                    route=route,
                    include_default_create_guidance=include_default_create_guidance,
                ) > self._create_input_budget(
                    provider,
                    source_count=len(candidate),
                    completion_tokens_per_source=completion_tokens_per_source,
                    completion_tokens_overhead=completion_tokens_overhead,
                    completion_tokens_override=(
                        completion_tokens_for_sources(candidate)
                        if completion_tokens_for_sources is not None
                        else None
                    ),
                )
            ):
                batches.append(batch)
                batch = []
            batch.append(source)
            if self.create_evidence_batch_characters is None and self._create_request_tokens(
                batch,
                prompt=prompt,
                instructions=instructions,
                conversation_context=conversation_context,
                route=route,
                include_default_create_guidance=include_default_create_guidance,
            ) > self._create_input_budget(
                provider,
                source_count=len(batch),
                completion_tokens_per_source=completion_tokens_per_source,
                completion_tokens_overhead=completion_tokens_overhead,
                completion_tokens_override=(
                    completion_tokens_for_sources(batch)
                    if completion_tokens_for_sources is not None
                    else None
                ),
            ):
                # A single source is kept intact for citation integrity; the provider
                # receives a clear bounded error instead of silently truncating it.
                raise AssistantContextLimitError(
                    "A create evidence chunk exceeds the model input budget."
                )
        if batch:
            batches.append(batch)
        return batches

    def _action_completion_tokens(self, source_count: int) -> int:
        """Retain the existing update completion budget per source."""
        # Match the provider setting's maximum completion-token contract.
        return min(16_384, max(1, source_count) * 160)

    def _create_action_completion_tokens(self, source_count: int) -> int:
        """Reserve the configured create completion budget per source."""
        return min(
            16_384,
            max(1, source_count) * self.create_reserved_completion_tokens,
        )

    def _create_input_budget(
        self,
        provider: GenerativeAiProvider,
        *,
        source_count: int = 1,
        completion_tokens_per_source: int = 160,
        completion_tokens_overhead: int = 0,
        completion_tokens_override: int | None = None,
    ) -> int:
        """Respect the configured cap plus an adapter's live request capacity.

        Providers may expose ``create_input_token_capacity`` after accounting for
        their model context window and currently configured token quota.  Keeping
        this optional preserves the generic provider contract for local/test
        adapters while letting hosted adapters constrain evidence batches.
        """
        completion_tokens = completion_tokens_override or min(
            16_384,
            max(1, source_count) * completion_tokens_per_source
            + completion_tokens_overhead,
        )
        configured_budget = (
            self.create_target_total_tokens
            - completion_tokens
            - self.create_safety_margin_tokens
        )
        provider_capacity = getattr(provider, "create_input_token_capacity", None)
        if callable(provider_capacity):
            try:
                configured_budget = min(
                    configured_budget,
                    int(
                        provider_capacity(
                            completion_tokens=completion_tokens,
                            safety_margin_tokens=self.create_safety_margin_tokens,
                        )
                    ),
                )
            except AttributeError:
                # Lightweight test/local adapters may implement only generate().
                pass
        if configured_budget < 1:
            raise AssistantCapacityError(
                "The active provider cannot fit the requested create-note output."
            )
        return configured_budget

    @staticmethod
    def _create_request_tokens(
        sources: list[GroundingSource],
        *,
        prompt: str,
        instructions: list[str],
        conversation_context: list[str],
        route: AssistantRoute = AssistantRoute.CREATE_NOTE,
        include_default_create_guidance: bool = False,
    ) -> int:
        """Estimate tokens from the same serialized messages sent by provider adapters."""
        messages = build_legacy_messages(
            route=route,
            prompt=prompt,
            sources=sources,
            instructions=instructions,
            conversation_context=conversation_context,
            images=None,
            include_default_create_guidance=include_default_create_guidance,
        )
        serialized_messages = json.dumps(
            [
                {"role": "system", "content": messages.system},
                {"role": "user", "content": messages.user},
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return max(1, len(serialized_messages) // 4)

    @staticmethod
    def _build_add_to_note_prompt(answer: str) -> str:
        normalized_answer = answer.strip()
        if not normalized_answer:
            raise AssistantError("The assistant answer is empty and cannot be added to a note.")
        return f"{ADD_TO_NOTE_PROMPT_PREFIX}{normalized_answer}"

    @staticmethod
    def _is_default_create_request(raw_prompt: str, explicit_route: str | None) -> bool:
        return (
            not raw_prompt
            or raw_prompt.casefold() == "/create"
            or (explicit_route is not None and not raw_prompt)
        )

    @staticmethod
    def _resolve_request(
        *, prompt: str, explicit_route: str | None, response_mode: str | None
    ) -> tuple[AssistantRoute, str, str | None]:
        """Resolve only explicit commands; answer mode controls all other prompts."""
        normalized_prompt = prompt.strip()
        command, separator, command_prompt = normalized_prompt.partition(" ")
        command_route = ACTION_COMMAND_ROUTES.get(command.casefold())
        if command_route:
            resolved_prompt = command_prompt.strip() if separator else ""
            return command_route, resolved_prompt or DEFAULT_ACTION_PROMPTS[command_route], None

        if explicit_route:
            route = ACTION_COMMAND_ROUTES.get(explicit_route.casefold())
            if route is None:
                try:
                    route = AssistantRoute(explicit_route)
                except ValueError as error:
                    raise AssistantUnsupportedError("This assistant action is not supported.") from error
            if route in PROPOSAL_OPERATIONS:
                default_prompt = DEFAULT_ACTION_PROMPTS.get(route)
                return route, normalized_prompt or default_prompt or normalized_prompt, None
            if route not in READ_ROUTES:
                raise AssistantUnsupportedError("This assistant action is not supported.")
            if response_mode is None:
                return route, normalized_prompt, None

        if response_mode is not None:
            route = ANSWER_MODE_ROUTES.get(response_mode)
            if route is None:
                raise AssistantUnsupportedError("Response mode is not supported.")
            return route, normalized_prompt, response_mode
        return AssistantRoute.ANSWER_FROM_NOTES, normalized_prompt, "notes"

    async def update_candidates(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        prompt: str,
        limit: int = 12,
    ) -> list[UpdateCandidate]:
        """Return permission-checked, chunk-level targets before an update is drafted."""
        if self.retrieval_service is None:
            raise AssistantUnavailableError(
                "Update target retrieval is unavailable on this server."
            )
        retrieved = await self.retrieval_service.retrieve_workspace(
            session,
            workspace_id=workspace.id,
            prompt=prompt,
            limit=limit,
            viewer_user_id=user.id,
            note_only=True,
        )
        candidates: list[UpdateCandidate] = []
        verified_notes: dict[str, NoteView] = {}
        for chunk in retrieved:
            if not chunk.note_id:
                continue
            # Drive-backed access is re-checked before exposing the candidate.
            note = verified_notes.get(chunk.note_id)
            if note is None:
                try:
                    note = await self.workspace_service.get_note(
                        session, user=user, workspace=workspace, note_id=chunk.note_id
                    )
                except WorkspaceItemNotFoundError:
                    continue
                verified_notes[chunk.note_id] = note
            candidates.append(
                UpdateCandidate(
                    chunk_id=chunk.chunk_id,
                    note_id=note.id,
                    name=note.name,
                    section_path=chunk.section_path,
                    line_start=chunk.line_start,
                    line_end=chunk.line_end,
                    excerpt=chunk.text[:500],
                )
            )
        self._log("Update candidates retrieved", workspace, user, str(len(candidates)))
        return candidates

    async def submit_note_updates(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        prompt: str,
        note_ids: list[str],
        source_note_ids: list[str] | None = None,
        attachment_ids: list[str] | None = None,
        selected_chunk_ids: list[str] | None = None,
        selected_document_chunk_ids: list[str] | None = None,
        selected_document_chunk_ids_by_note: dict[str, list[str]] | None = None,
        additional_sources: list[GroundingSource] | None = None,
        defer_conversation_persistence: bool = False,
        progress: Callable[[str, int | None, int | None], Awaitable[None]] | None = None,
    ) -> list[AssistantReply]:
        """Create one independently approvable update proposal for each selected note."""
        unique_note_ids = list(dict.fromkeys(note_ids))
        if not unique_note_ids:
            return await self.submit_general_update(
                session,
                user=user,
                workspace=workspace,
                prompt=prompt,
                additional_sources=additional_sources,
                defer_conversation_persistence=defer_conversation_persistence,
            )
        unique_source_note_ids = list(dict.fromkeys(source_note_ids or []))
        if len(unique_note_ids) > 10 or (
            len(unique_source_note_ids) + len(attachment_ids or []) > 10
        ):
            raise AssistantError("Select at most 10 sources per assistant request.")

        replies: list[AssistantReply] = []
        await self._ensure_update_inputs_current(
            session, user=user, workspace=workspace,
            note_ids=list(dict.fromkeys([*unique_note_ids, *unique_source_note_ids])),
            attachment_ids=list(dict.fromkeys(attachment_ids or [])),
        )
        total = len(unique_note_ids)
        if progress:
            await progress(
                "Drafting changes",
                0 if total > 1 else None,
                total if total > 1 else None,
            )
        for index, note_id in enumerate(unique_note_ids, start=1):
            replies.append(
                await self.submit(
                    session,
                    user=user,
                    workspace=workspace,
                    prompt=prompt,
                    note_ids=[note_id],
                    source_note_ids=unique_source_note_ids,
                    attachment_ids=attachment_ids,
                    selected_chunk_ids=selected_chunk_ids,
                    selected_document_chunk_ids=(
                        (selected_document_chunk_ids_by_note or {}).get(note_id)
                        or selected_document_chunk_ids
                    ),
                    grounding_scope="selected",
                    explicit_route=AssistantRoute.UPDATE_NOTE.value,
                    additional_sources=additional_sources,
                    defer_conversation_persistence=defer_conversation_persistence,
                    progress=None,
                )
            )
            if progress and total > 1:
                await progress("Drafting changes", index, total)
            if progress:
                await progress(
                    "Saving proposals",
                    index if total > 1 else None,
                    total if total > 1 else None,
                )
        self._log("Selected note updates proposed", workspace, user, workspace.id)
        return replies

    async def submit_update_flow(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        prompt: str,
        note_ids: list[str],
        source_note_ids: list[str] | None = None,
        attachment_ids: list[str] | None = None,
        selected_chunk_ids: list[str] | None = None,
        progress: Callable[[str, int | None, int | None], Awaitable[None]] | None = None,
    ) -> list[AssistantReply]:
        """Resolve UI Update targets and return one reviewable proposal per note."""
        targets = list(dict.fromkeys(note_ids))
        attachments = list(dict.fromkeys(attachment_ids or []))
        if len(set(note_ids)) > 10 or len(set(source_note_ids or [])) + len(attachments) > 10:
            raise AssistantError("Select at most 10 sources per assistant request.")
        if progress:
            await progress("Finding matching notes", None, None)
        selected_document_ids_by_note: dict[str, list[str]] | None = None
        target_chunk_ids = selected_chunk_ids
        if attachments:
            await self._ensure_update_inputs_current(
                session, user=user, workspace=workspace,
                note_ids=list(dict.fromkeys([*targets, *(source_note_ids or [])])),
                attachment_ids=attachments,
            )
            # Explicitly selected targets are the allowlist for document mapping.
            targets, selected_document_ids_by_note = await self._update_targets_from_attachments(
                session,
                user=user,
                workspace=workspace,
                prompt=prompt,
                attachment_ids=attachments,
                selected_target_ids=targets or None,
            )
            if progress:
                await progress("Matching supporting content", None, None)
            if not targets:
                raise AssistantError(
                    "No selected notes matched the update sources."
                    if note_ids
                    else "No matching notes were found for this update."
                )
        else:
            if self.retrieval_service is None:
                raise AssistantUnavailableError(
                    "Update target retrieval is unavailable on this server."
                )
            chunks = await self.retrieval_service.retrieve_workspace(
                session,
                workspace_id=workspace.id,
                prompt=prompt,
                limit=None,
                min_score=0.75,
                viewer_user_id=user.id,
                note_only=True,
            )
            matched_targets = list(
                dict.fromkeys(chunk.note_id for chunk in chunks if chunk.note_id)
            )
            targets = (
                [note_id for note_id in matched_targets if note_id in set(note_ids)]
                if note_ids
                else matched_targets
            )
            target_chunk_ids = [
                chunk.chunk_id for chunk in chunks if chunk.note_id in set(targets)
            ]
            if not targets:
                raise AssistantError("No matching notes were found for this update.")
            self._log("Update workspace targets resolved", workspace, user, str(len(targets)))
        await self._ensure_update_inputs_current(
            session, user=user, workspace=workspace,
            note_ids=list(dict.fromkeys([*targets, *(source_note_ids or [])]))
        )
        return await self.submit_note_updates(
            session,
            user=user,
            workspace=workspace,
            prompt=prompt,
            note_ids=targets,
            source_note_ids=source_note_ids,
            attachment_ids=attachments,
            selected_chunk_ids=target_chunk_ids,
            selected_document_chunk_ids_by_note=selected_document_ids_by_note,
            progress=progress,
        )

    async def _update_targets_from_attachments(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        prompt: str,
        attachment_ids: list[str],
        selected_target_ids: list[str] | None,
    ) -> tuple[list[str], dict[str, list[str]]]:
        if self.retrieval_service is None:
            raise AssistantUnavailableError(
                "Update target retrieval is unavailable on this server."
            )
        selected_attachments = [
            await self.workspace_service.get_attachment(
                session, user=user, workspace=workspace, attachment_id=attachment_id
            )
            for attachment_id in attachment_ids
        ]
        if any(attachment.mime_type.startswith("image/") for attachment in selected_attachments):
            raise AssistantError("Images cannot be used as update sources.")
        unindexed = next(
            (
                attachment
                for attachment in selected_attachments
                if attachment.extraction_status != "indexed"
            ),
            None,
        )
        if unindexed:
            await self.workspace_service.ensure_attachment_ingestion(
                session, user=user, workspace=workspace, attachment_id=unindexed.id
            )
            raise AssistantIndexingError(
                f"{unindexed.name} is queued for indexing or already indexing. "
                "Try again after some time."
            )
        retrieval_decision = await self._update_retrieval_decision(
            session, user=user, workspace=workspace, prompt=prompt
        )
        revisions = {
            attachment.id: attachment.revision_id
            for attachment in selected_attachments
            if attachment.revision_id
        }
        document_chunks: list[RetrievedChunk] = []
        if retrieval_decision.strategy == RetrievalStrategy.BROAD_DOCUMENT:
            if self.card_context_builder is None:
                raise AssistantUnavailableError(
                    "Broad-document update retrieval is unavailable on this server."
                )
            card_context = await self.card_context_builder.build_broad_document_context(
                session,
                workspace_id=workspace.id,
                attachment_revisions=revisions,
                instruction=prompt,
                query_vector=self.retrieval_service.encode_query(prompt),
                topics=list(retrieval_decision.topics if retrieval_decision else ()),
            )
            selected_card_ids = {
                chunk.id for chunk, *_ in (card_context.chunks if card_context else ())
            }
            if selected_card_ids:
                current_chunks = await self.retrieval_service.retrieve(
                    session,
                    workspace_id=workspace.id,
                    prompt=prompt,
                    revisions_by_note_id={},
                    revisions_by_attachment_id=revisions,
                    limit=None,
                )
                document_chunks = [
                    chunk for chunk in current_chunks if chunk.chunk_id in selected_card_ids
                ]
                RetrievalStrategyRouter.log_candidate_count(
                    workspace_id=workspace.id,
                    actor_email=user.email,
                    strategy=RetrievalStrategy.BROAD_DOCUMENT,
                    candidate_count=len(document_chunks),
                )
            if not document_chunks:
                return [], {}
        else:
            document_chunks = await self.retrieval_service.retrieve(
                session,
                workspace_id=workspace.id,
                prompt=prompt,
                revisions_by_note_id={},
                revisions_by_attachment_id=revisions,
                limit=None,
                min_score=0.75,
            )
            if not document_chunks:
                document_chunks = [
                    chunk
                    for chunk in await self.retrieval_service.retrieve(
                        session,
                        workspace_id=workspace.id,
                        prompt=prompt,
                        revisions_by_note_id={},
                        revisions_by_attachment_id=revisions,
                        limit=None,
                    )
                    if chunk.card_importance in {"core", "supporting"}
                ]
                self._log(
                    "Update document fallback selected", workspace, user, str(len(document_chunks))
                )
        if not document_chunks:
            return [], {}

        selected_target_id_set = set(selected_target_ids or ())
        note_chunks_by_id: dict[str, RetrievedChunk] = {}
        for document_chunk in document_chunks:
            candidates = await self.retrieval_service.retrieve_workspace(
                session,
                workspace_id=workspace.id,
                prompt=document_chunk.text,
                limit=None,
                min_score=0.70,
                viewer_user_id=user.id,
                note_only=True,
            )
            for candidate in candidates:
                if candidate.note_id and (
                    not selected_target_id_set or candidate.note_id in selected_target_id_set
                ):
                    note_chunks_by_id.setdefault(candidate.chunk_id, candidate)
        mappings = map_update_chunks(document_chunks, list(note_chunks_by_id.values()))
        document_ids_by_note: dict[str, list[str]] = {}
        for mapping in mappings:
            if mapping.note_chunk.note_id:
                note_chunk_ids = document_ids_by_note.setdefault(mapping.note_chunk.note_id, [])
                if mapping.document_chunk.chunk_id not in note_chunk_ids:
                    note_chunk_ids.append(mapping.document_chunk.chunk_id)
        mapped_ids = list(document_ids_by_note)
        if (
            retrieval_decision.strategy == RetrievalStrategy.BROAD_DOCUMENT
            and selected_target_ids
        ):
            # Explicit target selection is authoritative even when no document
            # chunk maps to an existing section; _sources can then propose an Add.
            mapped_ids = list(dict.fromkeys(selected_target_ids))
        authorized_ids: list[str] = []
        for note_id in mapped_ids:
            try:
                await self.workspace_service.get_note(
                    session, user=user, workspace=workspace, note_id=note_id
                )
            except WorkspaceItemNotFoundError:
                continue
            authorized_ids.append(note_id)
            if len(authorized_ids) == 10:
                break
        if retrieval_decision.strategy == RetrievalStrategy.BROAD_DOCUMENT:
            all_selected_document_ids = list(
                dict.fromkeys(chunk.chunk_id for chunk in document_chunks)
            )
            document_ids_by_note = {
                note_id: all_selected_document_ids for note_id in authorized_ids
            }
        else:
            document_ids_by_note = {
                note_id: document_ids_by_note[note_id] for note_id in authorized_ids
            }
        self._log("Update document targets mapped", workspace, user, str(len(authorized_ids)))
        return authorized_ids, document_ids_by_note

    async def _ensure_update_inputs_current(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_ids: list[str] | None = None,
        attachment_ids: list[str] | None = None,
    ) -> None:
        pending: list[str] = []
        for attachment_id in dict.fromkeys(attachment_ids or []):
            item = await self.workspace_service.ensure_attachment_ingestion(
                session, user=user, workspace=workspace, attachment_id=attachment_id
            )
            if item.extraction_status != "indexed":
                pending.append(item.name)
        for note_id in dict.fromkeys(note_ids or []):
            item = await self.workspace_service.ensure_note_ingestion(
                session, user=user, workspace=workspace, note_id=note_id
            )
            if item.extraction_status != "indexed":
                pending.append(item.name)
        if pending:
            await session.commit()
            names = ", ".join(pending[:3])
            more = f" and {len(pending) - 3} more" if len(pending) > 3 else ""
            raise AssistantIndexingError(
                f"{names}{more} are queued for indexing or already indexing. "
                "Try again after some time."
            )

    async def extract_update_context(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        prompt: str,
        additional_sources: list[GroundingSource] | None = None,
    ) -> UpdateTargetContext:
        """Extract actionable update content independently for every selected item."""
        sources = list(additional_sources or [])
        if not sources:
            raise ValueError("add_to_notes_selected_content_required")
        fragment_sources = self._fragment_update_extraction_sources(sources)
        keys: dict[str, str] = {}
        if self.credential_service is not None:
            for provider_name in (
                "groq",
                GEMINI_PROVIDER,
                NVIDIA_NIM_PROVIDER,
                OPENROUTER_PROVIDER,
            ):
                value = await self.credential_service.provider_key(
                    session, user=user, provider=provider_name
                )
                if value:
                    keys[provider_name] = value
        api_key = keys.get("groq")
        base_instructions: list[str] = []
        completion_tokens_for_sources = self._update_extraction_completion_tokens
        batches = self._source_batches(
            self.provider,
            fragment_sources,
            prompt=prompt,
            instructions=base_instructions,
            conversation_context=[],
            completion_tokens_for_sources=completion_tokens_for_sources,
            completion_tokens_required_for_sources=self._update_extraction_desired_tokens,
            route=AssistantRoute.EXTRACT_UPDATE_TARGETS,
        )
        from ai_notes.services.assistant_outputs import UpdateTargetExtractionOutput

        extracted_batches = []
        extraction_operation_id = f"mcp_add_to_notes_update_extraction:{uuid4().hex}"

        async def extract_batch(
            batch: list[GroundingSource],
            *,
            instructions: list[str],
            completion_tokens: int,
        ) -> UpdateTargetExtractionOutput:
            provider_kwargs: dict[str, object] = {}
            if isinstance(self.provider, BestFitGenerativeAiProvider):
                provider_kwargs["log_context"] = {
                    "household_id": workspace.id,
                    "actor_email": user.email.strip().casefold(),
                    "operation_id": extraction_operation_id,
                }
            result = await self.provider.generate(
                prompt=prompt,
                route=AssistantRoute.EXTRACT_UPDATE_TARGETS,
                sources=batch,
                instructions=instructions,
                safety_identifier=hashlib.sha256(user.id.encode()).hexdigest(),
                api_key=api_key,
                api_keys=keys,
                conversation_context=[],
                max_completion_tokens=completion_tokens,
                **provider_kwargs,
            )
            try:
                extracted = UpdateTargetExtractionOutput.model_validate_json(result.answer or "{}")
            except Exception as error:
                raise GenerativeAiError("Update target extraction returned invalid output.") from error
            expected_refs = [source.ref for source in batch]
            returned_refs = [item.item_ref for item in extracted.items]
            if len(returned_refs) != len(expected_refs) or set(returned_refs) != set(expected_refs):
                raise GenerativeAiError("Update item extraction returned mismatched item references.")
            return extracted

        for batch in batches:
            completion_tokens = completion_tokens_for_sources(batch)
            # English prose averages about four characters per token; this is a
            # guidance limit, while the provider enforces the completion-token cap.
            character_budget = completion_tokens * 4
            instructions = [
                *base_instructions,
                f"Keep this batch's approximate total output within {character_budget} characters "
                f"(about {completion_tokens} output tokens at 4 characters per token).",
            ]
            try:
                extracted = await extract_batch(
                    batch,
                    instructions=instructions,
                    completion_tokens=completion_tokens,
                )
            except GenerativeAiError as error:
                if len(batch) == 1 or "mismatched item references" not in str(error):
                    raise
                self._log("Retry update extraction individually", workspace, user, str(len(batch)))
                for source in batch:
                    item_completion_tokens = completion_tokens_for_sources([source])
                    item_character_budget = item_completion_tokens * 4
                    item_instructions = [
                        *base_instructions,
                        f"Keep this batch's approximate total output within {item_character_budget} characters "
                        f"(about {item_completion_tokens} output tokens at 4 characters per token).",
                    ]
                    extracted_batches.append(
                        await extract_batch(
                            [source],
                            instructions=item_instructions,
                            completion_tokens=item_completion_tokens,
                        )
                    )
                continue
            extracted_batches.append(extracted)

        items_by_ref = {
            item.item_ref: item
            for value in extracted_batches
            for item in value.items
        }
        expected_fragment_refs = [source.ref for source in fragment_sources]
        if len(items_by_ref) != len(expected_fragment_refs) or set(items_by_ref) != set(expected_fragment_refs):
            raise GenerativeAiError("Update item extraction returned mismatched item references.")
        item_contents_list: list[tuple[str, str, tuple[str, ...]]] = []
        fragments_by_original: dict[str, list[GroundingSource]] = {
            source.ref: [] for source in sources
        }
        for fragment in fragment_sources:
            original = next(
                (
                    source.ref
                    for source in sources
                    if fragment.ref == source.ref
                    or fragment.ref.startswith(f"{source.ref}::fragment-")
                ),
                None,
            )
            if original is None:
                raise GenerativeAiError("Update item extraction returned mismatched item references.")
            fragments_by_original[original].append(fragment)
        for source in sources:
            ref = source.ref
            names_by_normalized: dict[str, str] = {}
            cleaned_parts: list[str] = []
            for fragment in fragments_by_original.get(ref, []):
                item = items_by_ref[fragment.ref]
                if item.content.strip():
                    cleaned_parts.append(item.content.strip())
                for raw_name in item.destination_note_names:
                    name = raw_name.strip()
                    if not name:
                        raise GenerativeAiError("Update extraction returned an empty destination name.")
                    names_by_normalized.setdefault(" ".join(name.casefold().split()), name)
            item_contents_list.append(
                (ref, "\n\n".join(cleaned_parts), tuple(names_by_normalized.values()))
            )
        item_contents = tuple(item_contents_list)
        self._log("Update item content extracted", workspace, user, str(len(item_contents)))
        return UpdateTargetContext(item_contents=item_contents)

    async def route_unmapped_update_chunks(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        prompt: str,
        chunks: list[tuple[str, str]],
        allowed_notes: list[tuple[str, str]],
    ) -> dict[str, str]:
        """Route cleaned unmapped chunks only to General or notes already mapped."""
        if not chunks:
            return {}
        from ai_notes.services.assistant_outputs import UnmappedUpdateRoutingOutput

        general_id = "General"
        allowed_ids = {general_id, *(note_id for note_id, _ in allowed_notes)}
        sources = [
            GroundingSource(
                ref=chunk_ref,
                note_id=None,
                attachment_id=None,
                drive_file_id="mcp-cleaned-update-content",
                name="Cleaned MCP update content",
                revision_id=None,
                source_type="mcp_cleaned_update_chunk",
                content=content,
            )
            for chunk_ref, content in chunks
        ]
        allowed_destinations = [
            {"destination_id": general_id, "name": "General"},
            *(
                {"destination_id": note_id, "name": name}
                for note_id, name in allowed_notes
            ),
        ]
        keys: dict[str, str] = {}
        if self.credential_service is not None:
            for provider_name in (
                "groq",
                GEMINI_PROVIDER,
                NVIDIA_NIM_PROVIDER,
                OPENROUTER_PROVIDER,
            ):
                value = await self.credential_service.provider_key(
                    session, user=user, provider=provider_name
                )
                if value:
                    keys[provider_name] = value
        route_prompt = (
            "Route each cleaned update chunk to exactly one allowed destination. "
            "Use General when no mapped note is suitable.\n\n"
            f"USER INSTRUCTION:\n{prompt}"
        )
        route_instructions = [
            f"The complete destination allowlist is: {json.dumps(allowed_destinations)}. "
            "Use only these destination_id values. Return every supplied chunk_ref once."
        ]
        batches = self._source_batches(
            self.provider,
            sources,
            prompt=route_prompt,
            instructions=route_instructions,
            conversation_context=[],
        )
        assignments: dict[str, str] = {}
        for batch in batches:
            completion_tokens = min(
                16_384,
                max(1, len(batch)) * self.extracted_update_reserved_completion_tokens,
            )
            result = await self.provider.generate(
                prompt=route_prompt,
                route=AssistantRoute.ROUTE_UNMAPPED_UPDATE_CHUNKS,
                sources=batch,
                instructions=route_instructions,
                safety_identifier=hashlib.sha256(user.id.encode()).hexdigest(),
                api_key=keys.get("groq"),
                api_keys=keys,
                conversation_context=[],
                max_completion_tokens=completion_tokens,
            )
            try:
                routed = UnmappedUpdateRoutingOutput.model_validate_json(result.answer or "{}")
            except Exception as error:
                raise GenerativeAiError("Unmapped update routing returned invalid output.") from error
            expected_refs = {source.ref for source in batch}
            returned_refs = [item.chunk_ref for item in routed.assignments]
            if len(returned_refs) != len(expected_refs) or set(returned_refs) != expected_refs:
                raise GenerativeAiError(
                    "Unmapped update routing returned mismatched chunk references."
                )
            if any(item.destination_id not in allowed_ids for item in routed.assignments):
                raise GenerativeAiError(
                    "Unmapped update routing returned a disallowed destination."
                )
            assignments.update(
                {item.chunk_ref: item.destination_id for item in routed.assignments}
            )
        if set(assignments) != {chunk_ref for chunk_ref, _ in chunks}:
            raise GenerativeAiError("Unmapped update routing omitted chunk references.")
        self._log("Unmapped chunks routed safely", workspace, user, str(len(assignments)))
        return assignments

    async def submit_named_create(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        prompt: str,
        name: str,
        additional_sources: list[GroundingSource] | None = None,
        defer_conversation_persistence: bool = False,
    ) -> AssistantReply:
        """Create a pending, title-pinned note proposal for an explicitly named destination."""
        exact_name = name.strip()
        if not exact_name:
            raise ValueError("add_to_notes_target_not_found")
        return await self.submit(
            session,
            user=user,
            workspace=workspace,
            prompt=(
                f"Create a note with the exact name {exact_name!r} from the supplied update content. "
                "Preserve all supported details.\n\n" + prompt
            ),
            note_ids=[],
            source_note_ids=[],
            grounding_scope="selected",
            explicit_route=AssistantRoute.CREATE_NOTE.value,
            additional_sources=additional_sources,
            expected_create_name=exact_name,
            defer_conversation_persistence=defer_conversation_persistence,
        )

    async def submit_general_update(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        prompt: str,
        additional_sources: list[GroundingSource] | None = None,
        defer_conversation_persistence: bool = False,
    ) -> list[AssistantReply]:
        """Update the shared General note or propose creating it when absent."""
        notes = await self.workspace_service.list_notes(session, user=user, workspace=workspace)
        general = next((note for note in notes if note.name.casefold() == "general"), None)
        if general is not None:
            return await self.submit_note_updates(
                session,
                user=user,
                workspace=workspace,
                prompt=prompt,
                note_ids=[general.id],
                additional_sources=additional_sources,
                defer_conversation_persistence=defer_conversation_persistence,
            )
        result = await self.submit(
            session,
            user=user,
            workspace=workspace,
            prompt=(
                "Create the shared note named General from the supplied update content. "
                "Use the exact title General and preserve all supported details.\n\n" + prompt
            ),
            note_ids=[],
            source_note_ids=[],
            grounding_scope="selected",
            explicit_route=AssistantRoute.CREATE_NOTE.value,
            defer_conversation_persistence=defer_conversation_persistence,
            additional_sources=additional_sources,
        )
        return [result]

    async def list_approvals(
        self, session: AsyncSession, *, user: User, workspace: Workspace
    ) -> list[ApprovalRequest]:
        expired_count = await reject_expired_pending_approvals(
            session,
            workspace_id=workspace.id,
            actor_user_id=user.id,
        )
        if expired_count:
            await session.commit()
            self._log_expired_mcp_proposals(workspace, user, expired_count)
        return list(
            await session.scalars(
                select(ApprovalRequest)
                .where(
                    ApprovalRequest.workspace_id == workspace.id,
                    ApprovalRequest.status == "pending",
                )
                .order_by(ApprovalRequest.created_at.desc())
            )
        )

    async def recover_interrupted_approvals(
        self, session: AsyncSession, *, user: User, workspace: Workspace
    ) -> int:
        stale_before = datetime.now(UTC) - timedelta(minutes=1)
        approvals = list(
            await session.scalars(
                select(ApprovalRequest).where(
                    ApprovalRequest.workspace_id == workspace.id,
                    ApprovalRequest.status == "executing",
                    (
                        ApprovalRequest.execution_id.is_(None)
                        | ApprovalRequest.execution_id.in_(
                            select(ApprovalExecution.id).where(
                                ApprovalExecution.updated_at < stale_before
                            )
                        )
                    ),
                )
            )
        )
        if not approvals:
            return 0
        execution_ids = {approval.execution_id for approval in approvals if approval.execution_id}
        executions = [
            execution
            for execution_id in execution_ids
            if (execution := await session.get(ApprovalExecution, execution_id)) is not None
        ]
        for approval in approvals:
            approval.status = "recovery_required"
        for execution in executions:
            execution.status = "recovery_required"
            execution.error_code = execution.error_code or "api_restart_interrupted"
            execution.updated_at = datetime.now(UTC)
        await session.commit()
        self._log("Interrupted approvals recovered", workspace, user, str(len(approvals)))
        return len(approvals)

    async def dismiss_interrupted_approval(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        approval_id: str,
    ) -> ApprovalRequest:
        approval = await session.scalar(
            select(ApprovalRequest).where(
                ApprovalRequest.id == approval_id,
                ApprovalRequest.workspace_id == workspace.id,
            )
        )
        if approval is None:
            raise AssistantNotFoundError("Approval request not found.")
        if approval.status != "recovery_required":
            raise AssistantConflictError("Approval does not require recovery.")
        approval.status = "rejected"
        approval.decided_by_user_id = user.id
        approval.decided_at = datetime.now(UTC)
        await session.commit()
        self._log("Interrupted approval dismissed", workspace, user, approval.id)
        return approval

    async def retry_interrupted_approval(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        approval_id: str,
    ) -> list[ApprovalRequest]:
        """Reconcile Drive before reusing the durable approval execution identity."""
        approval = await session.scalar(
            select(ApprovalRequest).where(
                ApprovalRequest.id == approval_id,
                ApprovalRequest.workspace_id == workspace.id,
            )
        )
        if approval is None or approval.execution_id is None:
            raise AssistantConflictError("This interrupted approval cannot be safely retried.")
        execution = await session.get(ApprovalExecution, approval.execution_id)
        if execution is None or execution.status != "recovery_required":
            raise AssistantConflictError("This approval is no longer awaiting recovery.")
        reviewed_ids = list(execution.reviewed_approval_ids)
        selected_ids = list(execution.selected_approval_ids)
        approvals = list(
            await session.scalars(
                select(ApprovalRequest).where(
                    ApprovalRequest.workspace_id == workspace.id,
                    ApprovalRequest.id.in_(reviewed_ids),
                )
            )
        )
        by_id = {value.id: value for value in approvals}
        if len(by_id) != len(reviewed_ids):
            raise AssistantNotFoundError("Approval execution group not found.")
        ordered = [by_id[value] for value in reviewed_ids]
        token, _ = await self.workspace_service._drive_context(session, user, workspace)
        retryable = False
        if approval.operation == "create_note":
            marker = await self.workspace_service.drive.find_operation_item(token, execution.id)
            if marker is not None:
                retryable = True
            else:
                raise AssistantConflictError(
                    "Drive could not confirm the create did not run; submit a fresh proposal."
                )
        else:
            current = await self.workspace_service.get_note(
                session, user=user, workspace=workspace, note_id=approval.target_id
            )
            item = await self.workspace_service.drive.get_item(token, current.drive_file_id)
            if item.app_properties and item.app_properties.get("ai_notes_operation_id") == execution.id:
                selected = [by_id[value] for value in selected_ids]
                proposals = [
                    self._validated_stored_proposal(value.edited_proposal or value.proposal)
                    for value in selected
                ]
                desired_content: str | None = None
                if all(proposal.patches for proposal in proposals):
                    before = proposals[0].get("before")
                    if isinstance(before, dict) and isinstance(before.get("content"), str):
                        patches = [patch for proposal in proposals for patch in proposal.patches]
                        desired_content = self._apply_section_patches(before["content"], patches)
                elif len(proposals) == 1 and proposals[0].content is not None:
                    desired_content = proposals[0].content
                if desired_content is not None and (current.content or "").rstrip() == desired_content.rstrip():
                    for value in ordered:
                        value.status = "executed" if value.id in selected_ids else "rejected"
                    execution.status = "completed"
                    execution.completed_at = datetime.now(UTC)
                    await session.commit()
                    self._log("Approval execution reconciled safely", workspace, user, execution.id)
                    return ordered
                raise AssistantConflictError(
                    "Drive contains this operation marker but the intended post-state is not confirmed."
                )
            retryable = all(
                value.expected_drive_revision_id == current.revision_id for value in ordered
            )
            if not retryable:
                raise AssistantConflictError(
                    "The note changed while this approval was interrupted; submit a fresh proposal."
                )
        if not retryable:
            raise AssistantConflictError("Drive state is not safe to retry.")
        for value in ordered:
            value.status = "pending"
            value.decided_by_user_id = None
            value.decided_at = None
        execution.status = "retryable"
        execution.updated_at = datetime.now(UTC)
        await session.commit()
        return await self.decide_approval_group(
            session,
            user=user,
            workspace=workspace,
            reviewed_approval_ids=reviewed_ids,
            selected_approval_ids=selected_ids,
        )

    async def decide_approval(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        approval_id: str,
        approve: bool,
    ) -> ApprovalRequest:
        """Compatibility adapter for legacy internal callers.

        Public clients use ``decide_approval_group``. Keeping this narrow adapter avoids breaking
        persisted MCP sessions and older service integrations while removing the single-decision
        HTTP route.
        """
        if not approve:
            expired_count = await reject_expired_pending_approvals(
                session,
                workspace_id=workspace.id,
                approval_ids=[approval_id],
                actor_user_id=user.id,
            )
            if expired_count:
                await session.commit()
                self._log_expired_mcp_proposals(workspace, user, expired_count)
                raise AssistantConflictError("Approval request has expired.")
            approval = await session.scalar(
                select(ApprovalRequest).where(
                    ApprovalRequest.id == approval_id,
                    ApprovalRequest.workspace_id == workspace.id,
                )
            )
            if approval is None:
                raise AssistantNotFoundError("Approval request not found.")
            if approval.status != "pending":
                raise AssistantConflictError("Approval request has already been decided.")
            approval.status = "rejected"
            approval.decided_by_user_id = user.id
            approval.decided_at = datetime.now(UTC)
            await self._clear_pending_approval_transcripts(session, [approval])
            await session.commit()
            self._log("Legacy single approval rejected", workspace, user, approval.id)
            return approval
        values = await self.decide_approval_group(
            session,
            user=user,
            workspace=workspace,
            reviewed_approval_ids=[approval_id],
            selected_approval_ids=[approval_id],
            require_complete_update_group=False,
        )
        return values[0]

    async def edit_approval_proposal(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        approval_id: str,
        content: str | None = None,
        name: str | None = None,
        section: str | None = None,
    ) -> ApprovalRequest:
        """Save only operation-specific, user-editable proposal fields."""
        expired_count = await reject_expired_pending_approvals(
            session,
            workspace_id=workspace.id,
            approval_ids=[approval_id],
            actor_user_id=user.id,
        )
        if expired_count:
            await session.commit()
            self._log_expired_mcp_proposals(workspace, user, expired_count)
            raise AssistantConflictError("Approval request has expired.")
        approval = await session.scalar(
            select(ApprovalRequest).where(
                ApprovalRequest.id == approval_id,
                ApprovalRequest.workspace_id == workspace.id,
            )
        )
        if approval is None:
            raise AssistantNotFoundError("Approval request not found.")
        if approval.status != "pending":
            raise AssistantConflictError("Only pending proposals can be edited.")
        stored = dict(approval.edited_proposal or approval.proposal)
        operation = stored.get("operation")
        if operation == "update_note":
            if name is not None:
                raise AssistantError("Update proposals accept content only.")
            patches = stored.get("patches")
            if (
                not isinstance(patches, list)
                or len(patches) != 1
                or not isinstance(patches[0], dict)
                or patches[0].get("operation") not in {"add", "replace"}
            ):
                raise AssistantError("Only one add or replace section can be edited.")
            if content is None or not content.strip():
                raise AssistantError("Edited proposal content is required.")
            patch = dict(patches[0])
            if section is not None:
                if patch.get("operation") != "add":
                    raise AssistantError("Only add proposals accept a section selection.")
                normalized_section = section.strip().lstrip("#").strip()
                if not normalized_section or len(normalized_section) > 500 or "\n" in normalized_section or "\r" in normalized_section:
                    raise AssistantError("Section heading must contain 1 to 500 characters on one line.")
                patch["section"] = normalized_section
            patch["content"] = content
            stored["patches"] = [patch]
        elif operation == "create_note":
            if section is not None:
                raise AssistantError("Create proposals do not accept a section selection.")
            if content is None or name is None:
                raise AssistantError("Create proposals require name and content.")
            if not content.strip() or not name.strip():
                raise AssistantError("Edited note name and content are required.")
            stored["content"] = content
            stored["name"] = name.strip()
        else:
            raise AssistantError("This proposal type cannot be edited.")
        self._validated_stored_proposal(stored)
        approval.edited_proposal = stored
        approval.edited_at = datetime.now(UTC)
        approval.edited_by_user_id = user.id
        await session.commit()
        self._log("Assistant proposal edit saved", workspace, user, approval.id)
        return approval

    async def decide_approval_group(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        reviewed_approval_ids: list[str],
        selected_approval_ids: list[str],
        require_complete_update_group: bool = True,
    ) -> list[ApprovalRequest]:
        """Apply selected proposals and reject reviewed unchecked proposals as one decision."""
        if not reviewed_approval_ids:
            raise AssistantError("At least one proposal must be reviewed.")
        if len(set(reviewed_approval_ids)) != len(reviewed_approval_ids):
            raise AssistantError("Reviewed proposals must be unique.")
        if len(set(selected_approval_ids)) != len(selected_approval_ids):
            raise AssistantError("Selected proposals must be unique.")
        reviewed_set = set(reviewed_approval_ids)
        selected_set = set(selected_approval_ids)
        if not selected_set <= reviewed_set:
            raise AssistantError("Selected proposals must be part of the reviewed group.")
        expired_count = await reject_expired_pending_approvals(
            session,
            workspace_id=workspace.id,
            approval_ids=reviewed_approval_ids,
            actor_user_id=user.id,
        )
        if expired_count:
            await session.commit()
            self._log_expired_mcp_proposals(workspace, user, expired_count)
            raise AssistantConflictError("Approval request has expired.")
        approvals = list(
            await session.scalars(
                select(ApprovalRequest).where(
                    ApprovalRequest.workspace_id == workspace.id,
                    ApprovalRequest.id.in_(reviewed_approval_ids),
                )
            )
        )
        if len(approvals) != len(reviewed_approval_ids):
            raise AssistantNotFoundError("Approval request not found.")
        if any(approval.status != "pending" for approval in approvals):
            raise AssistantConflictError("Approval request has already been decided.")
        by_id = {approval.id: approval for approval in approvals}
        ordered = [by_id[approval_id] for approval_id in reviewed_approval_ids]
        selected = [approval for approval in ordered if approval.id in selected_set]
        unchecked = [approval for approval in ordered if approval.id not in selected_set]
        operations = {approval.operation for approval in ordered}
        legacy_single = len(ordered) == 1 and len(selected) == 1
        if operations == {"create_note"}:
            if len(ordered) != 1 or len(selected) > 1:
                raise AssistantError("A create proposal must be reviewed by itself.")
        elif operations != {"update_note"} and not legacy_single:
            raise AssistantError("A group must contain update proposals or one create proposal.")
        else:
            target_ids = {approval.target_id for approval in ordered}
            if len(target_ids) != 1 or any(approval.target_type != "note" for approval in ordered):
                raise AssistantError("A group must contain proposals for one note.")
            # The client must decide every pending section proposal for this note.  Checking
            # only submitted IDs would allow a stale or malicious client to leave an
            # undisplayed proposal pending after confirming its group decision.
            pending_for_note = set(
                await session.scalars(
                    select(ApprovalRequest.id).where(
                        ApprovalRequest.workspace_id == workspace.id,
                        ApprovalRequest.operation == "update_note",
                        ApprovalRequest.target_type == "note",
                        ApprovalRequest.target_id == ordered[0].target_id,
                        ApprovalRequest.status == "pending",
                    )
                )
            )
            if require_complete_update_group and reviewed_set != pending_for_note:
                raise AssistantConflictError(
                    "The proposal group changed. Refresh it before confirming."
                )

        if operations == {"create_note"} and selected:
            stored_proposal = selected[0].edited_proposal or selected[0].proposal
            raw_name = stored_proposal.get("name")
            if isinstance(raw_name, str):
                try:
                    WorkspaceService.validate_note_name(raw_name)
                except WorkspaceContentError as error:
                    raise AssistantError(str(error)) from error

        request_hash = hashlib.sha256(
            json.dumps(
                {"reviewed": reviewed_approval_ids, "selected": selected_approval_ids},
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        existing_execution_ids = {approval.execution_id for approval in ordered}
        execution = None
        if len(existing_execution_ids) == 1 and None not in existing_execution_ids:
            execution = await session.get(ApprovalExecution, next(iter(existing_execution_ids)))
            if execution is not None and execution.status not in {"recovery_required", "retryable"}:
                execution = None
        if execution is None:
            execution = ApprovalExecution(
                workspace_id=workspace.id,
                requested_by_user_id=user.id,
                request_hash=request_hash,
                reviewed_approval_ids=reviewed_approval_ids,
                selected_approval_ids=selected_approval_ids,
                status="executing",
                target_note_id=ordered[0].target_id if ordered[0].target_type == "note" else None,
            )
            session.add(execution)
            await session.flush()
        else:
            execution.status = "executing"
            execution.error_code = None
            execution.updated_at = datetime.now(UTC)
        now = datetime.now(UTC)
        claimed = await session.execute(
            update(ApprovalRequest)
            .where(
                ApprovalRequest.id.in_(reviewed_approval_ids),
                ApprovalRequest.status == "pending",
            )
            .values(
                status="executing",
                decided_by_user_id=user.id,
                decided_at=now,
                error_code=None,
                error_message=None,
                execution_id=execution.id,
            )
        )
        if claimed.rowcount != len(reviewed_approval_ids):
            await session.rollback()
            raise AssistantConflictError("An approval is already being processed.")
        await session.commit()
        if not selected:
            # A confirmed reject-all decision is database-only. Complete it before
            # proposal validation or any workspace/Drive operation can run.
            for approval in ordered:
                approval.status = "rejected"
            await self._clear_pending_approval_transcripts(session, ordered)
            execution.status = "completed"
            execution.completed_at = datetime.now(UTC)
            await session.commit()
            self._log("Proposal group rejection completed", workspace, user, ordered[0].id)
            return ordered
        try:
            proposals = [
                self._validated_stored_proposal(approval.edited_proposal or approval.proposal)
                for approval in selected
            ]

            async def execute_single(
                approval: ApprovalRequest, proposal: GeneratedProposal
            ) -> None:
                source = approval.edited_proposal or approval.proposal
                if approval.expected_drive_revision_id:
                    current = await self.workspace_service.get_note(
                        session, user=user, workspace=workspace, note_id=approval.target_id
                    )
                    if current.revision_id != approval.expected_drive_revision_id:
                        raise AssistantConflictError(
                            "The target note changed after this proposal was created."
                        )
                written_note_id = await self._execute(
                    session,
                    user=user,
                    workspace=workspace,
                    proposal=proposal,
                    expected_revision_id=approval.expected_drive_revision_id,
                    create_knowledge_scope=(
                        source.get("knowledge_scope")
                        if source.get("knowledge_scope") in {"personal", "global"}
                        else None
                    ),
                    operation_id=execution.id,
                )
                await self._link_approval_conversation(
                    session,
                    user=user,
                    workspace=workspace,
                    approval=approval,
                    note_id=written_note_id or proposal.target_id,
                )

            section_only = all(
                proposal.patches
                and proposal.content is None
                and proposal.name is None
                for proposal in proposals
            )
            if operations == {"update_note"} and (section_only or not legacy_single):
                if not section_only:
                    raise AssistantError("Update groups must contain section-only patches.")
                sections = [
                    patch.section.casefold()
                    for proposal in proposals
                    for patch in proposal.patches
                ]
                if len(sections) != len(set(sections)):
                    raise AssistantConflictError(
                        "Selected proposals contain overlapping sections."
                    )
                current = await self.workspace_service.get_note(
                    session, user=user, workspace=workspace, note_id=selected[0].target_id
                )
                rebased: list[GeneratedProposal] = []
                for approval, proposal in zip(selected, proposals, strict=True):
                    if approval.expected_drive_revision_id != current.revision_id:
                        self._validate_stale_section_patch_proposal(
                            proposal=proposal,
                            stored_proposal=approval.edited_proposal or approval.proposal,
                            current_content=current.content,
                        )
                    rebased.append(proposal)
                patches = tuple(patch for proposal in rebased for patch in proposal.patches)
                await self.workspace_service.update_note(
                    session,
                    user=user,
                    workspace=workspace,
                    note_id=selected[0].target_id,
                    content=self._apply_section_patches(current.content or "", patches),
                    expected_revision_id=current.revision_id,
                    section_sources=self._section_sources_after_patches(
                        current.section_sources,
                        patches,
                    ),
                )
                for approval in selected:
                    await self._link_approval_conversation(
                        session, user=user, workspace=workspace, approval=approval,
                        note_id=selected[0].target_id
                    )
            else:
                await execute_single(selected[0], proposals[0])
        except AssistantConflictError:
            execution.status = "conflict"
            execution.completed_at = datetime.now(UTC)
            for approval in ordered:
                approval.status = "pending"
                approval.decided_by_user_id = None
                approval.decided_at = None
            await session.commit()
            raise
        except Exception:
            execution.status = "recovery_required"
            execution.error_code = "group_execution_uncertain"
            execution.updated_at = datetime.now(UTC)
            for approval in ordered:
                approval.status = "recovery_required"
                approval.error_code = "group_execution_uncertain"
                approval.error_message = (
                    "Could not confirm this proposal group. Do not retry automatically."
                )
            await session.commit()
            self._log("Assistant group recovery required", workspace, user, ordered[0].id)
            raise
        for approval in selected:
            approval.status = "executed"
        for approval in unchecked:
            approval.status = "rejected"
        await self._clear_pending_approval_transcripts(session, unchecked)
        execution.status = "completed"
        execution.completed_at = datetime.now(UTC)
        await session.commit()
        self._log("Selected proposal batch approved", workspace, user, ordered[0].id)
        return ordered

    async def decide_note_approvals(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        approval_ids: list[str],
        approve: bool,
    ) -> list[ApprovalRequest]:
        unique_ids = list(dict.fromkeys(approval_ids))
        if not approve:
            values = list(
                await session.scalars(
                    select(ApprovalRequest).where(
                        ApprovalRequest.workspace_id == workspace.id,
                        ApprovalRequest.id.in_(unique_ids),
                    )
                )
            )
            for approval in values:
                if approval.status != "pending":
                    raise AssistantConflictError("Approval request has already been decided.")
                approval.status = "rejected"
                approval.decided_by_user_id = user.id
                approval.decided_at = datetime.now(UTC)
            await self._clear_pending_approval_transcripts(session, values)
            await session.commit()
            return values
        return await self.decide_approval_group(
            session,
            user=user,
            workspace=workspace,
            reviewed_approval_ids=unique_ids,
            selected_approval_ids=unique_ids,
            require_complete_update_group=False,
        )

    async def _clear_pending_approval_transcripts(
        self, session: AsyncSession, approvals: list[ApprovalRequest]
    ) -> None:
        """Clear rejected staged text only when linked-conversation cleanup cannot reach it."""
        for approval in approvals:
            if not approval.ai_run_id:
                continue
            conversation_id = await session.scalar(
                select(AiRun.conversation_id).where(AiRun.id == approval.ai_run_id)
            )
            if not conversation_id:
                continue
            conversation = await session.get(AiConversation, conversation_id)
            if conversation is None or not conversation.pending_transcript:
                continue
            linked = await session.scalar(
                select(NoteConversationLink.id)
                .where(NoteConversationLink.conversation_id == conversation_id)
                .limit(1)
            )
            if linked is None or approval.id not in conversation.pending_transcript:
                continue
            pending = dict(conversation.pending_transcript)
            pending.pop(approval.id, None)
            conversation.pending_transcript = pending or None

    @staticmethod
    def _unverified_general_web_citation(value: GeneratedCitation) -> Citation:
        """Accept a bounded external citation without treating it as verified evidence."""
        url = value.url.strip() if value.url else ""
        parsed = urlsplit(url)
        if (
            not value.source_ref.startswith("web-")
            or parsed.scheme != "https"
            or not parsed.netloc
            or parsed.username
            or parsed.password
        ):
            raise GenerativeAiError("General answers may cite only valid HTTPS web citations.")
        name = value.name.strip() if value.name else parsed.netloc
        return Citation(
            source_ref=value.source_ref,
            note_id=None,
            attachment_id=None,
            source_type="web",
            drive_file_id=None,
            name=name,
            revision_id=None,
            url=url,
            verification="unverified",
        )

    @staticmethod
    def _citation_document_key(citation: Citation) -> str:
        """Return the stable document identity used by response citations."""
        if citation.source_type == "web" and citation.url:
            parsed = urlsplit(citation.url)
            hostname = (parsed.hostname or "").casefold()
            try:
                port = parsed.port
            except ValueError:
                return f"web:{parsed._replace(fragment='').geturl()}"
            if port in {80, 443}:
                port = None
            netloc = hostname if port is None else f"{hostname}:{port}"
            normalized_url = urlunsplit(
                (parsed.scheme.casefold(), netloc, parsed.path, parsed.query, "")
            )
            return f"web:{normalized_url}"
        if citation.drive_file_id:
            return f"drive:{citation.drive_file_id}"
        if citation.note_id:
            return f"note:{citation.note_id}"
        if citation.attachment_id:
            return f"attachment:{citation.attachment_id}"
        return f"ref:{citation.source_ref}"

    @classmethod
    def _deduplicate_citations(cls, citations: list[Citation]) -> list[Citation]:
        """Keep the first validated citation for each displayed document."""
        seen_documents: set[str] = set()
        deduplicated: list[Citation] = []
        for citation in citations:
            key = cls._citation_document_key(citation)
            if key in seen_documents:
                continue
            seen_documents.add(key)
            deduplicated.append(citation)
        return deduplicated

    async def _persist_result(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        conversation: AiConversation,
        run: AiRun,
        prompt: str,
        route: AssistantRoute,
        sources: list[GroundingSource],
        generated: GeneratedResult,
        response_mode: str = "notes",
        retrieval_strategy: RetrievalStrategy | None = None,
        allow_no_change: bool = False,
        create_knowledge_scope: str | None = None,
        expected_create_name: str | None = None,
        defer_conversation_persistence: bool = False,
    ) -> AssistantReply:
        run.status = "completed"
        run.completed_at = datetime.now(UTC)
        run.result_metadata = dict(generated.metadata)
        selected_model = generated.metadata.get("model")
        if isinstance(selected_model, str):
            run.model = selected_model
        selected_provider = generated.metadata.get("selected_provider")
        if isinstance(selected_provider, str):
            run.provider = selected_provider
        source_by_ref = {source.ref: source for source in sources}

        if route in READ_ROUTES:
            if generated.kind != "answer" or not generated.answer:
                raise GenerativeAiError("Groq did not return the requested answer.")
            citations: list[Citation] = []
            seen: set[str] = set()
            for value in generated.citations:
                source = source_by_ref.get(value.source_ref)
                if source is None:
                    if route != AssistantRoute.GENERAL_ANSWER:
                        raise GenerativeAiError("Groq cited an unknown source.")
                    citation = self._unverified_general_web_citation(value)
                    if citation.source_ref in seen:
                        continue
                    seen.add(citation.source_ref)
                    citations.append(citation)
                    continue
                if source.ref in seen:
                    continue
                seen.add(source.ref)
                citations.append(
                    Citation(
                        source_ref=source.ref,
                        note_id=source.note_id,
                        attachment_id=source.attachment_id,
                        source_type=source.source_type,
                        drive_file_id=source.drive_file_id,
                        name=source.name,
                        revision_id=source.revision_id,
                        section_path=source.section_path,
                        line_start=source.line_start,
                        line_end=source.line_end,
                    )
                )
            citations = self._deduplicate_citations(citations)
            run.result_metadata = {
                **(run.result_metadata or {}),
                "citation_count": len(citations),
                "unverified_web_citations": [
                    {
                        "source_ref": citation.source_ref,
                        "name": citation.name,
                        "url": citation.url,
                        "verification": citation.verification,
                    }
                    for citation in citations
                    if citation.verification == "unverified"
                ],
                "answer_characters": len(generated.answer),
                "response_mode": response_mode,
            }
            await session.commit()
            return AssistantReply(
                conversation.id,
                run.id,
                route.value,
                "answer",
                generated.answer,
                tuple(citations),
                None,
                None,
                response_mode,
                retrieval_strategy,
            )

        expected_operation = PROPOSAL_OPERATIONS.get(route)
        proposal = generated.proposal
        if allow_no_change and generated.kind == "answer" and not proposal:
            run.result_metadata = {**(run.result_metadata or {}), "judge_decision": "no_change"}
            await session.commit()
            return AssistantReply(
                conversation.id, run.id, route.value, "no_match", generated.answer, (), None, None
            )
        if generated.kind != "proposal" or proposal is None or not expected_operation:
            raise GenerativeAiError("Groq did not return the requested proposal.")
        if proposal.operation != expected_operation:
            raise GenerativeAiError("Groq proposed an operation outside the requested action.")
        if expected_create_name is not None:
            if route != AssistantRoute.CREATE_NOTE or proposal.operation != "create_note":
                raise GenerativeAiError("The requested named note was not returned as a create proposal.")
            if proposal.name != expected_create_name:
                raise GenerativeAiError("The create proposal did not preserve the requested note name.")
            try:
                WorkspaceService.validate_note_name(expected_create_name)
            except WorkspaceContentError as error:
                raise AssistantError(str(error)) from error
        elif proposal.operation == "create_note":
            original_name = proposal.name or ""
            normalized_name = re.sub(
                r"\s+",
                " ",
                original_name.replace("/", " - ").replace("\x00", ""),
            ).strip()
            normalized_name = normalized_name or "Untitled note"
            WorkspaceService.validate_note_name(normalized_name)
            if normalized_name != proposal.name:
                content = proposal.content
                if content is not None:
                    first_line, separator, remainder = content.partition("\n")
                    heading = first_line.removesuffix("\r")
                    heading_titles = {f"# {original_name}": normalized_name}
                    if original_name.casefold().endswith(".md"):
                        normalized_stem = (
                            normalized_name[:-3]
                            if normalized_name.casefold().endswith(".md")
                            else normalized_name
                        )
                        heading_titles[f"# {original_name[:-3]}"] = normalized_stem
                    rewritten_heading = heading_titles.get(heading)
                    if rewritten_heading is not None:
                        content = f"# {rewritten_heading}{separator}{remainder}"
                proposal = replace(proposal, name=normalized_name, content=content)
        if proposal.operation == "update_note":
            proposal = replace(
                proposal,
                patches=tuple(
                    replace(patch, source_refs=patch.source_refs or proposal.source_refs)
                    for patch in proposal.patches
                ),
            )
        self._validate_proposal(
            proposal,
            {source.note_id for source in sources if source.note_id is not None},
            source_by_ref,
        )
        source = source_by_ref.get("source-1") if proposal.target_id else None
        if proposal.target_id:
            source = next((value for value in sources if value.note_id == proposal.target_id), None)
            if source is None:
                raise GenerativeAiError("Groq targeted a note outside the selected context.")
        before_content = source.content if source else None
        before_revision_id = source.revision_id if source else None
        if route == AssistantRoute.UPDATE_NOTE and proposal.target_id:
            try:
                indexed_target = await self.workspace_service.get_note_update_grounding(
                    session, user=user, workspace=workspace, note_id=proposal.target_id
                )
            except WorkspaceConflictError as error:
                raise AssistantConflictError(
                    "The indexed note changed while the update proposal was being generated."
                ) from error
            before_content = indexed_target.content
            before_revision_id = indexed_target.revision_id
            if source is None or source.revision_id != indexed_target.revision_id:
                raise AssistantConflictError(
                    "The indexed note changed while the update proposal was being generated."
                )
            if proposal.patches:
                # Resolve every target against the same indexed raw snapshot now, before
                # any durable review record or transcript entry can be written.
                self._validate_update_patch_targets(
                    proposal=proposal,
                    sources=sources,
                    raw_content=before_content or "",
                )
                self._apply_section_patches(before_content or "", proposal.patches)
        proposals = self._independently_approvable_proposals(proposal)
        run.result_metadata = {
            **(run.result_metadata or {}),
            "proposal_operation": proposal.operation,
            "approval_count": len(proposals),
        }
        approvals: list[ApprovalRequest] = []
        stored_proposals: list[dict[str, object]] = []
        for individual_proposal in proposals:
            stored = self._proposal_dict(individual_proposal)
            if individual_proposal.operation == "create_note":
                if create_knowledge_scope is not None:
                    stored["knowledge_scope"] = create_knowledge_scope
            if source:
                stored["before"] = {
                    "name": source.name,
                    "content": before_content,
                    "revision_id": before_revision_id,
                }
            approvals.append(
                ApprovalRequest(
                    workspace_id=workspace.id,
                    ai_run_id=run.id,
                    requested_by_user_id=user.id,
                    operation=individual_proposal.operation,
                    target_type="note" if individual_proposal.target_id else "workspace",
                    target_id=individual_proposal.target_id or workspace.id,
                    expected_drive_revision_id=before_revision_id,
                    proposal=stored,
                )
            )
            stored_proposals.append(stored)
        session.add_all(approvals)
        if route == AssistantRoute.UPDATE_NOTE and not defer_conversation_persistence:
            await session.flush()
            pending = dict(conversation.pending_transcript or {})
            for approval, individual_proposal in zip(approvals, proposals, strict=True):
                pending[approval.id] = [
                    {
                        "id": str(uuid4()),
                        "role": "user",
                        "content": prompt,
                        "created_at": datetime.now(UTC).isoformat(),
                    },
                    {
                        "id": str(uuid4()),
                        "role": "assistant",
                        "content": individual_proposal.preview,
                        "created_at": datetime.now(UTC).isoformat(),
                    },
                ]
            conversation.pending_transcript = pending
        await session.commit()
        return AssistantReply(
            conversation.id,
            run.id,
            route.value,
            "proposal",
            None,
            (),
            approvals[0].id,
            stored_proposals[0],
            response_mode,
        )

    async def _conversation(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        conversation_id: str | None,
        prompt: str,
    ) -> AiConversation:
        if conversation_id:
            conversation = await session.scalar(
                select(AiConversation).where(
                    AiConversation.id == conversation_id,
                    AiConversation.workspace_id == workspace.id,
                    AiConversation.deleted_at.is_(None),
                ).with_for_update()
            )
            if conversation is None:
                raise AssistantNotFoundError("Conversation not found.")
            conversation.updated_at = datetime.now(UTC)
            return conversation
        conversation = AiConversation(
            workspace_id=workspace.id,
            created_by_user_id=user.id,
        )
        session.add(conversation)
        await session.flush()
        return conversation

    async def _conversation_context(
        self, session: AsyncSession, *, user: User, workspace: Workspace,
        conversation_id: str, route: AssistantRoute
    ) -> list[str]:
        """Return only route-compatible, bounded prior conversation context."""
        if route in {
            AssistantRoute.GENERAL_ANSWER,
            AssistantRoute.ANSWER_FROM_NOTES,
            AssistantRoute.COMBINED_ANSWER,
        }:
            message_limit = 8  # Four user/assistant exchanges.
        elif route in {AssistantRoute.CREATE_NOTE, AssistantRoute.UPDATE_NOTE}:
            latest_run = await session.scalar(
                select(AiRun)
                .where(AiRun.conversation_id == conversation_id)
                .order_by(AiRun.created_at.desc())
                .limit(1)
            )
            if latest_run is None or latest_run.operation not in {
                AssistantRoute.CREATE_NOTE.value,
                AssistantRoute.UPDATE_NOTE.value,
            }:
                return []
            message_limit = 2  # The immediately preceding create/update exchange.
        else:
            return []
        messages = await self.workspace_service.read_conversation_context(
            session, user=user, workspace=workspace, conversation_id=conversation_id,
            message_limit=message_limit,
        )
        result: list[str] = []
        used = 0
        for text in messages:
            if used + len(text) > 12_000:
                continue
            result.append(text)
            used += len(text)
        return result

    async def _generate_update_proposal(
        self,
        *,
        provider: GenerativeAiProvider,
        prompt: str,
        sources: list[GroundingSource],
        instructions: list[str],
        safety_identifier: str,
        api_key: str | None,
        api_keys: dict[str, str],
        conversation_context: list[str],
    ) -> GeneratedResult:
        """Pack mapped update objects into bounded calls and combine section patches."""
        # Mapped document sources remain in ``sources`` as a citation/provenance
        # registry, while their content is already embedded in the target-section
        # group sent to the provider. Sending both would duplicate evidence.
        provider_sources = [
            source for source in sources if source.source_type != "update_evidence_registry"
        ]
        if not provider_sources:
            raise NoWorkspaceEvidenceError(
                "No current indexed note or document content is available for this update."
            )
        results: list[GeneratedResult] = []
        ordinary_sources: list[GroundingSource] = []
        oversized_sources: list[GroundingSource] = []
        for source in provider_sources:
            request_tokens = self._create_request_tokens(
                [source],
                prompt=prompt,
                instructions=instructions,
                conversation_context=conversation_context,
                route=AssistantRoute.UPDATE_NOTE,
            )
            input_budget = self._create_input_budget(
                provider,
                completion_tokens_override=self._action_completion_tokens(1),
            )
            destination = ordinary_sources
            if request_tokens > input_budget:
                if source.note_id is not None and source.section_path:
                    destination = oversized_sources
            destination.append(source)

        batches = self._source_batches(
            provider,
            ordinary_sources,
            prompt=prompt,
            instructions=instructions,
            conversation_context=conversation_context,
            route=AssistantRoute.UPDATE_NOTE,
        ) if ordinary_sources else []
        for batch in batches:
            results.append(
                await provider.generate(
                    prompt=prompt,
                    route=AssistantRoute.UPDATE_NOTE,
                    sources=batch,
                    instructions=instructions,
                    safety_identifier=safety_identifier,
                    api_key=api_key,
                    api_keys=api_keys,
                    conversation_context=conversation_context,
                    max_completion_tokens=self._action_completion_tokens(len(batch)),
                )
            )

        for source in oversized_sources:
            provider_cap = self._update_extraction_provider_cap()
            draft: str | None = None
            carried_refs: tuple[str, ...] = ()
            final_proposal: GeneratedProposal | None = None
            section_key: str | None = None
            marker = "\nMAPPED DOCUMENT CHUNKS:\n"
            section_content_marker = "section content:\n"
            initial_section_content = (
                source.content.split(section_content_marker, 1)[1].split(marker, 1)[0]
                if section_content_marker in source.content
                else ""
            )
            initial_section_output_tokens = math.ceil(len(initial_section_content) / 4)

            def update_output_reserve(evidence_text: str, carried_draft: str | None) -> int:
                evidence_tokens = (
                    self._update_extraction_desired_tokens(
                        [replace(source, content=evidence_text)]
                    )
                    if evidence_text
                    else 0
                )
                base_tokens = max(
                    math.ceil(len(carried_draft or "") / 4),
                    initial_section_output_tokens if carried_draft is None else 0,
                )
                return max(160, base_tokens + evidence_tokens)

            def request_fits(
                request_sources: list[GroundingSource],
                *,
                request_prompt: str,
                completion_tokens: int,
            ) -> bool:
                try:
                    input_budget = self._create_input_budget(
                        provider,
                        completion_tokens_override=completion_tokens,
                    )
                except AssistantCapacityError:
                    return False
                return self._create_request_tokens(
                    request_sources,
                    prompt=request_prompt,
                    instructions=instructions,
                    conversation_context=conversation_context,
                    route=AssistantRoute.UPDATE_NOTE,
                ) <= input_budget

            if marker in source.content:
                section_header, document_content = source.content.split(marker, 1)
                document_blocks = re.split(r"(?m)(?=^DOCUMENT SOURCE )", document_content)
                document_blocks = [block for block in document_blocks if block.strip()]
                first_combined = (
                    f"{section_header}{marker}{document_blocks[0]}"
                    if document_blocks
                    else section_header
                )
                first_source = replace(source, content=first_combined)
                first_fits = request_fits(
                    [first_source],
                    request_prompt=prompt,
                    completion_tokens=update_output_reserve(
                        first_combined.split(marker, 1)[1]
                        if marker in first_combined
                        else "",
                        None,
                    ),
                )
                evidence_segments = (
                    [first_combined, *document_blocks[1:]]
                    if first_fits
                    else [section_header, *document_blocks]
                )
            else:
                evidence_segments = [source.content]
            segment_index = 0
            offset = 0
            while segment_index < len(evidence_segments):
                source_content = evidence_segments[segment_index]
                if offset >= len(source_content):
                    segment_index += 1
                    offset = 0
                    continue
                if draft is not None and math.ceil(len(draft) / 4) > provider_cap:
                    raise AssistantCapacityError(
                        "The revised update section exceeds provider output capacity."
                    )
                continuation = draft is not None
                continuation_source = (
                    GroundingSource(
                        ref="update-continuation-draft",
                        note_id=source.note_id,
                        drive_file_id=source.drive_file_id,
                        name=source.name,
                        revision_id=source.revision_id,
                        content=(
                            "PRIOR COMPLETE SECTION PATCH DRAFT; revise this draft and return "
                            "the full section patch:\n"
                            f"{draft}\n\nORIGINAL CITATION REFS:\n"
                            + "\n".join(carried_refs)
                        ),
                        source_type="draft",
                        section_path=source.section_path,
                        parent_ids=source.parent_ids,
                    )
                    if continuation
                    else None
                )
                prompt_for_call = prompt
                if continuation:
                    prompt_for_call += (
                        "\n\nContinue the same target section. Use the prior complete patch "
                        "as the draft, apply the new evidence, and return exactly one complete "
                        "patch for that section. Cite only original supplied source refs; never "
                        "cite update-continuation-draft."
                    )
                packed_segment_count = 1
                if offset == 0:
                    packed_content = source_content
                    candidate_index = segment_index + 1
                    while candidate_index < len(evidence_segments):
                        candidate_content = (
                            packed_content + "\n\n" + evidence_segments[candidate_index]
                        )
                        candidate_fragment = replace(
                            source,
                            content=(
                                "UPDATE SECTION EVIDENCE (sequential parts):\n"
                                + candidate_content
                            ),
                        )
                        candidate_sources = (
                            [continuation_source, candidate_fragment]
                            if continuation_source is not None
                            else [candidate_fragment]
                        )
                        candidate_output = update_output_reserve(
                            candidate_content,
                            draft,
                        )
                        candidate_fits = candidate_output <= provider_cap and request_fits(
                            candidate_sources,
                            request_prompt=prompt_for_call,
                            completion_tokens=candidate_output,
                        )
                        if not candidate_fits:
                            break
                        packed_content = candidate_content
                        packed_segment_count += 1
                        candidate_index += 1
                    source_content = packed_content

                fragment_prefix = ""
                document_content_marker = "\ncontent:\n"
                if (
                    source_content.startswith("DOCUMENT SOURCE ")
                    and document_content_marker in source_content
                ):
                    document_header, document_body = source_content.split(
                        document_content_marker, 1
                    )
                    whole_document = replace(source, content=source_content)
                    whole_document_output = update_output_reserve(document_body, draft)
                    whole_document_fits = whole_document_output <= provider_cap and request_fits(
                        [whole_document],
                        request_prompt=prompt_for_call,
                        completion_tokens=whole_document_output,
                    )
                    if not whole_document_fits:
                        fragment_prefix = document_header + document_content_marker
                        source_content = document_body

                def rendered_evidence(start: int, end: int) -> str:
                    return fragment_prefix + source_content[start:end]

                def fits(end: int) -> bool:
                    fragment = replace(
                        source,
                        content=(
                            "UPDATE SECTION EVIDENCE (sequential part):\n"
                            + rendered_evidence(offset, end)
                        ),
                    )
                    request_sources = (
                        [continuation_source, fragment]
                        if continuation_source is not None
                        else [fragment]
                    )
                    output_reserve = update_output_reserve(
                        rendered_evidence(offset, end),
                        draft,
                    )
                    if output_reserve > provider_cap:
                        return False
                    return request_fits(
                        request_sources,
                        request_prompt=prompt_for_call,
                        completion_tokens=output_reserve,
                    )

                low, high = offset + 1, len(source_content)
                best = offset
                while low <= high:
                    middle = (low + high) // 2
                    if fits(middle):
                        best = middle
                        low = middle + 1
                    else:
                        high = middle - 1
                if best == offset:
                    raise AssistantContextLimitError(
                        "An update section and its draft cannot fit the provider input budget."
                    )
                if best < len(source_content):
                    boundary = max(
                        source_content.rfind("\n", offset, best),
                        source_content.rfind(" ", offset, best),
                    )
                    if boundary > offset:
                        best = boundary + 1
                if not fits(best):
                    raise AssistantContextLimitError(
                        "A split update section fragment exceeds the provider input budget."
                    )
                fragment = replace(
                    source,
                    content=(
                        "UPDATE SECTION EVIDENCE (sequential part):\n"
                        + rendered_evidence(offset, best)
                    ),
                )
                request_sources = (
                    [continuation_source, fragment]
                    if continuation_source is not None
                    else [fragment]
                )
                output_reserve = update_output_reserve(
                    rendered_evidence(offset, best),
                    draft,
                )
                if output_reserve > provider_cap:
                    raise AssistantCapacityError(
                        "The revised update section exceeds provider output capacity."
                    )
                local_source_refs = {
                    source.ref,
                    *re.findall(r"(?m)^DOCUMENT SOURCE ([^\s]+)", fragment.content),
                }
                if continuation_source is not None:
                    local_source_refs.update(carried_refs)
                actual_tokens = self._create_request_tokens(
                    request_sources,
                    prompt=prompt_for_call,
                    instructions=instructions,
                    conversation_context=conversation_context,
                    route=AssistantRoute.UPDATE_NOTE,
                )
                actual_budget = self._create_input_budget(
                    provider,
                    completion_tokens_override=output_reserve,
                )
                if actual_tokens > actual_budget:
                    raise AssistantContextLimitError(
                        "An update section continuation exceeds provider input capacity."
                    )
                result = await provider.generate(
                    prompt=prompt_for_call,
                    route=AssistantRoute.UPDATE_NOTE,
                    sources=request_sources,
                    instructions=instructions,
                    safety_identifier=safety_identifier,
                    api_key=api_key,
                    api_keys=api_keys,
                    conversation_context=conversation_context,
                    max_completion_tokens=output_reserve,
                )
                if result.kind != "proposal" or result.proposal is None:
                    raise GenerativeAiError("Provider did not return an update section patch.")
                proposal = result.proposal
                if (
                    proposal.operation != "update_note"
                    or proposal.target_id != source.note_id
                    or len(proposal.patches) != 1
                ):
                    raise GenerativeAiError("Provider returned an invalid update section patch.")
                patch = proposal.patches[0]
                if (
                    not patch.section.strip()
                    or patch.operation not in {"add", "replace", "remove"}
                    or (patch.operation == "remove" and patch.content.strip())
                    or (patch.operation != "remove" and not patch.content.strip())
                    or not proposal.source_refs
                    or not patch.source_refs
                ):
                    raise GenerativeAiError("Provider returned an invalid update section patch.")
                current_section_key = patch.section.casefold()
                if section_key is not None and current_section_key != section_key:
                    raise AssistantConflictError(
                        "Update continuation changed its target section."
                    )
                section_key = current_section_key
                allowed_refs = local_source_refs
                if (
                    set(proposal.source_refs) - allowed_refs
                    or set(patch.source_refs) - allowed_refs
                ):
                    raise GenerativeAiError("Provider cited an unknown update source.")
                carried_refs = tuple(
                    dict.fromkeys((*carried_refs, *proposal.source_refs, *patch.source_refs))
                )
                if not patch.content.strip() and patch.operation != "remove":
                    raise GenerativeAiError("Provider returned an empty update section patch.")
                final_proposal = replace(
                    proposal,
                    source_refs=carried_refs,
                    patches=(replace(patch, source_refs=carried_refs),),
                )
                draft = patch.content
                offset = best
                if offset >= len(source_content):
                    segment_index += packed_segment_count
                    offset = 0
            if final_proposal is None:
                raise GenerativeAiError("Provider did not return an update section patch.")
            # A sequential section contributes one final patch; intermediate drafts are
            # replaced while their validated citation refs remain attached.
            results.append(replace(result, proposal=final_proposal))

        proposals = [
            result.proposal
            for result in results
            if result.kind == "proposal" and result.proposal is not None
        ]
        if len(proposals) != len(results):
            raise GenerativeAiError("Groq did not return an update-note proposal.")
        first = proposals[0]
        target_ids = {proposal.target_id for proposal in proposals}
        if len(target_ids) != 1:
            raise GenerativeAiError("Update batches targeted different notes.")
        sections = [patch.section.casefold() for proposal in proposals for patch in proposal.patches]
        if len(sections) != len(set(sections)):
            raise AssistantConflictError("Update batches produced overlapping sections.")
        combined = replace(
            first,
            content=None if any(proposal.patches for proposal in proposals) else first.content,
            source_refs=tuple(
                dict.fromkeys(
                    ref for proposal in proposals for ref in proposal.source_refs
                )
            ),
            patches=tuple(patch for proposal in proposals for patch in proposal.patches),
            preview=" ".join(proposal.preview for proposal in proposals if proposal.preview),
            reason=" ".join(proposal.reason for proposal in proposals if proposal.reason),
        )
        return GeneratedResult(
            kind="proposal",
            proposal=combined,
            metadata={
                **results[-1].metadata,
                "update_evidence_batches": len(batches),
            },
        )

    async def _selected_draft_context(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        approval_id: str | None,
    ) -> list[str]:
        """Return only an explicitly selected, still-pending persisted draft."""
        if approval_id is None:
            return []
        approval = await session.scalar(
            select(ApprovalRequest).where(
                ApprovalRequest.id == approval_id,
                ApprovalRequest.workspace_id == workspace.id,
                ApprovalRequest.requested_by_user_id == user.id,
                ApprovalRequest.status == "pending",
            )
        )
        if approval is None:
            raise AssistantNotFoundError("Selected draft is unavailable.")
        proposal = approval.proposal
        content = proposal.get("content") if isinstance(proposal, dict) else None
        preview = proposal.get("preview") if isinstance(proposal, dict) else None
        if not isinstance(content, str) and not isinstance(preview, str):
            raise AssistantError("Selected draft has no reusable content.")
        draft = content if isinstance(content, str) else preview
        return [f"SELECTED DRAFT ({approval.id}):\n{draft}"]

    async def _selected_attachment_context(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        attachment_ids: list[str],
    ) -> tuple[dict[str, str], dict[str, AttachmentView]]:
        """Return every selected attachment revision and its metadata for create retrieval."""
        selected: dict[str, AttachmentView] = {}
        for attachment_id in attachment_ids:
            attachment = await self.workspace_service.get_attachment(
                session,
                user=user,
                workspace=workspace,
                attachment_id=attachment_id,
            )
            selected[attachment_id] = attachment
        return (
            {
                attachment_id: attachment.revision_id
                for attachment_id, attachment in selected.items()
                if attachment.revision_id
            },
            selected,
        )

    async def _sources(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_ids: list[str],
        attachment_ids: list[str],
        prompt: str,
        grounding_scope: str,
        route: AssistantRoute = AssistantRoute.ANSWER_FROM_NOTES,
        target_note_ids: set[str] | None = None,
        selected_chunk_ids: set[str] | None = None,
        selected_document_chunk_ids: set[str] | None = None,
        require_indexed: bool = False,
        retrieval_strategy: RetrievalStrategy | None = None,
        retrieval_topics: tuple[str, ...] = (),
        retrieval_document_title: str | None = None,
        retrieval_section_topic: str | None = None,
        retrieval_has_equation: bool = False,
        retrieval_has_table: bool = False,
        additional_sources: list[GroundingSource] | None = None,
    ) -> list[GroundingSource]:
        effective_strategy = retrieval_strategy or RetrievalStrategy.QA_HYBRID
        if grounding_scope == "workspace":
            sources = await self._workspace_sources(
                session,
                user=user,
                workspace=workspace,
                prompt=prompt,
                post_rrf_cosine_threshold=self._qa_post_rrf_cosine_threshold(
                    route, effective_strategy
                ),
                rerank=effective_strategy == RetrievalStrategy.QA_HYBRID,
                strategy=effective_strategy,
                topics=retrieval_topics,
                document_title=retrieval_document_title,
                section_topic=retrieval_section_topic,
                has_equation=retrieval_has_equation,
                has_table=retrieval_has_table,
            )
            if route == AssistantRoute.ANSWER_FROM_NOTES:
                RetrievalStrategyRouter.log_candidate_count(
                    workspace_id=workspace.id,
                    actor_email=user.email,
                    strategy=effective_strategy,
                    candidate_count=len(sources),
                )
            return sources
        sources: list[GroundingSource] = []
        selected_notes: list[tuple[int, NoteView]] = []
        total = 0
        for index, note_id in enumerate(note_ids, start=1):
            try:
                note = (
                    await self.workspace_service.get_note_update_grounding(
                        session, user=user, workspace=workspace, note_id=note_id
                    )
                    if route == AssistantRoute.UPDATE_NOTE
                    else await self.workspace_service.get_note(
                        session, user=user, workspace=workspace, note_id=note_id
                    )
                )
            except WorkspaceConflictError as error:
                if route != AssistantRoute.UPDATE_NOTE:
                    raise
                raise AssistantIndexingError(
                    "The selected note changed after its latest indexed revision. "
                    "Wait for indexing to finish before updating it."
                ) from error
            if require_indexed and note.extraction_status != "indexed":
                logger.info(
                    "Create source indexing pending workspace_id=%s actor_email=%s source_id=%s "
                    "source_type=note status=%s",
                    workspace.id,
                    user.email.casefold(),
                    note.id,
                    note.extraction_status or "unknown",
                )
                raise AssistantIndexingError(
                    f"{note.name} is still indexing. "
                    "Wait for indexing to finish before creating a note."
                )
            selected_notes.append((index, note))
            if route != AssistantRoute.UPDATE_NOTE:
                content = note.content or ""
                total += len(content)
                if total > self.max_context_characters:
                    raise AssistantContextLimitError(
                        "Selected note content exceeds the assistant context limit."
                    )
                sources.append(
                    GroundingSource(
                        ref=f"source-{index}",
                        note_id=note.id,
                        drive_file_id=note.drive_file_id,
                        name=note.name,
                        revision_id=note.revision_id,
                        content=content,
                        parent_ids=note.parent_ids,
                    )
                )
        attachments = {
            attachment.id: attachment
            for attachment in [
                await self.workspace_service.get_attachment(
                    session, user=user, workspace=workspace, attachment_id=attachment_id
                )
                for attachment_id in attachment_ids
            ]
        }
        if require_indexed:
            unindexed_attachment = next(
                (
                    attachment
                    for attachment in attachments.values()
                    if attachment.extraction_status != "indexed"
                ),
                None,
            )
            if unindexed_attachment is not None:
                logger.info(
                    "Create source indexing pending workspace_id=%s actor_email=%s source_id=%s "
                    "source_type=attachment status=%s",
                    workspace.id,
                    user.email.casefold(),
                    unindexed_attachment.id,
                    unindexed_attachment.extraction_status or "unknown",
                )
                raise AssistantIndexingError(
                    f"{unindexed_attachment.name} is still indexing. "
                    "Wait for indexing to finish before creating a note."
                )
        if route == AssistantRoute.UPDATE_NOTE:
            if self.retrieval_service is None:
                raise AssistantUnavailableError("Update grounding is unavailable on this server.")
            text_attachments = {
                attachment.id: attachment
                for attachment in attachments.values()
                if not attachment.mime_type.startswith("image/")
            }
            unindexed_attachment = next(
                (
                    attachment
                    for attachment in text_attachments.values()
                    if attachment.extraction_status != "indexed"
                ),
                None,
            )
            if unindexed_attachment is not None:
                raise AssistantIndexingError(
                    f"{unindexed_attachment.name} is still indexing. "
                    "Wait for indexing to finish before using it in an update."
                )
            retrieval_limit = max(self.retrieval_limit, len(selected_chunk_ids or ()))
            note_revisions = {
                note.id: note.revision_id
                for _, note in selected_notes
                if note.revision_id is not None
            }
            attachment_revisions = {
                attachment.id: attachment.revision_id
                for attachment in text_attachments.values()
                if attachment.revision_id is not None
            }
            note_chunks = await self.retrieval_service.retrieve(
                session,
                workspace_id=workspace.id,
                prompt=prompt,
                revisions_by_note_id=note_revisions,
                limit=None if selected_chunk_ids else 8,
            )
            attachment_chunks = await self.retrieval_service.retrieve(
                session,
                workspace_id=workspace.id,
                prompt=prompt,
                revisions_by_note_id={},
                revisions_by_attachment_id=attachment_revisions,
                limit=None if selected_document_chunk_ids else retrieval_limit,
            )
            if not attachment_chunks:
                current_attachment_chunks = await self.retrieval_service.retrieve(
                    session,
                    workspace_id=workspace.id,
                    prompt=prompt,
                    revisions_by_note_id={},
                    revisions_by_attachment_id=attachment_revisions,
                    limit=None,
                )
                attachment_chunks = [
                    chunk
                    for chunk in current_attachment_chunks
                    if chunk.card_importance in {"core", "supporting"}
                ]
                self._log("Update document fallback selected", workspace, user, str(len(attachment_chunks)))
            retrieved = [*note_chunks, *attachment_chunks]
            if selected_chunk_ids:
                retrieved = [
                    chunk
                    for chunk in retrieved
                    if chunk.note_id is None or chunk.chunk_id in selected_chunk_ids
                ]
            if selected_document_chunk_ids:
                retrieved = [
                    chunk
                    for chunk in retrieved
                    if chunk.attachment_id is None
                    or chunk.chunk_id in selected_document_chunk_ids
                ]
            relevant_chunks: dict[str, list[RetrievedChunk]] = {}
            relevant_attachment_chunks: list[RetrievedChunk] = []
            for chunk in retrieved:
                if chunk.note_id:
                    relevant_chunks.setdefault(chunk.note_id, []).append(chunk)
                elif chunk.attachment_id in text_attachments:
                    relevant_attachment_chunks.append(chunk)
            additional_document_chunks: list[RetrievedChunk] = []
            if additional_sources:
                for source in additional_sources:
                    parts = [
                        part.strip()
                        for part in re.split(r"\n{2,}", source.content)
                        if part.strip()
                    ] or [source.content]
                    for part_index, part in enumerate(parts, start=1):
                        additional_document_chunks.append(
                            RetrievedChunk(
                                chunk_id=f"{source.ref}-part-{part_index}",
                                note_id=None,
                                attachment_id=None,
                                source_type=source.source_type,
                                drive_file_id=source.drive_file_id,
                                name=source.name,
                                revision_id=source.revision_id or "host-content",
                                text=part,
                                section_path=source.section_path,
                                line_start=source.line_start,
                                line_end=source.line_end,
                                embedding=self.retrieval_service.encode_query(part),
                            )
                        )
            document_chunks = [*relevant_attachment_chunks, *additional_document_chunks]
            # Document evidence can identify a target section that the short user
            # instruction did not retrieve. Search selected targets with each source
            # chunk, as the Add-to-Notes mapper does before scoring pairs.
            target_revisions = {
                note_id: revision
                for note_id, revision in note_revisions.items()
                if note_id in (target_note_ids or set())
            }
            seen_note_chunks = {chunk.chunk_id for chunk in retrieved if chunk.note_id}
            if target_revisions:
                for document_chunk in document_chunks:
                    matched_notes = await self.retrieval_service.retrieve(
                        session,
                        workspace_id=workspace.id,
                        prompt=document_chunk.text,
                        revisions_by_note_id=target_revisions,
                        limit=None,
                        min_score=0.70,
                    )
                    for note_chunk in matched_notes:
                        if note_chunk.chunk_id in seen_note_chunks:
                            continue
                        seen_note_chunks.add(note_chunk.chunk_id)
                        retrieved.append(note_chunk)
                        if note_chunk.note_id:
                            relevant_chunks.setdefault(note_chunk.note_id, []).append(note_chunk)
            mappings = map_update_chunks(
                document_chunks,
                [
                    chunk
                    for chunk in retrieved
                    if chunk.note_id in (target_note_ids or set())
                ],
            )
            mappings_by_document_chunk: dict[str, list[UpdateChunkMapping]] = {}
            mappings_by_note_chunk: dict[str, list[UpdateChunkMapping]] = {}
            for mapping in mappings:
                mappings_by_document_chunk.setdefault(mapping.document_chunk.chunk_id, []).append(
                    mapping
                )
                mappings_by_note_chunk.setdefault(mapping.note_chunk.chunk_id, []).append(mapping)
            consumed_source_refs = {
                source_ref
                for _, note in selected_notes
                for source_refs in (note.section_sources or {}).values()
                for source_ref in source_refs
            }
            source_by_document_chunk = {
                chunk.chunk_id: source
                for source in (additional_sources or [])
                for chunk in additional_document_chunks
                if chunk.chunk_id.startswith(f"{source.ref}-part-")
            }
            registered_document_refs: set[str] = set()

            def document_source(
                chunk: RetrievedChunk,
            ) -> tuple[str, AttachmentView | GroundingSource] | None:
                attachment = text_attachments.get(chunk.attachment_id)
                host_source = source_by_document_chunk.get(chunk.chunk_id)
                if attachment is None and host_source is None:
                    return None
                source_ref = (
                    f"chunk-{chunk.chunk_id}" if attachment is not None else host_source.ref
                )
                return source_ref, attachment if attachment is not None else host_source

            for index, note in selected_notes:
                chunks = relevant_chunks.get(note.id, [])
                if not chunks:
                    if note.id in (target_note_ids or set()):
                        sources.append(
                            GroundingSource(
                                ref=f"source-{index}",
                                note_id=note.id,
                                drive_file_id=note.drive_file_id,
                                name=note.name,
                                revision_id=note.revision_id,
                                content=(
                                    "No semantically matching section was found. "
                                    "Propose an add patch only.\n\nExisting headings:\n"
                                    + self._markdown_heading_outline(note.content or "")
                                ),
                                parent_ids=note.parent_ids,
                            )
                        )
                    continue
                seen_paths: set[tuple[str, ...]] = set()
                seen_flat_chunks: set[str] = set()
                canonical_path_keys = {
                    tuple(part.casefold() for part in candidate.section_path)
                    for candidate in chunks
                    if candidate.section_path
                    and self._canonical_update_section(
                        note.content or "", candidate.section_path
                    )
                    is not None
                }
                for section_index, chunk in enumerate(chunks, start=1):
                    if chunk.section_path:
                        if chunk.section_path in seen_paths:
                            continue
                        seen_paths.add(chunk.section_path)
                        section = self._canonical_update_section(
                            note.content or "", chunk.section_path
                        )
                        # Preserve the excerpt as flat evidence when its indexed
                        # heading path no longer resolves; approval still requires
                        # a unique text anchor against the current raw note.
                        if section is None:
                            content = chunk.text
                            source_section_path: tuple[str, ...] = ()
                        else:
                            normalized_path = tuple(
                                part.casefold() for part in chunk.section_path
                            )
                            has_retrieved_ancestor = any(
                                len(ancestor) < len(normalized_path)
                                and normalized_path[: len(ancestor)] == ancestor
                                for ancestor in canonical_path_keys
                            )
                            content = "" if has_retrieved_ancestor else section
                            source_section_path = chunk.section_path
                    else:
                        # Empty paths identify flat-note chunks, not one shared section.
                        if chunk.chunk_id in seen_flat_chunks:
                            continue
                        seen_flat_chunks.add(chunk.chunk_id)
                        content = chunk.text
                        source_section_path = ()
                    section_mappings: list[UpdateChunkMapping] = []
                    for note_chunk in chunks:
                        if note_chunk.section_path != chunk.section_path:
                            continue
                        if not chunk.section_path and note_chunk.chunk_id != chunk.chunk_id:
                            continue
                        section_mappings.extend(mappings_by_note_chunk.get(note_chunk.chunk_id, []))
                    mapped_documents: list[tuple[str, RetrievedChunk]] = []
                    seen_document_chunks: set[str] = set()
                    for mapping in section_mappings:
                        resolved = document_source(mapping.document_chunk)
                        if (
                            resolved is None
                            or resolved[0] in consumed_source_refs
                            or mapping.document_chunk.chunk_id in seen_document_chunks
                        ):
                            continue
                        seen_document_chunks.add(mapping.document_chunk.chunk_id)
                        mapped_documents.append((resolved[0], mapping.document_chunk))
                    grouped_content = _format_update_target_content(
                        section_path=source_section_path,
                        section_content=content,
                        mapped_documents=mapped_documents,
                    )
                    sources.append(
                        GroundingSource(
                            ref=(
                                f"source-{index}"
                                if section_index == 1
                                else f"source-{index}-section-{section_index}"
                            ),
                            note_id=note.id,
                            drive_file_id=note.drive_file_id,
                            name=note.name,
                            revision_id=note.revision_id,
                            content=grouped_content,
                            section_path=source_section_path,
                            line_start=chunk.line_start,
                            line_end=chunk.line_end,
                            parent_ids=note.parent_ids,
                        )
                    )
                    for source_ref, document in mapped_documents:
                        if source_ref in registered_document_refs:
                            continue
                        resolved = document_source(document)
                        if resolved is None:
                            continue
                        _, source = resolved
                        registered_document_refs.add(source_ref)
                        sources.append(
                            GroundingSource(
                                ref=source_ref,
                                note_id=None,
                                attachment_id=(
                                    source.id if isinstance(source, AttachmentView) else None
                                ),
                                source_type="update_evidence_registry",
                                drive_file_id=source.drive_file_id,
                                name=source.name,
                                revision_id=document.revision_id,
                                content=_format_chunk_grounding_content(
                                    description=document.card_description,
                                    text=document.text,
                                ),
                                section_path=document.section_path,
                                line_start=document.line_start,
                                line_end=document.line_end,
                                parent_ids=source.parent_ids,
                            )
                        )
            existing_source_refs = {source.ref for source in sources}
            for chunk in document_chunks:
                resolved = document_source(chunk)
                if resolved is None:
                    continue
                source_ref, source = resolved
                if source_ref in consumed_source_refs:
                    continue
                document_mappings = mappings_by_document_chunk.get(chunk.chunk_id, [])
                if not document_mappings:
                    ref = f"unmapped-{chunk.chunk_id}"
                    duplicate_index = 2
                    while ref in existing_source_refs:
                        ref = f"unmapped-{chunk.chunk_id}-{duplicate_index}"
                        duplicate_index += 1
                    existing_source_refs.add(ref)
                    sources.append(
                        GroundingSource(
                            ref=ref,
                            note_id=None,
                            attachment_id=(
                                source.id if isinstance(source, AttachmentView) else None
                            ),
                            source_type=(
                                source.source_type
                                if isinstance(source, GroundingSource)
                                else "update_evidence"
                            ),
                            drive_file_id=source.drive_file_id,
                            name=source.name,
                            revision_id=chunk.revision_id,
                            content=_format_chunk_grounding_content(
                                description=chunk.card_description,
                                text=chunk.text,
                            ),
                            section_path=chunk.section_path,
                            line_start=chunk.line_start,
                            line_end=chunk.line_end,
                            parent_ids=source.parent_ids,
                        )
                    )
            return sources
        if route == AssistantRoute.CREATE_NOTE and self.card_context_builder and attachments:
            return sources
        if self.retrieval_service and (sources or attachments):
            retrieved = await self.retrieval_service.retrieve(
                session,
                workspace_id=workspace.id,
                prompt=prompt,
                revisions_by_note_id={
                    source.note_id: source.revision_id
                    for source in sources
                    if source.note_id is not None and source.revision_id is not None
                },
                revisions_by_attachment_id={
                    attachment.id: attachment.revision_id
                    for attachment in attachments.values()
                    if attachment.revision_id is not None
                },
                limit=self.retrieval_limit,
                post_rrf_cosine_threshold=self._qa_post_rrf_cosine_threshold(
                    route, effective_strategy
                ),
                rerank=(
                    route in {AssistantRoute.ANSWER_FROM_NOTES, AssistantRoute.COMBINED_ANSWER}
                    and effective_strategy == RetrievalStrategy.QA_HYBRID
                ),
            )
            if route == AssistantRoute.ANSWER_FROM_NOTES:
                RetrievalStrategyRouter.log_candidate_count(
                    workspace_id=workspace.id,
                    actor_email=user.email,
                    strategy=effective_strategy,
                    candidate_count=len(retrieved),
                )
            for chunk in retrieved:
                sources.append(
                    GroundingSource(
                        ref=f"chunk-{chunk.chunk_id}",
                        note_id=chunk.note_id,
                        drive_file_id=chunk.drive_file_id,
                        name=(
                            attachments[chunk.attachment_id].name
                            if chunk.attachment_id in attachments
                            else chunk.name
                        ),
                        revision_id=chunk.revision_id,
                        content=chunk.text,
                        attachment_id=chunk.attachment_id,
                        source_type=chunk.source_type,
                        section_path=chunk.section_path,
                        line_start=chunk.line_start,
                        line_end=chunk.line_end,
                        parent_ids=(
                            attachments[chunk.attachment_id].parent_ids
                            if chunk.attachment_id in attachments
                            else ()
                        ),
                    )
                )
        return sources

    def _qa_post_rrf_cosine_threshold(
        self, route: AssistantRoute, strategy: RetrievalStrategy = RetrievalStrategy.QA_HYBRID
    ) -> float | None:
        """Apply the validated post-RRF gate only to note-grounded Q&A routes."""
        if route in {
            AssistantRoute.ANSWER_FROM_NOTES,
            AssistantRoute.COMBINED_ANSWER,
        } and strategy == RetrievalStrategy.QA_HYBRID:
            return self.qa_post_rrf_cosine_threshold
        return None

    @staticmethod
    def _markdown_section_for_path(content: str, path: tuple[str, ...]) -> str | None:
        """Return the Markdown section identified by an indexed chunk's heading path."""
        if not content or not path:
            return None
        headings = list(re.finditer(r"(?m)^(?P<hashes>#{1,6})\s+(?P<title>.+?)\s*$", content))
        stack: list[tuple[int, str]] = []
        for index, heading in enumerate(headings):
            level = len(heading.group("hashes"))
            title = heading.group("title").strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            heading_path = tuple(value for _, value in stack)
            if heading_path != path:
                continue
            end = len(content)
            for following in headings[index + 1 :]:
                if len(following.group("hashes")) <= level:
                    end = following.start()
                    break
            return content[heading.start() : end].strip()
        return None

    @staticmethod
    def _markdown_heading_outline(content: str) -> str:
        """Return a compact outline when an update should add a new section."""
        headings = re.findall(r"(?m)^(#{1,6})\s+(.+?)\s*$", content)
        if not headings:
            return "(no Markdown headings)"
        return "\n".join(
            f"{'  ' * (len(hashes) - 1)}- {title.strip()}" for hashes, title in headings
        )

    async def _workspace_sources(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        prompt: str,
        post_rrf_cosine_threshold: float | None = None,
        rerank: bool = False,
        strategy: RetrievalStrategy = RetrievalStrategy.QA_HYBRID,
        topics: tuple[str, ...] = (),
        document_title: str | None = None,
        section_topic: str | None = None,
        has_equation: bool = False,
        has_table: bool = False,
    ) -> list[GroundingSource]:
        if self.retrieval_service is None:
            raise AssistantUnavailableError("Workspace grounding is unavailable on this server.")
        retrieved = await self.retrieval_service.retrieve_workspace(
            session,
            workspace_id=workspace.id,
            prompt=prompt,
            limit=(
                self.retrieval_limit * 4
                if strategy in {
                    RetrievalStrategy.BROAD_DOCUMENT,
                    RetrievalStrategy.TOPIC_HYBRID,
                } or document_title
                else self.retrieval_limit
            ),
            viewer_user_id=user.id,
            post_rrf_cosine_threshold=post_rrf_cosine_threshold,
            rerank=rerank,
            document_title=(
                document_title if strategy == RetrievalStrategy.BROAD_DOCUMENT else None
            ),
            section_topic=section_topic if strategy == RetrievalStrategy.BROAD_DOCUMENT else None,
            has_equation=has_equation if strategy == RetrievalStrategy.BROAD_DOCUMENT else False,
            has_table=has_table if strategy == RetrievalStrategy.BROAD_DOCUMENT else False,
            metadata_topics=topics if strategy == RetrievalStrategy.BROAD_DOCUMENT else (),
        )
        if strategy == RetrievalStrategy.TOPIC_HYBRID and topics:
            topic_terms = {topic.casefold() for topic in topics}
            retrieved.sort(
                key=lambda chunk: sum(
                    1 for value in (*chunk.section_path, chunk.card_section_topic, *chunk.card_topics)
                    if any(term in value.casefold() for term in topic_terms)
                ),
                reverse=True,
            )
        resolved_sources: list[GroundingSource] = []
        title_matches: list[GroundingSource] = []
        note_cache: dict[str, NoteView] = {}
        attachment_cache: dict[str, AttachmentView] = {}
        for chunk in retrieved:
            try:
                if chunk.note_id:
                    note = note_cache.get(chunk.note_id)
                    if note is None:
                        note = await self.workspace_service.get_note(
                            session, user=user, workspace=workspace, note_id=chunk.note_id
                        )
                        note_cache[chunk.note_id] = note
                    if note.revision_id != chunk.revision_id:
                        continue
                    name = note.name
                elif chunk.attachment_id:
                    attachment = attachment_cache.get(chunk.attachment_id)
                    if attachment is None:
                        attachment = await self.workspace_service.get_attachment(
                            session,
                            user=user,
                            workspace=workspace,
                            attachment_id=chunk.attachment_id,
                        )
                        attachment_cache[chunk.attachment_id] = attachment
                    if attachment.revision_id != chunk.revision_id:
                        continue
                    name = attachment.name
                else:
                    continue
            except WorkspaceItemNotFoundError:
                continue
            grounded = GroundingSource(
                    ref=f"chunk-{chunk.chunk_id}",
                    note_id=chunk.note_id,
                    attachment_id=chunk.attachment_id,
                    source_type=chunk.source_type,
                    drive_file_id=chunk.drive_file_id,
                    name=name,
                    revision_id=chunk.revision_id,
                    content=chunk.text,
                    section_path=chunk.section_path,
                    line_start=chunk.line_start,
                    line_end=chunk.line_end,
                    parent_ids=(
                        attachment_cache[chunk.attachment_id].parent_ids
                        if chunk.attachment_id in attachment_cache
                        else note_cache[chunk.note_id].parent_ids
                        if chunk.note_id in note_cache
                        else ()
                    ),
                )
            resolved_sources.append(grounded)
        if document_title:
            title_matches = [
                source for source in resolved_sources
                if document_title.casefold() in source.name.casefold()
            ]
            if title_matches:
                resolved_sources = title_matches + [
                    source for source in resolved_sources if source not in title_matches
                ]
        else:
            prompt_folded = prompt.casefold()
            title_matches = [
                source for source in resolved_sources
                if source.name.strip() and source.name.casefold() in prompt_folded
            ]
            if title_matches:
                resolved_sources = title_matches + [
                    source for source in resolved_sources if source not in title_matches
                ]
        final_limit = (
            16
            if strategy in {
                RetrievalStrategy.BROAD_DOCUMENT,
                RetrievalStrategy.TOPIC_HYBRID,
            }
            else self.retrieval_limit
        )
        resolved_sources = resolved_sources[:final_limit]
        sources: list[GroundingSource] = []
        total = 0
        for source in resolved_sources:
            if total + len(source.content) > self.max_context_characters:
                continue
            total += len(source.content)
            sources.append(source)
        if not sources:
            raise NoWorkspaceEvidenceError("No current indexed workspace content matches this request.")
        return sources

    async def _combined_instructions(
        self, *, route: AssistantRoute, rules_file: str | None
    ) -> list[str]:
        """Return model-ready policy for proposal generation.

        The selected direct RULES.md text is passed directly to the provider
        without inheritance, merging, or model-based rule resolution.
        """
        instructions = [rules_file] if rules_file and rules_file.strip() else []
        if route not in {AssistantRoute.CREATE_NOTE, AssistantRoute.UPDATE_NOTE}:
            return instructions
        character_count = sum(len(instruction) for instruction in instructions)
        if character_count > self.rule_context_characters:
            raise AssistantContextLimitError("RULES.md exceeds the assistant context limit.")
        return instructions

    async def _rules_file(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        sources: list[GroundingSource],
        use_workspace_root: bool,
    ) -> str | None:
        loader = getattr(self.workspace_service, "get_rules_file", None)
        if loader is None:
            return None
        rules_file = await loader(
            session,
            user=user,
            workspace=workspace,
            source_parent_ids=[source.parent_ids for source in sources],
            use_workspace_root=use_workspace_root,
        )
        if rules_file and len(rules_file) > self.rule_context_characters:
            raise AssistantContextLimitError("RULES.md exceeds the assistant context limit.")
        return rules_file

    async def _link_approval_conversation(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        approval: ApprovalRequest,
        note_id: str | None,
    ) -> None:
        """Link an approved proposal's persisted conversation to its resulting note."""
        if not note_id or not approval.ai_run_id:
            return
        conversation_id = await session.scalar(
            select(AiRun.conversation_id).where(AiRun.id == approval.ai_run_id)
        )
        if not conversation_id:
            return
        if approval.mcp_add_session_id:
            proposal = approval.edited_proposal or approval.proposal
            if self.mcp_add_sessions is None:
                raise RuntimeError("MCP session service is required for approved MCP provenance")
            selected = await self.mcp_add_sessions.read_content(
                session, workspace=workspace, user=user,
                session_id=approval.mcp_add_session_id,
            )
            source_refs = proposal.get("source_refs")
            referenced_indexes: set[int] = set()
            prefix = f"host-session-{approval.mcp_add_session_id}-"
            if isinstance(source_refs, list):
                for source_ref in source_refs:
                    if isinstance(source_ref, str) and source_ref.startswith(prefix):
                        try:
                            referenced_indexes.add(int(source_ref[len(prefix):]))
                        except ValueError:
                            continue
            chosen = [
                item for index, item in enumerate(selected, start=1)
                if not referenced_indexes or index in referenced_indexes
            ]
            read_context = getattr(self.workspace_service, "read_conversation_context", None)
            recent = (
                await read_context(
                    session, user=user, workspace=workspace,
                    conversation_id=conversation_id, message_limit=1000,
                ) if callable(read_context) else []
            )
            for item in chosen:
                source_content = (
                    f"Question:\n{item.question}\n\nAnswer:\n{item.answer}"
                    if item.question is not None and item.answer is not None
                    else item.content
                )
                content = f"Source: {item.source_label}\n\n{source_content}"
                if f"user: {content}" not in recent:
                    await self.workspace_service.record_conversation_message(
                        session, user=user, workspace=workspace,
                        conversation_id=conversation_id, role="user", content=content,
                    )
            preview = proposal.get("preview")
            if isinstance(preview, str) and preview.strip():
                read_context = getattr(self.workspace_service, "read_conversation_context", None)
                recent = (
                    await read_context(
                        session,
                        user=user,
                        workspace=workspace,
                        conversation_id=conversation_id,
                        message_limit=1,
                    )
                    if callable(read_context)
                    else []
                )
                if not recent or recent[-1] != f"assistant: {preview}":
                    await self.workspace_service.record_conversation_message(
                        session,
                        user=user,
                        workspace=workspace,
                        conversation_id=conversation_id,
                        role="assistant",
                        content=preview,
                    )
        await self.workspace_service.link_conversation_to_note(
            session, user=user, workspace=workspace, note_id=note_id,
            conversation_id=conversation_id, approval_id=approval.id,
        )
        existing = await session.scalar(
            select(NoteConversationLink).where(
                NoteConversationLink.note_id == note_id,
                NoteConversationLink.conversation_id == conversation_id,
            )
        )
        if existing is None:
            session.add(
                NoteConversationLink(note_id=note_id, conversation_id=conversation_id)
            )

    async def _execute(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        proposal: GeneratedProposal,
        expected_revision_id: str | None = None,
        create_knowledge_scope: str | None = None,
        operation_id: str | None = None,
    ) -> str | None:
        if proposal.operation == "create_note":
            created = await self.workspace_service.create_note(
                session,
                user=user,
                workspace=workspace,
                name=proposal.name or "Untitled.md",
                content=proposal.content or "",
                knowledge_scope=create_knowledge_scope,
                section_sources=(
                    {"__all__": list(proposal.source_refs)} if proposal.source_refs else None
                ),
                operation_id=operation_id,
            )
            return created.id if created is not None else None
        elif proposal.operation == "update_note" and proposal.target_id:
            content = proposal.content
            section_sources: dict[str, list[str]] | None = None
            if proposal.patches:
                current = await self.workspace_service.get_note(
                    session, user=user, workspace=workspace, note_id=proposal.target_id
                )
                content = self._apply_section_patches(current.content or "", proposal.patches)
                section_sources = self._section_sources_after_patches(
                    current.section_sources,
                    proposal.patches,
                )
            await self.workspace_service.update_note(
                session,
                user=user,
                workspace=workspace,
                note_id=proposal.target_id,
                name=proposal.name,
                content=content,
                expected_revision_id=expected_revision_id,
                section_sources=section_sources,
                operation_id=operation_id,
            )
            return proposal.target_id
        elif proposal.operation == "trash_note" and proposal.target_id:
            await self.workspace_service.set_note_trashed(
                session,
                user=user,
                workspace=workspace,
                note_id=proposal.target_id,
            )
            return proposal.target_id
        else:
            raise AssistantError("The approved proposal is not executable.")

    @staticmethod
    def _validate_proposal(
        proposal: GeneratedProposal,
        selected_ids: set[str],
        sources_by_ref: dict[str, GroundingSource] | None = None,
    ) -> None:
        if proposal.operation in {"update_note", "trash_note"}:
            if not proposal.target_id or proposal.target_id not in selected_ids:
                raise GenerativeAiError("Groq targeted a note outside the selected context.")
        if proposal.operation == "create_note" and not proposal.name:
            raise GenerativeAiError("A note proposal requires a name.")
        if (
            proposal.operation == "update_note"
            and proposal.name is None
            and proposal.content is None
            and not proposal.patches
        ):
            raise GenerativeAiError("A note update proposal requires a change.")
        if proposal.operation == "update_note" and not proposal.source_refs:
            raise MissingSupportingCitationsError()
        if sources_by_ref and any(ref not in sources_by_ref for ref in proposal.source_refs):
            raise GenerativeAiError("Groq cited an unknown source in a proposal.")

    @staticmethod
    def _validate_update_patch_targets(
        *,
        proposal: GeneratedProposal,
        sources: list[GroundingSource],
        raw_content: str,
    ) -> None:
        """Bind generated edits to exact target-note content shown to the provider."""
        note_sources = [
            source
            for source in sources
            if source.note_id == proposal.target_id and source.source_type != "update_evidence_registry"
        ]
        if not note_sources:
            raise AssistantConflictError("The update target has no verified note source.")

        visible_spans: dict[tuple[int, int, int], set[str]] = {}
        for source in note_sources:
            if source.section_path:
                matches = AssistantService._markdown_section_matches(
                    raw_content, source.section_path
                )
                if len(matches) == 1:
                    visible_spans.setdefault(matches[0], set()).add(source.ref)

        for patch in proposal.patches:
            if not patch.section.strip():
                raise AssistantConflictError("An update patch requires a semantic section label.")
            if patch.operation not in {"add", "replace", "remove"}:
                raise AssistantConflictError("An update patch has an unsupported operation.")
            if (patch.operation == "remove" and patch.content.strip()) or (
                patch.operation != "remove" and not patch.content.strip()
            ):
                raise AssistantConflictError("An update patch has invalid after content.")
            if patch.text_anchor is not None:
                anchor = patch.text_anchor
                if len(anchor) < 8 or raw_content.count(anchor) != 1:
                    raise AssistantConflictError("A text anchor is missing or ambiguous.")
                if not any(
                    not source.section_path
                    and source.ref in patch.source_refs
                    and anchor in source.content
                    for source in note_sources
                ):
                    raise AssistantConflictError(
                        "A text anchor must come from a cited flat note source."
                    )
                continue

            section_path = AssistantService._section_path(patch.section)
            if not section_path:
                raise AssistantConflictError(
                    "A patch requires a canonical heading path or cited text anchor."
                )
            matches = AssistantService._markdown_section_matches(raw_content, section_path)
            if len(matches) > 1:
                raise AssistantConflictError("A proposed heading path is ambiguous.")
            if matches:
                if (
                    matches[0] not in visible_spans
                    or not (set(patch.source_refs) & visible_spans[matches[0]])
                ):
                    raise AssistantConflictError(
                        "The proposed heading must cite its mapped editable source."
                    )
            elif patch.operation == "add":
                parent_path = section_path[:-1]
                if parent_path:
                    parent_matches = AssistantService._markdown_section_matches(
                        raw_content, parent_path
                    )
                    if (
                        len(parent_matches) != 1
                        or parent_matches[0] not in visible_spans
                        or not (set(patch.source_refs) & visible_spans[parent_matches[0]])
                    ):
                        raise AssistantConflictError(
                            "The proposed parent heading was not supplied as an editable source."
                        )
                elif not (set(patch.source_refs) & {source.ref for source in note_sources}):
                    raise AssistantConflictError(
                        "A new top-level heading must cite a verified target-note source."
                    )
            else:
                raise AssistantConflictError("A proposed target heading is missing.")

    @staticmethod
    def _proposal_dict(proposal: GeneratedProposal) -> dict[str, object]:
        return {
            "operation": proposal.operation,
            "target_id": proposal.target_id,
            "name": proposal.name,
            "content": proposal.content,
            "tag_ids": list(proposal.tag_ids),
            "preview": proposal.preview,
            "reason": proposal.reason,
            "source_refs": list(proposal.source_refs),
            "patches": [
                {
                    "section": patch.section,
                    "operation": patch.operation,
                    "content": patch.content,
                    "source_refs": list(patch.source_refs),
                    "text_anchor": patch.text_anchor,
                }
                for patch in proposal.patches
            ],
        }

    @staticmethod
    def _independently_approvable_proposals(
        proposal: GeneratedProposal,
    ) -> list[GeneratedProposal]:
        """Split section-only note edits so each section can be approved independently."""
        if (
            proposal.operation != "update_note"
            or not proposal.patches
            or proposal.content is not None
            or proposal.name is not None
        ):
            return [proposal]
        grouped: dict[str, list[SectionPatch]] = {}
        for patch in proposal.patches:
            grouped.setdefault(patch.section.casefold(), []).append(patch)
        return [
            replace(
                proposal,
                patches=tuple(patches),
                preview=f"{proposal.preview} ({patches[0].section})",
            )
            for patches in grouped.values()
        ]

    @staticmethod
    def _validated_stored_proposal(value: dict[str, object]) -> GeneratedProposal:
        operation = value.get("operation")
        allowed = {"create_note", "update_note", "trash_note"}
        if operation not in allowed:
            raise AssistantError("Stored proposal contains an unsupported operation.")
        tag_ids = value.get("tag_ids", [])
        if not isinstance(tag_ids, list) or not all(isinstance(item, str) for item in tag_ids):
            raise AssistantError("Stored proposal contains invalid tag IDs.")
        proposal = GeneratedProposal(
            operation=str(operation),
            target_id=value.get("target_id") if isinstance(value.get("target_id"), str) else None,
            name=value.get("name") if isinstance(value.get("name"), str) else None,
            content=value.get("content") if isinstance(value.get("content"), str) else None,
            tag_ids=tuple(tag_ids),
            preview=value.get("preview") if isinstance(value.get("preview"), str) else "",
            reason=value.get("reason") if isinstance(value.get("reason"), str) else "",
            source_refs=tuple(
                item for item in value.get("source_refs", []) if isinstance(item, str)
            ),
            patches=tuple(
                SectionPatch(
                    str(item["section"]),
                    str(item["operation"]),
                    str(item.get("content", "")),
                    tuple(ref for ref in item.get("source_refs", []) if isinstance(ref, str)),
                    item.get("text_anchor") if isinstance(item.get("text_anchor"), str) else None,
                )
                for item in value.get("patches", [])
                if isinstance(item, dict)
                and isinstance(item.get("section"), str)
                and item.get("operation") in {"add", "replace", "remove"}
                and isinstance(item.get("content", ""), str)
            ),
        )
        selected_ids = {proposal.target_id} if proposal.target_id else set()
        AssistantService._validate_proposal(proposal, selected_ids)
        return proposal

    @staticmethod
    def _apply_section_patches(content: str, patches: tuple[SectionPatch, ...]) -> str:
        """Resolve every target against one raw snapshot, then apply from right to left."""
        resolved: list[tuple[int, int, SectionPatch, str]] = []
        for patch in patches:
            if patch.text_anchor is not None:
                anchor = patch.text_anchor
                if len(anchor) < 8:
                    raise AssistantConflictError("A text anchor is too short to resolve safely.")
                first = content.find(anchor)
                if first < 0 or content.find(anchor, first + 1) >= 0:
                    raise AssistantConflictError("A text anchor is missing or ambiguous.")
                resolved.append((first, first + len(anchor), patch, "anchor"))
                continue

            section_path = AssistantService._section_path(patch.section)
            if not section_path:
                raise AssistantConflictError("A patch requires a heading path or exact text anchor.")
            matches = AssistantService._markdown_section_matches(content, section_path)
            if len(matches) > 1:
                raise AssistantConflictError("A proposed target heading is ambiguous.")
            match = matches[0] if matches else None
            if patch.operation == "add" and match is None:
                parent = (
                    AssistantService._markdown_section_span(content, section_path[:-1])
                    if len(section_path) > 1
                    else None
                )
                if len(section_path) > 1 and parent is None:
                    raise AssistantConflictError("A proposed parent heading is missing or ambiguous.")
                insertion = parent[1] if parent else len(content)
                level = parent[2] + 1 if parent else 1
                title = section_path[-1]
                new_section = f"{'#' * level} {title}\n{patch.content.strip()}\n"
                resolved.append((insertion, insertion, patch, f"new:{new_section}"))
            elif match is None:
                raise AssistantConflictError("A proposed target heading is missing or ambiguous.")
            else:
                start, end, level = match
                if patch.operation == "add":
                    replacement = f"{content[start:end].rstrip()}\n{patch.content.strip()}\n"
                    resolved.append((start, end, patch, f"replace:{replacement}"))
                elif patch.operation == "remove":
                    resolved.append((start, end, patch, "replace:"))
                else:
                    title = section_path[-1]
                    body = patch.content.strip()
                    first_line, separator, remainder = body.partition("\n")
                    if separator and first_line.strip().casefold() == f"{'#' * level} {title}".casefold():
                        body = remainder.strip()
                    replacement = f"{'#' * level} {title}\n{body}\n"
                    resolved.append((start, end, patch, f"replace:{replacement}"))

        ordered = sorted(resolved, key=lambda item: (item[0], item[1]))
        for left, right in zip(ordered, ordered[1:]):
            left_is_insert = left[0] == left[1]
            right_is_insert = right[0] == right[1]
            boundary_conflict = (
                left_is_insert
                and right[3].startswith("replace:")
                and left[0] in {right[0], right[1]}
                and right[2].operation != "add"
            ) or (
                right_is_insert
                and left[3].startswith("replace:")
                and right[0] in {left[0], left[1]}
                and left[2].operation != "add"
            )
            if (
                left[1] > right[0]
                or (left_is_insert and right_is_insert and left[0] == right[0])
                or boundary_conflict
            ):
                raise AssistantConflictError("Selected patches have overlapping targets.")

        result = content
        for start, end, patch, mode in sorted(resolved, key=lambda item: item[0], reverse=True):
            if mode == "anchor":
                replacement = patch.content if patch.operation == "replace" else (
                    patch.text_anchor + patch.content if patch.operation == "add" else ""
                )
            elif mode.startswith("new:"):
                separator = "\n\n" if start and content[:start].strip() else ""
                replacement = separator + mode[4:]
            else:
                replacement = mode[len("replace:"):]
            result = result[:start] + replacement + result[end:]
        if any(patch.text_anchor is not None for patch in patches):
            return result
        return result.strip() + "\n" if result.strip() else ""

    @staticmethod
    def _section_path(section: str) -> tuple[str, ...]:
        return tuple(
            part.strip().lstrip("#").strip()
            for part in section.split(">")
            if part.strip().lstrip("#").strip()
        )

    @staticmethod
    def _markdown_section_matches(
        content: str, section_path: tuple[str, ...]
    ) -> list[tuple[int, int, int]]:
        """Return every matching heading subtree; callers must handle ambiguity."""
        if not section_path:
            return []
        headings: list[tuple[int, int, int, str, tuple[str, ...]]] = []
        ancestors: list[tuple[int, str]] = []
        for match in re.finditer(r"(?m)^(?P<marks>#{1,6})\s+(?P<title>.+?)\s*#*\s*$", content):
            level = len(match.group("marks"))
            title = match.group("title").strip()
            while ancestors and ancestors[-1][0] >= level:
                ancestors.pop()
            path = tuple(name for _depth, name in ancestors) + (title,)
            headings.append((match.start(), match.end(), level, title, path))
            ancestors.append((level, title))
        target = tuple(part.casefold() for part in section_path)
        matches: list[tuple[int, int, int]] = []
        for index, (start, _header_end, level, _title, path) in enumerate(headings):
            candidate = tuple(part.casefold() for part in path)
            matched = candidate == target if len(target) > 1 else candidate[-1:] == target
            if not matched:
                continue
            end = next(
                (next_heading[0] for next_heading in headings[index + 1:] if next_heading[2] <= level),
                len(content),
            )
            matches.append((start, end, level))
        return matches

    @staticmethod
    def _canonical_update_section(content: str, section_path: tuple[str, ...]) -> str | None:
        matches = AssistantService._markdown_section_matches(content, section_path)
        if len(matches) != 1:
            return None
        start, end, _level = matches[0]
        return content[start:end]

    @staticmethod
    def _markdown_section_span(
        content: str, section_path: tuple[str, ...]
    ) -> tuple[int, int, int] | None:
        """Return a target only when its Markdown path resolves uniquely."""
        matches = AssistantService._markdown_section_matches(content, section_path)
        return matches[0] if len(matches) == 1 else None

    @staticmethod
    def _section_sources_after_patches(
        existing: dict[str, list[str]] | None,
        patches: tuple[SectionPatch, ...],
    ) -> dict[str, list[str]]:
        sources = {key.casefold(): list(value) for key, value in (existing or {}).items()}
        for patch in patches:
            key = patch.section.strip().lstrip("#").strip().casefold()
            if patch.operation == "remove":
                sources.pop(key, None)
            elif patch.operation == "add":
                sources[key] = list(dict.fromkeys([*sources.get(key, []), *patch.source_refs]))
            else:
                sources[key] = list(dict.fromkeys(patch.source_refs))
        return sources

    @staticmethod
    def _merge_stale_section_patch_proposal(
        *,
        proposal: GeneratedProposal,
        stored_proposal: dict[str, object],
        current_content: str | None,
    ) -> GeneratedProposal:
        """Rebase only independent section patches onto a newer Drive revision."""
        AssistantService._validate_stale_section_patch_proposal(
            proposal=proposal, stored_proposal=stored_proposal, current_content=current_content
        )
        return replace(
            proposal,
            content=AssistantService._apply_section_patches(current_content, proposal.patches),
            patches=(),
        )

    @staticmethod
    def _validate_stale_section_patch_proposal(
        *,
        proposal: GeneratedProposal,
        stored_proposal: dict[str, object],
        current_content: str | None,
    ) -> None:
        before = stored_proposal.get("before")
        base_content = before.get("content") if isinstance(before, dict) else None
        if (
            proposal.operation != "update_note"
            or not proposal.patches
            or proposal.content is not None
            or proposal.name is not None
            or not isinstance(base_content, str)
            or current_content is None
        ):
            raise AssistantConflictError("The target note changed after this proposal was created.")
        for patch in proposal.patches:
            if patch.text_anchor is not None:
                raise AssistantConflictError(
                    "A text-anchored proposal must be reviewed against its original revision."
                )
            base_section = AssistantService._section_snapshot(base_content, patch.section)
            current_section = AssistantService._section_snapshot(current_content, patch.section)
            section_path = AssistantService._section_path(patch.section)
            if patch.operation in {"replace", "remove"} and base_section is None:
                raise AssistantConflictError("A proposed target heading is missing or ambiguous.")
            if patch.operation == "add" and base_section is None and section_path:
                parent_path = section_path[:-1]
                if parent_path:
                    base_parent = AssistantService._section_snapshot(base_content, ">".join(parent_path))
                    current_parent = AssistantService._section_snapshot(
                        current_content, ">".join(parent_path)
                    )
                    if base_parent is None or base_parent != current_parent:
                        raise AssistantConflictError(
                            "A proposed parent heading changed after this proposal was created."
                        )
            unchanged = current_section == base_section
            if not unchanged:
                raise AssistantConflictError(
                    "A proposed target section changed after this proposal was created."
                )

    @staticmethod
    def _section_snapshot(content: str, section: str) -> str | None:
        section_path = AssistantService._section_path(section)
        match = AssistantService._markdown_section_span(content, section_path)
        return content[match[0] : match[1]] if match else None

    @staticmethod
    def _log(message: str, workspace: Workspace, user: User, item_id: str) -> None:
        logger.info(
            "%s household_id=%s workspace_id=%s actor_email=%s item_id=%s",
            message,
            workspace.id,
            workspace.id,
            user.email.strip().casefold(),
            item_id,
        )

    @staticmethod
    def _log_expired_mcp_proposals(
        workspace: Workspace, user: User, expired_count: int
    ) -> None:
        logger.info(
            "MCP Add proposals expired household_id=%s workspace_id=%s "
            "actor_email=%s expired_count=%s",
            workspace.id,
            workspace.id,
            user.email.strip().casefold(),
            expired_count,
        )
