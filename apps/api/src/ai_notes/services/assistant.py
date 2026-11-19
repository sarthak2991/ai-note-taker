import hashlib
import logging
import re
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import (
    AiConversation,
    AiMessage,
    AiRun,
    ApprovalRequest,
    ContentChunk,
    ContentExtraction,
    Rule,
    User,
    Workspace,
)
from ai_notes.integrations.generative_ai import (
    GeneratedProposal,
    GeneratedResult,
    GenerativeAiError,
    GenerativeAiProvider,
    GroundingSource,
    LocalQwenChatProvider,
    RuleForCombination,
    SectionPatch,
)
from ai_notes.services.ai_credentials import AiCredentialService
from ai_notes.services.assistant_routes import AssistantRoute
from ai_notes.services.chunk_cards import CardContextBuilder
from ai_notes.services.retrieval import RetrievalService
from ai_notes.services.workspace import (
    AttachmentView,
    NoteView,
    WorkspaceItemNotFoundError,
    WorkspaceService,
)

logger = logging.getLogger(__name__)

READ_ROUTES = {
    AssistantRoute.SEARCH_NOTES,
    AssistantRoute.ANSWER_FROM_NOTES,
    AssistantRoute.GENERAL_ANSWER,
    AssistantRoute.COMBINED_ANSWER,
    AssistantRoute.SUMMARIZE,
    AssistantRoute.EXTRACT_TASKS,
}
PROPOSAL_OPERATIONS = {
    AssistantRoute.CREATE_NOTE: "create_note",
    AssistantRoute.UPDATE_NOTE: "update_note",
    AssistantRoute.TRASH_NOTE: "trash_note",
    AssistantRoute.ORGANIZE_NOTES: "assign_tags",
    AssistantRoute.MANAGE_TOPICS: "create_topic",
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


@dataclass(frozen=True)
class Citation:
    source_ref: str
    note_id: str | None
    attachment_id: str | None
    source_type: str
    drive_file_id: str
    name: str
    revision_id: str | None
    section_path: tuple[str, ...] = ()
    line_start: int | None = None
    line_end: int | None = None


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


class AssistantService:
    def __init__(
        self,
        *,
        workspace_service: WorkspaceService,
        provider: GenerativeAiProvider,
        credential_service: AiCredentialService | None = None,
        max_context_characters: int = 120_000,
        retrieval_service: RetrievalService | None = None,
        retrieval_limit: int = 8,
        rule_combiner: LocalQwenChatProvider | None = None,
        rule_context_characters: int = 10_000,
        update_provider: GenerativeAiProvider | None = None,
        card_context_builder: CardContextBuilder | None = None,
        create_evidence_batch_characters: int = 40_000,
    ) -> None:
        self.workspace_service = workspace_service
        self.provider = provider
        self.credential_service = credential_service
        self.max_context_characters = max_context_characters
        self.retrieval_service = retrieval_service
        self.retrieval_limit = retrieval_limit
        self.rule_combiner = rule_combiner
        self.rule_context_characters = rule_context_characters
        self.update_provider = update_provider or provider
        self.card_context_builder = card_context_builder
        self.create_evidence_batch_characters = create_evidence_batch_characters

    async def submit(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        prompt: str,
        note_ids: list[str],
        source_note_ids: list[str] | None = None,
        attachment_ids: list[str] | None = None,
        create_parent_id: str | None = None,
        create_knowledge_scope: str | None = None,
        grounding_scope: str = "selected",
        explicit_route: str | None = None,
        conversation_id: str | None = None,
        response_mode: str | None = None,
        provider: GenerativeAiProvider | None = None,
        allow_no_change: bool = False,
    ) -> AssistantReply:
        raw_prompt = prompt.strip()
        route, prompt, effective_response_mode = self._resolve_request(
            prompt=prompt, explicit_route=explicit_route, response_mode=response_mode
        )
        if route == AssistantRoute.CREATE_NOTE and self._is_default_create_request(
            raw_prompt, explicit_route
        ):
            prompt = (
                workspace.default_create_instruction.strip()
                if workspace.default_create_instruction
                and workspace.default_create_instruction.strip()
                else DEFAULT_ACTION_PROMPTS[AssistantRoute.CREATE_NOTE]
            )
        if (
            create_parent_id is not None or create_knowledge_scope is not None
        ) and route != AssistantRoute.CREATE_NOTE:
            raise AssistantError("A destination can only be selected when creating a note.")
        active_provider = provider or (
            self.update_provider if route == AssistantRoute.UPDATE_NOTE else self.provider
        )
        if grounding_scope not in {"selected", "workspace"}:
            raise AssistantError("Grounding scope must be selected or workspace.")
        if grounding_scope == "workspace" and route not in READ_ROUTES:
            raise AssistantError("Workspace grounding is available only for read-only requests.")
        unique_note_ids = list(dict.fromkeys(note_ids))
        unique_source_note_ids = list(dict.fromkeys(source_note_ids or unique_note_ids))
        if route == AssistantRoute.UPDATE_NOTE:
            unique_source_note_ids = list(
                dict.fromkeys([*unique_note_ids, *unique_source_note_ids])
            )
        unique_attachment_ids = list(dict.fromkeys(attachment_ids or []))
        if len(unique_source_note_ids) + len(unique_attachment_ids) > 10:
            raise AssistantError("Select at most 10 sources per assistant request.")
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
                AssistantRoute.ORGANIZE_NOTES,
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
        conversation_context = await self._conversation_context(
            session, conversation.id, route=route
        )
        sources = await self._sources(
            session,
            user=user,
            workspace=workspace,
            note_ids=unique_source_note_ids,
            attachment_ids=unique_attachment_ids,
            prompt=prompt,
            grounding_scope=grounding_scope,
            require_indexed=route == AssistantRoute.CREATE_NOTE,
        )
        topic_labels: tuple[str, ...] = ()
        if route == AssistantRoute.CREATE_NOTE and self.card_context_builder:
            topic_context = await self.card_context_builder.build(
                session,
                workspace_id=workspace.id,
                instruction=prompt,
                note_revisions={
                    source.note_id: source.revision_id
                    for source in sources
                    if source.note_id and source.revision_id
                },
                attachment_revisions={
                    source.attachment_id: source.revision_id
                    for source in sources
                    if source.attachment_id and source.revision_id
                },
                query_vector=(
                    self.retrieval_service.encode_query(prompt) if self.retrieval_service else ()
                ),
            )
            if topic_context:
                source_metadata = {
                    (source.note_id or source.attachment_id): source
                    for source in sources
                    if source.note_id or source.attachment_id
                }
                sources = [
                    GroundingSource(
                        ref=f"chunk-{chunk.id}",
                        note_id=note_id,
                        attachment_id=attachment_id,
                        source_type=source_type,
                        drive_file_id=source_metadata[note_id or attachment_id].drive_file_id,
                        name=source_metadata[note_id or attachment_id].name,
                        revision_id=revision_id,
                        content=f"Relevance card: {description}\n\nEvidence:\n{chunk.text}",
                        section_path=tuple(chunk.section_path or ()),
                        line_start=chunk.line_start,
                        line_end=chunk.line_end,
                    )
                    for (
                        chunk,
                        note_id,
                        attachment_id,
                        source_type,
                        revision_id,
                        description,
                    ) in topic_context.chunks
                    if note_id or attachment_id
                ]
                topic_labels = topic_context.labels
        rules = (
            await self._rules(
                session, workspace=workspace, note_ids=unique_note_ids, operation=route.value
            )
            if route != AssistantRoute.GENERAL_ANSWER
            else []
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
        references.extend({"rule_id": rule.id, "rule_version": rule.version} for rule in rules)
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
        session.add_all(
            [
                AiMessage(conversation_id=conversation.id, role="user", content=prompt),
                run,
            ]
        )
        await session.commit()

        try:
            instructions = await self._combined_instructions(route=route, rules=rules)
            if topic_labels:
                instructions = [
                    *instructions,
                    "Organize the note around these selected topics: " + ", ".join(topic_labels),
                    (
                        "Use only supplied cited source chunks for factual claims; "
                        "state conflicts or gaps explicitly."
                    ),
                ]
            if route in {AssistantRoute.CREATE_NOTE, AssistantRoute.UPDATE_NOTE}:
                run.input_references = [
                    *references,
                    {
                        "rule_combiner": self.rule_combiner.provider_name
                        if self.rule_combiner
                        else "unconfigured",
                        "rule_combiner_model": self.rule_combiner.model
                        if self.rule_combiner
                        else "unconfigured",
                        "effective_instruction_count": len(instructions),
                    },
                ]
                await session.commit()
            api_key = (
                await self.credential_service.groq_key(session, user=user)
                if self.credential_service
                else None
            )
            provider_api_key = api_key if active_provider.provider_name == "groq" else None
            safety_identifier = hashlib.sha256(user.id.encode()).hexdigest()
            if route == AssistantRoute.COMBINED_ANSWER:
                note_answer = await active_provider.generate(
                    prompt=prompt,
                    route=AssistantRoute.ANSWER_FROM_NOTES,
                    sources=sources,
                    instructions=instructions,
                    safety_identifier=safety_identifier,
                    api_key=provider_api_key,
                    conversation_context=conversation_context,
                )
                general_answer = await active_provider.generate(
                    prompt=prompt,
                    route=AssistantRoute.GENERAL_ANSWER,
                    sources=[],
                    instructions=instructions,
                    safety_identifier=safety_identifier,
                    api_key=provider_api_key,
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
                    conversation_context=conversation_context,
                    allow_general_knowledge=True,
                )
            elif route == AssistantRoute.CREATE_NOTE:
                generated = await self._generate_create_proposal(
                    provider=active_provider,
                    prompt=prompt,
                    sources=sources,
                    instructions=instructions,
                    safety_identifier=safety_identifier,
                    api_key=provider_api_key,
                    conversation_context=conversation_context,
                )
            else:
                generated = await active_provider.generate(
                    prompt=prompt,
                    route=route,
                    sources=sources,
                    instructions=instructions,
                    safety_identifier=safety_identifier,
                    api_key=provider_api_key,
                    conversation_context=conversation_context,
                    allow_general_knowledge=route == AssistantRoute.GENERAL_ANSWER,
                )
            reply = await self._persist_result(
                session,
                user=user,
                workspace=workspace,
                conversation=conversation,
                run=run,
                route=route,
                sources=sources,
                generated=generated,
                allow_no_change=allow_no_change,
                create_parent_id=create_parent_id,
                create_knowledge_scope=create_knowledge_scope,
                response_mode=effective_response_mode
                or (
                    "general"
                    if route == AssistantRoute.GENERAL_ANSWER
                    else "combined"
                    if route == AssistantRoute.COMBINED_ANSWER
                    else "notes"
                ),
            )
        except GenerativeAiError:
            run.status = "failed"
            run.error_code = "provider_error"
            run.completed_at = datetime.now(UTC)
            await session.commit()
            self._log("Assistant provider request failed", workspace, user, run.id)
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
    ) -> GeneratedResult:
        """Draft bounded evidence batches, then merge them into one approvable proposal."""
        batches = self._source_batches(sources)
        if len(batches) == 1:
            return await provider.generate(
                prompt=prompt,
                route=AssistantRoute.CREATE_NOTE,
                sources=sources,
                instructions=instructions,
                safety_identifier=safety_identifier,
                api_key=api_key,
                conversation_context=conversation_context,
            )
        drafts: list[GeneratedProposal] = []
        batch_refs: dict[str, tuple[str, ...]] = {}
        for index, batch in enumerate(batches, start=1):
            result = await provider.generate(
                prompt=prompt,
                route=AssistantRoute.CREATE_NOTE,
                sources=batch,
                instructions=instructions,
                safety_identifier=safety_identifier,
                api_key=api_key,
                conversation_context=[],
            )
            if result.kind != "proposal" or result.proposal is None:
                raise GenerativeAiError("Groq did not return a create-note draft.")
            drafts.append(result.proposal)
            batch_refs[f"batch-{index}"] = tuple(source.ref for source in batch)
        merge_sources = [
            GroundingSource(
                ref=f"batch-{index}",
                note_id=None,
                drive_file_id="generated-batch",
                name=f"Grounded draft {index}",
                revision_id="draft",
                content=(
                    f"DRAFT:\n{draft.content or draft.preview or ''}\n\n"
                    f"ORIGINAL SOURCE REFS: {', '.join(batch_refs[f'batch-{index}'])}"
                ),
                source_type="draft",
            )
            for index, draft in enumerate(drafts, start=1)
        ]
        merged = await provider.generate(
            prompt=(
                f"Create one coherent note for this request: {prompt}\n"
                "Merge the grounded drafts without adding unsupported facts. Cite only batch refs "
                "that support the merged content."
            ),
            route=AssistantRoute.CREATE_NOTE,
            sources=merge_sources,
            instructions=instructions,
            safety_identifier=safety_identifier,
            api_key=api_key,
            conversation_context=conversation_context,
        )
        if merged.kind != "proposal" or merged.proposal is None:
            raise GenerativeAiError("Groq did not return a merged create-note proposal.")
        unknown_refs = set(merged.proposal.source_refs) - set(batch_refs)
        if unknown_refs:
            raise GenerativeAiError("Groq cited an unknown create-note draft.")
        original_refs = tuple(
            dict.fromkeys(
                reference
                for batch_ref in merged.proposal.source_refs
                for reference in batch_refs[batch_ref]
            )
        )
        proposal = GeneratedProposal(
            operation=merged.proposal.operation,
            target_id=merged.proposal.target_id,
            name=merged.proposal.name,
            content=merged.proposal.content,
            tag_ids=merged.proposal.tag_ids,
            preview=merged.proposal.preview,
            reason=merged.proposal.reason,
            source_refs=original_refs,
            patches=merged.proposal.patches,
        )
        return GeneratedResult(
            kind=merged.kind,
            answer=merged.answer,
            citations=merged.citations,
            proposal=proposal,
            metadata={**merged.metadata, "create_evidence_batches": len(batches)},
        )

    def _source_batches(self, sources: list[GroundingSource]) -> list[list[GroundingSource]]:
        if not sources:
            return [[]]
        batches: list[list[GroundingSource]] = []
        batch: list[GroundingSource] = []
        characters = 0
        for source in sources:
            size = len(source.content)
            if batch and characters + size > self.create_evidence_batch_characters:
                batches.append(batch)
                batch, characters = [], 0
            batch.append(source)
            characters += size
        if batch:
            batches.append(batch)
        return batches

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
                    raise AssistantError("This assistant action is not supported.") from error
            if route in PROPOSAL_OPERATIONS:
                default_prompt = DEFAULT_ACTION_PROMPTS.get(route)
                return route, normalized_prompt or default_prompt or normalized_prompt, None
            if route not in READ_ROUTES:
                raise AssistantError("This assistant action is not supported.")
            if response_mode is None:
                return route, normalized_prompt, None

        if response_mode is not None:
            route = ANSWER_MODE_ROUTES.get(response_mode)
            if route is None:
                raise AssistantError("Response mode is not supported.")
            return route, normalized_prompt, response_mode
        return AssistantRoute.ANSWER_FROM_NOTES, normalized_prompt, "notes"

    async def suggest_attachment_update(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        attachment_id: str,
    ) -> AssistantReply | None:
        """Propose an approval-gated update from an indexed upload to relevant notes."""
        if self.retrieval_service is None:
            raise AssistantUnavailableError("Upload suggestions require the local retrieval model.")
        attachment = await self.workspace_service.get_attachment(
            session, user=user, workspace=workspace, attachment_id=attachment_id
        )
        if attachment.extraction_status != "indexed" or not attachment.revision_id:
            raise AssistantError(
                "Wait for this upload to finish indexing before requesting suggestions."
            )
        extraction = await session.scalar(
            select(ContentExtraction)
            .where(
                ContentExtraction.attachment_id == attachment.id,
                ContentExtraction.source_revision_id == attachment.revision_id,
                ContentExtraction.status == "indexed",
            )
            .order_by(ContentExtraction.completed_at.desc())
        )
        if extraction is None or not extraction.extracted_text.strip():
            raise AssistantError("This upload has no indexed text available for suggestions.")
        matches = await self.retrieval_service.retrieve_workspace(
            session,
            workspace_id=workspace.id,
            prompt=extraction.extracted_text[:12_000],
            limit=max(self.retrieval_limit * 3, 12),
            viewer_user_id=user.id,
            candidate_scope=attachment.knowledge_scope,
            scope_folder_id=attachment.scope_folder_id,
            note_only=True,
        )
        candidate_ids = list(
            dict.fromkeys(match.note_id for match in matches if match.note_id is not None)
        )[:3]
        if not candidate_ids:
            self._log("Upload suggestion found no match", workspace, user, attachment.id)
            return None
        prompt = (
            f"Review the uploaded file '{attachment.name}' against the candidate notes. "
            "Classify overlap as new, duplicate, supersedes, or conflict. Propose a complete "
            "updated version of exactly one candidate note only for new or superseding "
            "information. For duplicate or conflicting information, explain that in the "
            "proposal reason without silently choosing a winner. Cite the upload and target note."
        )
        self._log("Upload suggestion candidates selected", workspace, user, attachment.id)
        return await self.submit(
            session,
            user=user,
            workspace=workspace,
            prompt=prompt,
            note_ids=candidate_ids,
            attachment_ids=[attachment.id],
            grounding_scope="selected",
            explicit_route=AssistantRoute.UPDATE_NOTE.value,
        )

    async def suggest_attachment_updates(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        attachment_id: str,
        include_global: bool = False,
    ) -> list[AssistantReply]:
        """Create independent local-Qwen patch proposals for qualified note candidates."""
        if self.retrieval_service is None:
            raise AssistantUnavailableError("Upload suggestions require the local retrieval model.")
        attachment = await self.workspace_service.get_attachment(
            session, user=user, workspace=workspace, attachment_id=attachment_id
        )
        if attachment.extraction_status != "indexed" or not attachment.revision_id:
            raise AssistantError(
                "Wait for this upload to finish indexing before requesting suggestions."
            )
        extraction = await session.scalar(
            select(ContentExtraction)
            .where(
                ContentExtraction.attachment_id == attachment.id,
                ContentExtraction.source_revision_id == attachment.revision_id,
                ContentExtraction.status == "indexed",
            )
            .order_by(ContentExtraction.completed_at.desc())
        )
        if extraction is None:
            raise AssistantError("This upload has no indexed text available for suggestions.")
        upload_chunks = list(
            await session.scalars(
                select(ContentChunk)
                .where(ContentChunk.content_extraction_id == extraction.id)
                .order_by(ContentChunk.ordinal)
            )
        )
        if not upload_chunks:
            raise AssistantError("This upload has no indexed chunks available for suggestions.")
        candidate_scope = attachment.knowledge_scope
        scope_folder_id = attachment.scope_folder_id
        # Folder uploads are folder-only until the user explicitly asks to include global knowledge.
        if candidate_scope == "folder" and not include_global:
            candidate_scope = "folder_only"
        scores: dict[str, tuple[float, set[int]]] = {}
        for ordinal, chunk in enumerate(upload_chunks):
            matches = await self.retrieval_service.retrieve_workspace(
                session,
                workspace_id=workspace.id,
                prompt=chunk.search_text,
                limit=5,
                viewer_user_id=user.id,
                candidate_scope=candidate_scope,
                scope_folder_id=scope_folder_id,
                note_only=True,
            )
            for rank, match in enumerate(matches, start=1):
                if match.note_id is None:
                    continue
                score, coverage = scores.get(match.note_id, (0.0, set()))
                coverage.add(ordinal)
                scores[match.note_id] = (score + 1 / rank, coverage)
        # Evidence coverage prevents one generic phrase from proposing broad updates.
        candidates = [
            note_id
            for note_id, (_, coverage) in scores.items()
            if len(coverage) >= 2 or len(upload_chunks) == 1
        ]
        candidates.sort(
            key=lambda note_id: (len(scores[note_id][1]), scores[note_id][0]), reverse=True
        )
        candidates = candidates[:5]
        if not candidates:
            self._log("Upload chunk matching found no candidates", workspace, user, attachment.id)
            return []
        replies: list[AssistantReply] = []
        for note_id in candidates:
            prompt = (
                f"Judge whether '{attachment.name}' updates this one candidate note. Return no "
                "proposal for duplicate, conflict, or no_match. For an update, return exactly one "
                "update_note proposal with section-level patches, cited upload and note "
                "source_refs, "
                "and no full rewrite."
            )
            reply = await self.submit(
                session,
                user=user,
                workspace=workspace,
                prompt=prompt,
                note_ids=[note_id],
                attachment_ids=[attachment.id],
                grounding_scope="selected",
                explicit_route=AssistantRoute.UPDATE_NOTE.value,
                allow_no_change=True,
            )
            if reply.kind == "proposal":
                replies.append(reply)
        self._log("Upload chunk proposals created", workspace, user, attachment.id)
        return replies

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
    ) -> list[AssistantReply]:
        """Create one independently approvable update proposal for each selected note."""
        unique_note_ids = list(dict.fromkeys(note_ids))
        if not unique_note_ids:
            raise AssistantError("Select at least one note for this assistant action.")
        unique_source_note_ids = list(dict.fromkeys(source_note_ids or []))
        if len(unique_note_ids) + len(unique_source_note_ids) + len(attachment_ids or []) > 10:
            raise AssistantError("Select at most 10 sources per assistant request.")

        replies: list[AssistantReply] = []
        for note_id in unique_note_ids:
            replies.append(
                await self.submit(
                    session,
                    user=user,
                    workspace=workspace,
                    prompt=prompt,
                    note_ids=[note_id],
                    source_note_ids=unique_source_note_ids,
                    attachment_ids=attachment_ids,
                    grounding_scope="selected",
                    explicit_route=AssistantRoute.UPDATE_NOTE.value,
                )
            )
        self._log("Selected note updates proposed", workspace, user, workspace.id)
        return replies

    async def list_approvals(
        self, session: AsyncSession, *, workspace: Workspace
    ) -> list[ApprovalRequest]:
        return list(
            await session.scalars(
                select(ApprovalRequest)
                .where(ApprovalRequest.workspace_id == workspace.id)
                .order_by(ApprovalRequest.created_at.desc())
            )
        )

    async def recover_interrupted_approvals(
        self, session: AsyncSession, *, user: User, workspace: Workspace
    ) -> int:
        approvals = list(
            await session.scalars(
                select(ApprovalRequest).where(
                    ApprovalRequest.workspace_id == workspace.id,
                    ApprovalRequest.status == "executing",
                )
            )
        )
        if not approvals:
            return 0
        for approval in approvals:
            approval.status = "recovery_required"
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

    async def decide_approval(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        approval_id: str,
        approve: bool,
    ) -> ApprovalRequest:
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
        now = datetime.now(UTC)
        if not approve:
            approval.status = "rejected"
            approval.decided_by_user_id = user.id
            approval.decided_at = now
            await session.commit()
            self._log("Assistant proposal rejection completed", workspace, user, approval.id)
            return approval

        proposal = self._validated_stored_proposal(approval.proposal)
        create_parent_id = (
            approval.proposal.get("parent_id")
            if isinstance(approval.proposal.get("parent_id"), str)
            else None
        )
        create_knowledge_scope = (
            approval.proposal.get("knowledge_scope")
            if approval.proposal.get("knowledge_scope") in {"personal", "global"}
            else None
        )
        expected_revision_id = approval.expected_drive_revision_id
        if proposal.target_id and approval.expected_drive_revision_id:
            current = await self.workspace_service.get_note(
                session,
                user=user,
                workspace=workspace,
                note_id=proposal.target_id,
            )
            if current.revision_id != approval.expected_drive_revision_id:
                if current.revision_id is None:
                    raise AssistantConflictError(
                        "Drive cannot verify the current note version; refresh before retrying."
                    )
                proposal = self._merge_stale_section_patch_proposal(
                    proposal=proposal,
                    stored_proposal=approval.proposal,
                    current_content=current.content,
                )
                expected_revision_id = current.revision_id
                self._log("Stale section proposal merged", workspace, user, approval.id)

        approval.status = "executing"
        approval.decided_by_user_id = user.id
        approval.decided_at = now
        await session.commit()
        try:
            await self._execute(
                session,
                user=user,
                workspace=workspace,
                proposal=proposal,
                expected_revision_id=expected_revision_id,
                create_parent_id=create_parent_id,
                create_knowledge_scope=create_knowledge_scope,
            )
        except Exception:
            approval.status = "failed"
            await session.commit()
            self._log("Assistant proposal execution failed", workspace, user, approval.id)
            raise
        approval.status = "executed"
        await session.commit()
        self._log("Assistant proposal execution completed", workspace, user, approval.id)
        return approval

    async def _persist_result(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        conversation: AiConversation,
        run: AiRun,
        route: AssistantRoute,
        sources: list[GroundingSource],
        generated: GeneratedResult,
        response_mode: str = "notes",
        allow_no_change: bool = False,
        create_parent_id: str | None = None,
        create_knowledge_scope: str | None = None,
    ) -> AssistantReply:
        run.status = "completed"
        run.completed_at = datetime.now(UTC)
        run.result_metadata = dict(generated.metadata)
        selected_model = generated.metadata.get("model")
        if isinstance(selected_model, str):
            run.model = selected_model
        source_by_ref = {source.ref: source for source in sources}

        if route in READ_ROUTES:
            if generated.kind != "answer" or not generated.answer:
                raise GenerativeAiError("Groq did not return the requested answer.")
            citations: list[Citation] = []
            seen: set[str] = set()
            for value in generated.citations:
                source = source_by_ref.get(value.source_ref)
                if source is None:
                    raise GenerativeAiError("Groq cited an unknown source.")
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
            run.result_metadata = {
                **(run.result_metadata or {}),
                "citation_count": len(citations),
                "answer_characters": len(generated.answer),
                "response_mode": response_mode,
            }
            session.add(
                AiMessage(
                    conversation_id=conversation.id,
                    role="assistant",
                    content=generated.answer,
                )
            )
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
            )

        expected_operation = PROPOSAL_OPERATIONS.get(route)
        proposal = generated.proposal
        if allow_no_change and generated.kind == "answer" and not proposal:
            run.result_metadata = {**(run.result_metadata or {}), "judge_decision": "no_change"}
            session.add(
                AiMessage(
                    conversation_id=conversation.id,
                    role="assistant",
                    content=generated.answer or "",
                )
            )
            await session.commit()
            return AssistantReply(
                conversation.id, run.id, route.value, "no_match", generated.answer, (), None, None
            )
        if generated.kind != "proposal" or proposal is None or not expected_operation:
            raise GenerativeAiError("Groq did not return the requested proposal.")
        if proposal.operation != expected_operation:
            raise GenerativeAiError("Groq proposed an operation outside the requested action.")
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
                if create_parent_id is not None:
                    stored["parent_id"] = create_parent_id
                if create_knowledge_scope is not None:
                    stored["knowledge_scope"] = create_knowledge_scope
            if source:
                stored["before"] = {
                    "name": source.name,
                    "content": source.content,
                    "revision_id": source.revision_id,
                }
            approvals.append(
                ApprovalRequest(
                    workspace_id=workspace.id,
                    ai_run_id=run.id,
                    requested_by_user_id=user.id,
                    operation=individual_proposal.operation,
                    target_type="note" if individual_proposal.target_id else "workspace",
                    target_id=individual_proposal.target_id or workspace.id,
                    expected_drive_revision_id=source.revision_id if source else None,
                    proposal=stored,
                )
            )
            stored_proposals.append(stored)
        session.add_all(
            [
                *approvals,
                AiMessage(
                    conversation_id=conversation.id,
                    role="assistant",
                    content=proposal.preview,
                ),
            ]
        )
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
                )
            )
            if conversation is None:
                raise AssistantNotFoundError("Conversation not found.")
            return conversation
        conversation = AiConversation(
            workspace_id=workspace.id,
            created_by_user_id=user.id,
            title=prompt.strip()[:100] or "Assistant request",
        )
        session.add(conversation)
        await session.flush()
        return conversation

    async def _conversation_context(
        self, session: AsyncSession, conversation_id: str, *, route: AssistantRoute
    ) -> list[str]:
        """Return only route-compatible, bounded prior conversation context."""
        if route in {AssistantRoute.GENERAL_ANSWER, AssistantRoute.ANSWER_FROM_NOTES}:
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
        messages = list(
            await session.scalars(
                select(AiMessage)
                .where(AiMessage.conversation_id == conversation_id)
                .order_by(AiMessage.created_at.desc())
                .limit(message_limit)
            )
        )
        result: list[str] = []
        used = 0
        for message in reversed(messages):
            text = f"{message.role}: {message.content}"
            if used + len(text) > 12_000:
                continue
            result.append(text)
            used += len(text)
        return result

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
        require_indexed: bool = False,
    ) -> list[GroundingSource]:
        if grounding_scope == "workspace":
            return await self._workspace_sources(
                session, user=user, workspace=workspace, prompt=prompt
            )
        sources: list[GroundingSource] = []
        total = 0
        for index, note_id in enumerate(note_ids, start=1):
            note = await self.workspace_service.get_note(
                session, user=user, workspace=workspace, note_id=note_id
            )
            if require_indexed and note.extraction_status != "indexed":
                logger.info(
                    "Create source indexing pending workspace_id=%s actor_email=%s source_id=%s "
                    "source_type=note status=%s",
                    workspace.id,
                    user.email.casefold(),
                    note.id,
                    note.extraction_status or "unknown",
                )
                raise AssistantError(
                    f"{note.name} is still indexing. "
                    "Wait for indexing to finish before creating a note."
                )
            content = note.content or ""
            total += len(content)
            if total > self.max_context_characters:
                raise AssistantError("Selected note content exceeds the assistant context limit.")
            sources.append(
                GroundingSource(
                    ref=f"source-{index}",
                    note_id=note.id,
                    drive_file_id=note.drive_file_id,
                    name=note.name,
                    revision_id=note.revision_id,
                    content=content,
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
                raise AssistantError(
                    f"{unindexed_attachment.name} is still indexing. "
                    "Wait for indexing to finish before creating a note."
                )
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
                    )
                )
        return sources

    async def _workspace_sources(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        prompt: str,
    ) -> list[GroundingSource]:
        if self.retrieval_service is None:
            raise AssistantUnavailableError("Workspace grounding is unavailable on this server.")
        retrieved = await self.retrieval_service.retrieve_workspace(
            session,
            workspace_id=workspace.id,
            prompt=prompt,
            limit=self.retrieval_limit,
            viewer_user_id=user.id,
        )
        sources: list[GroundingSource] = []
        note_cache: dict[str, NoteView] = {}
        attachment_cache: dict[str, AttachmentView] = {}
        total = 0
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
            total += len(chunk.text)
            if total > self.max_context_characters:
                break
            sources.append(
                GroundingSource(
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
                )
            )
        if not sources:
            raise AssistantError("No current indexed workspace content matches this request.")
        return sources

    async def _rules(
        self,
        session: AsyncSession,
        *,
        workspace: Workspace,
        note_ids: list[str],
        operation: str,
    ) -> list[Rule]:
        collected: dict[str, Rule] = {}
        if note_ids:
            for note_id in note_ids:
                for rule in await self.workspace_service.resolve_rules(
                    session, workspace=workspace, note_id=note_id, operation=operation
                ):
                    collected[rule.id] = rule
        else:
            rules = await session.scalars(
                select(Rule)
                .where(
                    Rule.workspace_id == workspace.id,
                    Rule.enabled.is_(True),
                    Rule.scope_type == "global",
                    Rule.operation.in_([operation, "*"]),
                )
                .order_by(Rule.priority, Rule.created_at)
            )
            collected = {rule.id: rule for rule in rules}
        return list(collected.values())

    async def _combined_instructions(
        self, *, route: AssistantRoute, rules: list[Rule]
    ) -> list[str]:
        """Return model-ready policy for proposal generation.

        The database resolver establishes applicability and precedence.  The
        local model only consolidates the already ordered text for Groq.
        """
        if route not in {AssistantRoute.CREATE_NOTE, AssistantRoute.UPDATE_NOTE}:
            return [rule.instruction for rule in rules if rule.instruction.strip()]
        if not rules:
            return []
        if self.rule_combiner is None:
            raise AssistantUnavailableError("Local Qwen rule combiner is not configured.")
        candidates = [
            RuleForCombination(
                id=rule.id,
                version=rule.version,
                scope_type=rule.scope_type,
                priority=rule.priority,
                instruction=rule.instruction,
            )
            for rule in rules
            if rule.instruction.strip()
        ]
        character_count = sum(len(candidate.instruction) for candidate in candidates)
        if character_count > self.rule_context_characters:
            raise AssistantError("Applicable rules exceed the local Qwen context limit.")
        return await self.rule_combiner.combine_rules(operation=route.value, rules=candidates)

    async def _execute(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        proposal: GeneratedProposal,
        expected_revision_id: str | None = None,
        create_parent_id: str | None = None,
        create_knowledge_scope: str | None = None,
    ) -> None:
        if proposal.operation == "create_note":
            await self.workspace_service.create_note(
                session,
                user=user,
                workspace=workspace,
                name=proposal.name or "Untitled.md",
                content=proposal.content or "",
                parent_id=create_parent_id,
                knowledge_scope=create_knowledge_scope,
            )
        elif proposal.operation == "update_note" and proposal.target_id:
            content = proposal.content
            if proposal.patches:
                current = await self.workspace_service.get_note(
                    session, user=user, workspace=workspace, note_id=proposal.target_id
                )
                content = self._apply_section_patches(current.content or "", proposal.patches)
            await self.workspace_service.update_note(
                session,
                user=user,
                workspace=workspace,
                note_id=proposal.target_id,
                name=proposal.name,
                content=content,
                expected_revision_id=expected_revision_id,
            )
        elif proposal.operation == "trash_note" and proposal.target_id:
            await self.workspace_service.set_note_trashed(
                session,
                user=user,
                workspace=workspace,
                note_id=proposal.target_id,
                trashed=True,
            )
        elif proposal.operation == "create_topic":
            await self.workspace_service.create_topic(
                session,
                user=user,
                workspace=workspace,
                name=proposal.name or "Untitled topic",
            )
        elif proposal.operation == "assign_tags" and proposal.target_id:
            await self.workspace_service.set_note_tags(
                session,
                user=user,
                workspace=workspace,
                note_id=proposal.target_id,
                tag_ids=list(proposal.tag_ids),
            )
        else:
            raise AssistantError("The approved proposal is not executable.")

    @staticmethod
    def _validate_proposal(
        proposal: GeneratedProposal,
        selected_ids: set[str],
        sources_by_ref: dict[str, GroundingSource] | None = None,
    ) -> None:
        if proposal.operation in {"update_note", "trash_note", "assign_tags"}:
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
        if proposal.operation == "create_topic" and not proposal.name:
            raise GenerativeAiError("A topic proposal requires a name.")
        if proposal.operation == "assign_tags" and not proposal.tag_ids:
            raise GenerativeAiError("A tag proposal requires at least one tag ID.")
        if proposal.operation == "update_note" and not proposal.source_refs:
            raise GenerativeAiError("A note update proposal requires supporting citations.")
        if sources_by_ref and any(ref not in sources_by_ref for ref in proposal.source_refs):
            raise GenerativeAiError("Groq cited an unknown source in a proposal.")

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
                {"section": patch.section, "operation": patch.operation, "content": patch.content}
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
        allowed = {"create_note", "update_note", "trash_note", "create_topic", "assign_tags"}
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
                    str(item["section"]), str(item["operation"]), str(item.get("content", ""))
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
        """Apply validated Markdown heading patches without allowing arbitrary document edits."""
        result = content
        for patch in patches:
            heading = re.escape(patch.section.strip().lstrip("#").strip())
            pattern = re.compile(rf"(?ms)^(?P<header>#+\s+{heading}\s*)$.*?(?=^#\s|\Z)")
            match = pattern.search(result)
            if patch.operation == "add":
                if match is not None:
                    raise AssistantConflictError("A proposed target section already exists.")
                suffix = "\n\n" if result.strip() else ""
                title = patch.section.lstrip("#").strip()
                result = f"{result.rstrip()}{suffix}# {title}\n{patch.content.strip()}\n"
            elif match is None:
                raise AssistantConflictError("A proposed target section no longer exists.")
            elif patch.operation == "remove":
                result = result[: match.start()] + result[match.end() :]
            else:
                replacement = f"{match.group('header')}\n{patch.content.strip()}\n"
                result = result[: match.start()] + replacement + result[match.end() :]
        return result.strip() + "\n"

    @staticmethod
    def _merge_stale_section_patch_proposal(
        *,
        proposal: GeneratedProposal,
        stored_proposal: dict[str, object],
        current_content: str | None,
    ) -> GeneratedProposal:
        """Rebase only independent section patches onto a newer Drive revision."""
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
            base_section = AssistantService._section_snapshot(base_content, patch.section)
            current_section = AssistantService._section_snapshot(current_content, patch.section)
            if patch.operation == "add":
                unchanged = base_section is None and current_section is None
            else:
                unchanged = base_section is not None and current_section == base_section
            if not unchanged:
                raise AssistantConflictError(
                    "A proposed target section changed after this proposal was created."
                )
        return replace(
            proposal,
            content=AssistantService._apply_section_patches(current_content, proposal.patches),
            patches=(),
        )

    @staticmethod
    def _section_snapshot(content: str, section: str) -> str | None:
        heading = re.escape(section.strip().lstrip("#").strip())
        pattern = re.compile(rf"(?ms)^#+\s+{heading}\s*$.*?(?=^#\s|\Z)")
        match = pattern.search(content)
        return match.group(0) if match else None

    @staticmethod
    def _log(message: str, workspace: Workspace, user: User, item_id: str) -> None:
        logger.info(
            "%s workspace_id=%s actor_email=%s item_id=%s",
            message,
            workspace.id,
            user.email.strip().casefold(),
            item_id,
        )
