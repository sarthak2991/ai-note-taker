import hashlib
import logging
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import (
    AiConversation,
    AiMessage,
    AiRun,
    ApprovalRequest,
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
)
from ai_notes.services.ai_credentials import AiCredentialService
from ai_notes.services.assistant_router import AssistantQueryRouter, AssistantRoute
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


class AssistantService:
    def __init__(
        self,
        *,
        workspace_service: WorkspaceService,
        provider: GenerativeAiProvider,
        router: AssistantQueryRouter | None = None,
        credential_service: AiCredentialService | None = None,
        max_context_characters: int = 120_000,
        retrieval_service: RetrievalService | None = None,
        retrieval_limit: int = 8,
    ) -> None:
        self.workspace_service = workspace_service
        self.provider = provider
        self.router = router or AssistantQueryRouter()
        self.credential_service = credential_service
        self.max_context_characters = max_context_characters
        self.retrieval_service = retrieval_service
        self.retrieval_limit = retrieval_limit

    async def submit(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        prompt: str,
        note_ids: list[str],
        attachment_ids: list[str] | None = None,
        grounding_scope: str = "selected",
        explicit_route: str | None = None,
        conversation_id: str | None = None,
    ) -> AssistantReply:
        route = self.router.route(prompt, explicit_route)
        if route == AssistantRoute.UNSUPPORTED:
            raise AssistantError("This assistant action is not supported.")
        if grounding_scope not in {"selected", "workspace"}:
            raise AssistantError("Grounding scope must be selected or workspace.")
        if grounding_scope == "workspace" and route not in READ_ROUTES:
            raise AssistantError("Workspace grounding is available only for read-only requests.")
        unique_note_ids = list(dict.fromkeys(note_ids))
        unique_attachment_ids = list(dict.fromkeys(attachment_ids or []))
        if len(unique_note_ids) + len(unique_attachment_ids) > 10:
            raise AssistantError("Select at most 10 sources per assistant request.")
        if (
            grounding_scope == "selected"
            and route in READ_ROUTES
            and not (unique_note_ids or unique_attachment_ids)
        ):
            raise AssistantError(
                "Select at least one note or attachment for this assistant action."
            )
        if route in {
            AssistantRoute.UPDATE_NOTE,
            AssistantRoute.TRASH_NOTE,
            AssistantRoute.ORGANIZE_NOTES,
        } and not unique_note_ids:
            raise AssistantError("Select at least one note for this assistant action.")

        conversation = await self._conversation(
            session,
            user=user,
            workspace=workspace,
            conversation_id=conversation_id,
            prompt=prompt,
        )
        sources = await self._sources(
            session,
            user=user,
            workspace=workspace,
            note_ids=unique_note_ids,
            attachment_ids=unique_attachment_ids,
            prompt=prompt,
            grounding_scope=grounding_scope,
        )
        rules = await self._rules(
            session, workspace=workspace, note_ids=unique_note_ids, operation=route.value
        )
        denied = [rule for rule in rules if rule.effect == "deny"]
        if denied:
            raise AssistantError("This action is denied by an applicable workspace rule.")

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
        references.extend(
            {"rule_id": rule.id, "rule_version": rule.version} for rule in rules
        )
        references.append({"grounding_scope": grounding_scope})
        run = AiRun(
            workspace_id=workspace.id,
            conversation_id=conversation.id,
            requested_by_user_id=user.id,
            operation=route.value,
            status="running",
            provider=self.provider.provider_name,
            model=self.provider.model,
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
            generated = await self.provider.generate(
                prompt=prompt,
                route=route,
                sources=sources,
                instructions=[rule.instruction for rule in rules if rule.effect != "allow"],
                safety_identifier=hashlib.sha256(user.id.encode()).hexdigest(),
                api_key=(
                    await self.credential_service.groq_key(session, user=user)
                    if self.credential_service
                    else None
                ),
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
        if proposal.target_id and approval.expected_drive_revision_id:
            current = await self.workspace_service.get_note(
                session,
                user=user,
                workspace=workspace,
                note_id=proposal.target_id,
            )
            if current.revision_id != approval.expected_drive_revision_id:
                raise AssistantConflictError(
                    "The target note changed after this proposal was created."
                )

        approval.status = "executing"
        approval.decided_by_user_id = user.id
        approval.decided_at = now
        await session.commit()
        try:
            await self._execute(
                session, user=user, workspace=workspace, proposal=proposal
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
            )

        expected_operation = PROPOSAL_OPERATIONS.get(route)
        proposal = generated.proposal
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
            source = next(
                (value for value in sources if value.note_id == proposal.target_id), None
            )
            if source is None:
                raise GenerativeAiError("Groq targeted a note outside the selected context.")
        stored = self._proposal_dict(proposal)
        if source:
            stored["before"] = {
                "name": source.name,
                "content": source.content,
                "revision_id": source.revision_id,
            }
        run.result_metadata = {
            **(run.result_metadata or {}),
            "proposal_operation": proposal.operation,
        }
        approval = ApprovalRequest(
            workspace_id=workspace.id,
            ai_run_id=run.id,
            requested_by_user_id=user.id,
            operation=proposal.operation,
            target_type="note" if proposal.target_id else "workspace",
            target_id=proposal.target_id or workspace.id,
            expected_drive_revision_id=source.revision_id if source else None,
            proposal=stored,
        )
        session.add_all(
            [
                approval,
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
            approval.id,
            stored,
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
                select(Rule).where(
                    Rule.workspace_id == workspace.id,
                    Rule.enabled.is_(True),
                    Rule.scope_type == "global",
                    Rule.operation.in_([operation, "*"]),
                )
            )
            collected = {rule.id: rule for rule in rules}
        return list(collected.values())

    async def _execute(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        proposal: GeneratedProposal,
    ) -> None:
        if proposal.operation == "create_note":
            await self.workspace_service.create_note(
                session,
                user=user,
                workspace=workspace,
                name=proposal.name or "Untitled.md",
                content=proposal.content or "",
            )
        elif proposal.operation == "update_note" and proposal.target_id:
            await self.workspace_service.update_note(
                session,
                user=user,
                workspace=workspace,
                note_id=proposal.target_id,
                name=proposal.name,
                content=proposal.content,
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
        }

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
        )
        selected_ids = {proposal.target_id} if proposal.target_id else set()
        AssistantService._validate_proposal(proposal, selected_ids)
        return proposal

    @staticmethod
    def _log(message: str, workspace: Workspace, user: User, item_id: str) -> None:
        logger.info(
            "%s workspace_id=%s actor_email=%s item_id=%s",
            message,
            workspace.id,
            user.email.strip().casefold(),
            item_id,
        )
