"""Proposal-only Add-to-Notes orchestration over encrypted host-selected sessions."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import ApprovalRequest, User, Workspace
from ai_notes.integrations.generative_ai import GenerativeAiError, GroundingSource
from ai_notes.services.assistant import AssistantReply, AssistantService
from ai_notes.services.mcp_add_sessions import McpAddSessionService
from ai_notes.services.retrieval import RetrievedChunk, map_update_chunks
from ai_notes.services.workspace import NoteView, WorkspaceItemNotFoundError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AddToNotesProposalResult:
    session_id: str
    proposals: tuple[AssistantReply, ...]


class AddToNotesService:
    """Create persisted update proposals only; approval and Drive execution stay unavailable."""

    def __init__(self, *, sessions: McpAddSessionService, assistant: AssistantService) -> None:
        self._sessions = sessions
        self._assistant = assistant

    async def propose(
        self,
        session: AsyncSession,
        *,
        workspace: Workspace,
        user: User,
        session_id: str,
        instruction: str | None,
        target_note_ids: list[str] | None = None,
    ) -> AddToNotesProposalResult:
        targets = list(dict.fromkeys(target_note_ids or []))
        if len(targets) > 10:
            raise ValueError("add_to_notes_target_limit")
        if targets:
            await self._assistant._ensure_update_inputs_current(
                session, user=user, workspace=workspace, note_ids=targets
            )
        selected = await self._sessions.read_content(
            session, workspace=workspace, user=user, session_id=session_id
        )
        original_sources = [
            GroundingSource(
                ref=f"host-session-{session_id}-{index}",
                note_id=None,
                attachment_id=None,
                drive_file_id="mcp-host-selected-content",
                name=item.source_label[:255] or "Host-selected content",
                revision_id=session_id,
                source_type="host_selected_content",
                content=(
                    f"Question:\n{item.question}\n\nAnswer:\n{item.answer}"
                    if item.question is not None and item.answer is not None
                    else item.content
                ),
            )
            for index, item in enumerate(selected, start=1)
        ]
        prompt = (instruction or "").strip()
        if not prompt:
            prompt = (
                "Use the supplied conversation content and indexed document evidence to update "
                "the most appropriate notes. Preserve unrelated content."
            )
        extract_context = getattr(self._assistant, "extract_update_context", None)
        item_contents: tuple[tuple[str, str, tuple[str, ...]], ...] = ()
        if callable(extract_context):
            extracted = await extract_context(
                session,
                user=user,
                workspace=workspace,
                prompt=prompt,
                additional_sources=original_sources,
            )
            item_contents = extracted.item_contents
            expected_refs = [source.ref for source in original_sources]
            extracted_refs = [item_ref for item_ref, _, _ in item_contents]
            if len(extracted_refs) != len(expected_refs) or set(extracted_refs) != set(expected_refs):
                raise GenerativeAiError(
                    "Update item extraction returned mismatched item references."
                )
            has_destinations = any(names for _, _, names in item_contents)
            if has_destinations and targets:
                raise ValueError("add_to_notes_destination_conflict")
        else:
            raise ValueError("add_to_notes_extraction_unavailable")

        # From this point onward, only cleaned extraction output enters chunking,
        # retrieval, mapping, or proposal provider context. Original content stays
        # in the encrypted session used by the viewer and provenance flow.
        original_by_ref = {source.ref: source for source in original_sources}
        sources = [
            replace(original_by_ref[item_ref], content=content)
            for item_ref, content, _ in item_contents
            if content.strip() and item_ref in original_by_ref
        ]
        source_by_ref = {source.ref: source for source in sources}

        def prompt_for_items(items: list[tuple[str, str, tuple[str, ...]]]) -> str:
            prompt_blocks = [prompt]
            for item_ref, content, _ in items:
                if content:
                    prompt_blocks.append(f"EXTRACTED UPDATE CONTENT ({item_ref}):\n{content}")
            return "\n\n".join(prompt_blocks)

        proposals: list[AssistantReply] = []
        if targets:
            all_items = [item for item in item_contents if item[1].strip()]
            grouped_prompt = prompt_for_items(all_items) if all_items else prompt
            if all_items:
                proposals = await self._assistant.submit_note_updates(
                    session,
                    user=user,
                    workspace=workspace,
                    prompt=grouped_prompt,
                    note_ids=targets,
                    additional_sources=sources,
                    defer_conversation_persistence=True,
                )
        elif item_contents:
            named_groups: dict[str, list[tuple[str, str, tuple[str, ...]]]] = {}
            group_names: dict[str, str] = {}
            unnamed_items: list[tuple[str, str, tuple[str, ...]]] = []
            for item in item_contents:
                _, _, names = item
                if not item[1].strip():
                    continue
                if not names:
                    unnamed_items.append(item)
                    continue
                for destination_name in names:
                    key = _normalize_note_match_text(destination_name)
                    group_names.setdefault(key, destination_name.strip())
                    named_groups.setdefault(key, []).append(item)
            if len(named_groups) > 10:
                raise ValueError("add_to_notes_target_limit")
            note_list = getattr(self._assistant.workspace_service, "list_notes", None)
            if not callable(note_list):
                raise ValueError("add_to_notes_target_not_found")
            notes = await note_list(session, user=user, workspace=workspace)
            existing_target_ids: list[str] = []
            for key in named_groups:
                matches = [note for note in notes if _normalize_note_match_text(note.name) == key]
                if len(matches) > 1:
                    raise ValueError("add_to_notes_target_ambiguous")
                existing_target_ids.extend(note.id for note in matches)
            mapped_by_note: dict[str, tuple[NoteView, list[RetrievedChunk]]] = {}
            unmapped_chunks: list[RetrievedChunk] = []
            if unnamed_items:
                mapped_by_note, unmapped_chunks = await self._map_unnamed_items(
                    session,
                    workspace=workspace,
                    user=user,
                    items=unnamed_items,
                    sources_by_ref=source_by_ref,
                )
            all_existing_target_ids = list(dict.fromkeys([
                *targets,
                *existing_target_ids,
                *mapped_by_note.keys(),
            ]))
            if unmapped_chunks:
                all_existing_target_ids.extend(
                    note.id for note in notes
                    if _normalize_note_match_text(note.name) == "general"
                    and note.id not in all_existing_target_ids
                )
            if all_existing_target_ids:
                await self._assistant._ensure_update_inputs_current(
                    session, user=user, workspace=workspace,
                    note_ids=all_existing_target_ids,
                )
            for key, typed_items in named_groups.items():
                destination_name = group_names[key]
                group_sources = [
                    source_by_ref[item_ref]
                    for item_ref, _, _ in typed_items
                    if item_ref in source_by_ref
                ]
                group_prompt = prompt_for_items(typed_items)
                matches = [
                    note
                    for note in notes
                    if _normalize_note_match_text(note.name) == key
                ]
                if len(matches) > 1:
                    raise ValueError("add_to_notes_target_ambiguous")
                if matches:
                    proposals.extend(
                        await self._assistant.submit_note_updates(
                            session,
                            user=user,
                            workspace=workspace,
                            prompt=group_prompt,
                            note_ids=[matches[0].id],
                            additional_sources=group_sources,
                            defer_conversation_persistence=True,
                        )
                    )
                elif key == "general" and destination_name.casefold() == "general":
                    submit_general = getattr(self._assistant, "submit_general_update", None)
                    if not callable(submit_general):
                        raise ValueError("add_to_notes_target_not_found")
                    proposals.extend(
                        await submit_general(
                            session,
                            user=user,
                            workspace=workspace,
                            prompt=group_prompt,
                            additional_sources=group_sources,
                        )
                    )
                else:
                    submit_named_create = getattr(self._assistant, "submit_named_create", None)
                    if not callable(submit_named_create):
                        raise ValueError("add_to_notes_target_not_found")
                    proposals.append(
                        await submit_named_create(
                            session,
                            user=user,
                            workspace=workspace,
                            prompt=group_prompt,
                            name=destination_name,
                            additional_sources=group_sources,
                            defer_conversation_persistence=True,
                        )
                    )
            if unnamed_items:
                mapped_notes = {
                    note_id: value[0]
                    for note_id, value in mapped_by_note.items()
                }
                for note_id, (note, chunks) in mapped_by_note.items():
                    note_sources = self._sources_for_chunks(chunks, source_by_ref)
                    proposals.extend(
                        await self._assistant.submit_note_updates(
                            session,
                            user=user,
                            workspace=workspace,
                            prompt=prompt,
                            note_ids=[note_id],
                            additional_sources=note_sources,
                            defer_conversation_persistence=True,
                        )
                    )
                if unmapped_chunks:
                    route = getattr(self._assistant, "route_unmapped_update_chunks", None)
                    if not callable(route):
                        raise ValueError("add_to_notes_unmapped_routing_unavailable")
                    allowed_notes = [
                        (note_id, note.name) for note_id, note in mapped_notes.items()
                    ]
                    assignments = await route(
                        session,
                        user=user,
                        workspace=workspace,
                        prompt=prompt,
                        chunks=[(chunk.chunk_id, chunk.text) for chunk in unmapped_chunks],
                        allowed_notes=allowed_notes,
                    )
                    routed_chunks: dict[str, list[RetrievedChunk]] = {}
                    for chunk in unmapped_chunks:
                        routed_chunks.setdefault(assignments[chunk.chunk_id], []).append(chunk)
                    for destination_id, chunks in routed_chunks.items():
                        routed_sources = self._sources_for_chunks(chunks, source_by_ref)
                        routed_prompt = prompt
                        if destination_id == "General":
                            submit_general = getattr(
                                self._assistant, "submit_general_update", None
                            )
                            if not callable(submit_general):
                                raise ValueError("add_to_notes_target_not_found")
                            proposals.extend(
                                await submit_general(
                                    session,
                                    user=user,
                                    workspace=workspace,
                                    prompt=routed_prompt,
                                    additional_sources=routed_sources,
                                    defer_conversation_persistence=True,
                                )
                            )
                        else:
                            note = mapped_notes.get(destination_id)
                            if note is None:
                                raise ValueError("add_to_notes_unmapped_destination_invalid")
                            proposals.extend(
                                await self._assistant.submit_note_updates(
                                    session,
                                    user=user,
                                    workspace=workspace,
                                    prompt=routed_prompt,
                                    note_ids=[destination_id],
                                    additional_sources=routed_sources,
                                    defer_conversation_persistence=True,
                                )
                            )
        else:
            proposals = []
        approval_ids = [proposal.approval_id for proposal in proposals if proposal.approval_id]
        if approval_ids and session is not None:
            approvals = list(
                await session.scalars(
                    select(ApprovalRequest).where(ApprovalRequest.id.in_(approval_ids))
                )
            )
            for approval in approvals:
                approval.mcp_add_session_id = session_id
        logger.info(
            "MCP update proposals created workspace_id=%s actor_email=%s session_id=%s proposal_count=%s",
            workspace.id,
            user.email.strip().casefold(),
            session_id,
            len(proposals),
        )
        return AddToNotesProposalResult(session_id=session_id, proposals=tuple(proposals))

    async def _map_unnamed_items(
        self,
        session: AsyncSession,
        *,
        workspace: Workspace,
        user: User,
        items: list[tuple[str, str, tuple[str, ...]]],
        sources_by_ref: dict[str, GroundingSource],
    ) -> tuple[
        dict[str, tuple[NoteView, list[RetrievedChunk]]],
        list[RetrievedChunk],
    ]:
        retrieval = getattr(self._assistant, "retrieval_service", None)
        if retrieval is None:
            raise ValueError("add_to_notes_workspace_mapping_unavailable")
        document_chunks: list[RetrievedChunk] = []
        for item_ref, content, _ in items:
            source = sources_by_ref.get(item_ref)
            if source is None:
                continue
            parts = [part.strip() for part in re.split(r"\n{2,}", content) if part.strip()]
            for part_index, part in enumerate(parts or [content.strip()], start=1):
                document_chunks.append(
                    RetrievedChunk(
                        chunk_id=f"{item_ref}-clean-part-{part_index}",
                        note_id=None,
                        attachment_id=None,
                        source_type="mcp_cleaned_update_content",
                        drive_file_id=source.drive_file_id,
                        name=source.name,
                        revision_id=source.revision_id or "host-content",
                        text=part,
                        section_path=(),
                        line_start=None,
                        line_end=None,
                        embedding=retrieval.encode_query(part),
                    )
                )
        if not document_chunks:
            return {}, []
        candidate_chunks: dict[str, RetrievedChunk] = {}
        verified_note_ids: set[str] = set()
        for document_chunk in document_chunks:
            retrieved = await retrieval.retrieve_workspace(
                session,
                workspace_id=workspace.id,
                prompt=document_chunk.text,
                limit=max(8, getattr(self._assistant, "retrieval_limit", 8)),
                viewer_user_id=user.id,
                note_only=True,
            )
            for candidate in retrieved:
                if not candidate.note_id:
                    continue
                if candidate.note_id in verified_note_ids:
                    candidate_chunks[candidate.chunk_id] = candidate
                    continue
                try:
                    await self._assistant.workspace_service.get_note(
                        session,
                        user=user,
                        workspace=workspace,
                        note_id=candidate.note_id,
                    )
                except WorkspaceItemNotFoundError:
                    continue
                verified_note_ids.add(candidate.note_id)
                candidate_chunks[candidate.chunk_id] = candidate
        mappings = map_update_chunks(document_chunks, list(candidate_chunks.values()))
        mappings_by_source: dict[str, list[RetrievedChunk]] = {}
        chunks_by_note: dict[str, list[RetrievedChunk]] = {}
        for mapping in mappings:
            mappings_by_source.setdefault(mapping.document_chunk.chunk_id, []).append(
                mapping.note_chunk
            )
            chunks_by_note.setdefault(mapping.note_chunk.note_id or "", []).append(
                mapping.document_chunk
            )
        notes_by_id: dict[str, NoteView] = {}
        for note_id in chunks_by_note:
            if not note_id:
                continue
            try:
                notes_by_id[note_id] = await self._assistant.workspace_service.get_note(
                    session,
                    user=user,
                    workspace=workspace,
                    note_id=note_id,
                )
            except WorkspaceItemNotFoundError:
                continue
        mapped: dict[str, tuple[NoteView, list[RetrievedChunk]]] = {}
        for note_id, chunks in chunks_by_note.items():
            note = notes_by_id.get(note_id)
            if note is not None:
                mapped[note_id] = (
                    note,
                    list({chunk.chunk_id: chunk for chunk in chunks}.values()),
                )
        unmapped = [
            chunk for chunk in document_chunks if not mappings_by_source.get(chunk.chunk_id)
        ]
        return mapped, unmapped

    @staticmethod
    def _sources_for_chunks(
        chunks: list[RetrievedChunk], sources_by_ref: dict[str, GroundingSource]
    ) -> list[GroundingSource]:
        by_source: dict[str, list[str]] = {}
        for chunk in chunks:
            source_ref, separator, _ = chunk.chunk_id.rpartition("-clean-part-")
            if separator and source_ref in sources_by_ref:
                by_source.setdefault(source_ref, []).append(chunk.text)
        return [
            replace(sources_by_ref[source_ref], content="\n\n".join(dict.fromkeys(parts)))
            for source_ref, parts in by_source.items()
        ]


def _normalize_note_match_text(value: str) -> str:
    return " ".join(value.casefold().split())
