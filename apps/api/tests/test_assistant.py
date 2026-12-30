import json
import math
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi import HTTPException, status
from starlette.requests import Request
from langchain_openai import ChatOpenAI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.core.security import InvalidSessionTokenError, TokenCipher
from ai_notes.api.dependencies import (
    AuthContext,
    get_assistant_service,
    get_auth_context,
    get_session,
)
from ai_notes.main import create_app
from ai_notes.api.routes.assistant import (
    AssistantRequest,
    AssistantResponse,
    _assistant_event_stream,
    _claim_request_replay,
    _complete_request_replay,
    _raise_api_error,
)
from ai_notes.api.errors import public_http_exception_handler
from ai_notes.db.models import (
    AiConversation,
    AiProviderCredential,
    AiRun,
    ApprovalExecution,
    ApprovalRequest,
    AssistantRequestReplay,
    Base,
    ChunkCard,
    ContentChunk,
    ContentEmbedding,
    NoteConversationLink,
    OperationalEvent,
    User,
    Workspace,
)
from ai_notes.integrations.generative_ai import (
    COMBINED_ANSWER_SYSTEM_PROMPT,
    CREATE_NOTE_SYSTEM_PROMPT,
    GENERAL_ANSWER_SYSTEM_PROMPT,
    GROUNDED_ANSWER_SYSTEM_PROMPT,
    MERGE_NOTE_SYSTEM_PROMPT,
    UPDATE_NOTE_SYSTEM_PROMPT,
    BestFitGenerativeAiProvider,
    GeneratedCitation,
    GeneratedProposal,
    GeneratedResult,
    GenerativeAiAuthenticationError,
    GenerativeAiError,
    GroqChatProvider,
    GroundingSource,
    SectionPatch,
    assistant_system_prompt,
)
from ai_notes.integrations.langchain_models import LangChainModelConfig
from ai_notes.integrations.langchain_provider import LangChainGenerativeAiProvider
from ai_notes.services.ai_credentials import AiCredentialService
from ai_notes.services.assistant_prompts import build_legacy_messages
from ai_notes.services.assistant import (
    AssistantReply,
    AssistantIndexingError,
    _AuditedProvider,
    AssistantCapacityError,
    AssistantConflictError,
    AssistantError,
    NoWorkspaceEvidenceError,
    AssistantService,
    AssistantUnavailableError,
    Citation,
    MissingSupportingCitationsError,
    UpdateTargetContext,
    _format_chunk_grounding_content,
)
from ai_notes.services.assistant_routes import AssistantRoute
from ai_notes.services.retrieval_strategy import RetrievalStrategy
from ai_notes.services.chunk_cards import CardContextBuilder
from ai_notes.services.provider_quota import (
    ProviderQuotaService,
    ProviderQuotaUnavailableError,
    QuotaReservation,
)
from ai_notes.services.retrieval import RetrievedChunk, map_update_chunks
from ai_notes.services.workspace import (
    AttachmentView,
    NoteView,
    WorkspaceItemNotFoundError,
    WorkspaceService,
)
from ai_notes.services.mcp_add_sessions import McpAddSessionService, SelectedContent


def test_create_and_update_chunk_grounding_uses_direct_chunk_fields() -> None:
    assert _format_chunk_grounding_content(
        description="Launch decision summary",
        text="Approve the launch.",
    ) == "Chunk description: Launch decision summary\n\nOriginal text:\nApprove the launch."


def test_update_proposal_without_supporting_citations_is_rejected() -> None:
    proposal = GeneratedProposal(
        operation="update_note",
        target_id="note-1",
        name=None,
        content="A changed note body.",
        tag_ids=(),
        preview="Update the note.",
        reason="The source supports this change.",
    )

    with pytest.raises(MissingSupportingCitationsError):
        AssistantService._validate_proposal(proposal, {"note-1"})

    cited_proposal = GeneratedProposal(
        operation="update_note",
        target_id="note-1",
        name=None,
        content="A changed note body.",
        tag_ids=(),
        preview="Update the note.",
        reason="The source supports this change.",
        source_refs=("source-1",),
    )
    AssistantService._validate_proposal(cited_proposal, {"note-1"})


@pytest.mark.anyio
async def test_missing_update_citations_map_to_safe_public_error() -> None:
    with pytest.raises(MissingSupportingCitationsError) as caught:
        AssistantService._validate_proposal(
            GeneratedProposal(
                operation="update_note",
                target_id="note-1",
                name=None,
                content="A changed note body.",
                tag_ids=(),
                preview="Update the note.",
                reason="The source supports this change.",
            ),
            {"note-1"},
        )

    with pytest.raises(HTTPException) as mapped:
        _raise_api_error(caught.value)

    assert mapped.value.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert mapped.value.detail["code"] == "missing_supporting_citations"

    request = Request({"type": "http", "method": "POST", "headers": [], "path": "/assistant"})
    request.state.request_id = "request-citations"
    response = await public_http_exception_handler(request, mapped.value)

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert json.loads(response.body) == {
        "code": "missing_supporting_citations",
        "message": "The note was not changed because this update could not be verified. Retry the update.",
        "request_id": "request-citations",
    }


class FakeWorkspaceService:
    def __init__(self) -> None:
        self.revision = "revision-1"
        self.content = "# Plan\nShip the assistant."
        self.note_extraction_status = "indexed"
        self.attachment_mime_type = "application/pdf"
        self.executed: list[tuple[str, object]] = []
        self.rules: list[object] = []
        self.rules_file: str | None = None
        self.get_note_calls: list[str] = []
        self.not_found_note_ids: set[str] = set()
        self.update_grounding_calls: list[str] = []
        self.conversation_messages: dict[str, list[str]] = {}

    async def get_note(self, *_: object, note_id: str, **__: object) -> NoteView:
        self.get_note_calls.append(note_id)
        if note_id in self.not_found_note_ids:
            raise WorkspaceItemNotFoundError("Note not found.")
        return NoteView(
            id=note_id,
            drive_file_id=f"drive-{note_id}",
            name="Plan.md",
            mime_type="text/markdown",
            parent_ids=("root",),
            trashed=False,
            modified_at=datetime.now(UTC),
            revision_id=self.revision,
            content=self.content,
            extraction_status=self.note_extraction_status,
        )

    async def get_note_update_grounding(self, *_: object, note_id: str, **__: object) -> NoteView:
        self.update_grounding_calls.append(note_id)
        return NoteView(
            id=note_id,
            drive_file_id=f"drive-{note_id}",
            name="Plan.md",
            mime_type="text/markdown",
            parent_ids=("root",),
            trashed=False,
            modified_at=datetime.now(UTC),
            revision_id=self.revision,
            content=self.content,
            extraction_status=self.note_extraction_status,
        )

    async def get_attachment(self, *_: object, attachment_id: str, **__: object) -> AttachmentView:
        return AttachmentView(
            id=attachment_id,
            drive_file_id=f"drive-{attachment_id}",
            name="Meeting notes",
            mime_type=self.attachment_mime_type,
            trashed=False,
            modified_at=datetime.now(UTC),
            revision_id="attachment-revision-1",
            extraction_status="indexed",
        )

    async def get_attachment_bytes(self, *_: object, attachment_id: str, **__: object) -> tuple[AttachmentView, bytes]:
        return await self.get_attachment(attachment_id=attachment_id), b"\x89PNG\r\n\x1a\n"

    async def ensure_attachment_ingestion(
        self, *_: object, attachment_id: str, **__: object
    ) -> AttachmentView:
        return await self.get_attachment(attachment_id=attachment_id)

    async def ensure_note_ingestion(
        self, *_: object, note_id: str, **__: object
    ) -> NoteView:
        return await self.get_note(note_id=note_id)

    async def record_conversation_message(
        self, *_: object, conversation_id: str, role: str, content: str, **__: object
    ) -> None:
        self.conversation_messages.setdefault(conversation_id, []).append(f"{role}: {content}")

    async def read_conversation_context(
        self, *_: object, conversation_id: str, message_limit: int, **__: object
    ) -> list[str]:
        return self.conversation_messages.get(conversation_id, [])[-message_limit:]

    async def link_conversation_to_note(self, *_: object, **__: object) -> None:
        return None

    async def resolve_rules(self, *_: object, **__: object) -> list[object]:
        return self.rules

    async def get_rules_file(self, *_: object, **__: object) -> str | None:
        return self.rules_file

    async def update_note(
        self, *_: object, note_id: str, content: str | None, **__: object
    ) -> NoteView:
        self.executed.append(("update_note", (note_id, content)))
        return await self.get_note(note_id=note_id)

    async def create_note(self, *_: object, name: str, content: str, **__: object) -> NoteView:
        self.executed.append(("create_note", (name, content)))
        return NoteView(
            id="created-note",
            drive_file_id="drive-created-note",
            name=name,
            mime_type="text/markdown",
            parent_ids=("root",),
            trashed=False,
            modified_at=datetime.now(UTC),
            revision_id="created-revision",
            content=content,
            extraction_status="indexed",
        )

    async def set_note_trashed(self, *_: object, note_id: str, **__: object) -> None:
        self.executed.append(("trash_note", note_id))

    async def create_topic(self, *_: object, name: str, **__: object) -> None:
        self.executed.append(("create_topic", name))


@pytest.mark.anyio
async def test_update_preflight_queues_all_stale_inputs_before_raising_aggregate_error() -> None:
    class Workspace:
        def __init__(self) -> None:
            self.queued: list[tuple[str, str]] = []

        async def get_attachment(self, *_: object, attachment_id: str, **__: object) -> AttachmentView:
            return AttachmentView(
                id=attachment_id, drive_file_id=f"drive-{attachment_id}",
                name=f"{attachment_id}.md", mime_type="text/markdown", trashed=False,
                modified_at=datetime.now(UTC), revision_id="rev-1", extraction_status="pending",
            )

        async def get_note(self, *_: object, note_id: str, **__: object) -> NoteView:
            return NoteView(
                id=note_id, drive_file_id=f"drive-{note_id}", name=f"{note_id}.md",
                mime_type="text/markdown", parent_ids=("root",), trashed=False,
                modified_at=datetime.now(UTC), revision_id="rev-1", content="body",
                extraction_status="pending",
            )

        async def ensure_attachment_ingestion(self, *_: object, attachment_id: str, **__: object) -> AttachmentView:
            self.queued.append(("attachment", attachment_id))
            return await self.get_attachment(attachment_id=attachment_id)

        async def ensure_note_ingestion(self, *_: object, note_id: str, **__: object) -> NoteView:
            self.queued.append(("note", note_id))
            return await self.get_note(note_id=note_id)

    class Session:
        commits = 0

        async def commit(self) -> None:
            self.commits += 1

    workspace_service = Workspace()
    service = AssistantService(workspace_service=workspace_service, provider=object())
    session = Session()

    with pytest.raises(Exception, match=r"attachment-1\.md, attachment-2\.md, note-1\.md and 1 more") as caught:
        await service._ensure_update_inputs_current(
            session, user=SimpleNamespace(email="person@example.com"),
            workspace=SimpleNamespace(id="workspace-1"),
            note_ids=["note-1", "note-2"],
            attachment_ids=["attachment-1", "attachment-2"],
        )

    assert type(caught.value).__name__ == "AssistantIndexingError"
    assert workspace_service.queued == [
        ("attachment", "attachment-1"), ("attachment", "attachment-2"),
        ("note", "note-1"), ("note", "note-2"),
    ]
    assert session.commits == 1


@pytest.mark.anyio
async def test_update_preflight_allows_fresh_inputs_and_deduplicates_selections() -> None:
    class Workspace:
        calls: list[str] = []

        async def get_attachment(self, *_: object, attachment_id: str, **__: object) -> AttachmentView:
            self.calls.append(attachment_id)
            return AttachmentView(
                id=attachment_id, drive_file_id=f"drive-{attachment_id}",
                name=f"{attachment_id}.md", mime_type="text/markdown", trashed=False,
                modified_at=datetime.now(UTC), revision_id="rev-1", extraction_status="indexed",
            )

        async def get_note(self, *_: object, note_id: str, **__: object) -> NoteView:
            self.calls.append(note_id)
            return NoteView(
                id=note_id, drive_file_id=f"drive-{note_id}", name=f"{note_id}.md",
                mime_type="text/markdown", parent_ids=("root",), trashed=False,
                modified_at=datetime.now(UTC), revision_id="rev-1", content="body",
                extraction_status="indexed",
            )

        async def ensure_attachment_ingestion(self, *_: object, attachment_id: str, **__: object) -> AttachmentView:
            return await self.get_attachment(attachment_id=attachment_id)

        async def ensure_note_ingestion(self, *_: object, note_id: str, **__: object) -> NoteView:
            return await self.get_note(note_id=note_id)

    workspace_service = Workspace()
    service = AssistantService(workspace_service=workspace_service, provider=object())
    await service._ensure_update_inputs_current(
        SimpleNamespace(), user=SimpleNamespace(email="person@example.com"),
        workspace=SimpleNamespace(id="workspace-1"),
        note_ids=["note-1", "note-1"], attachment_ids=["attachment-1", "attachment-1"],
    )
    assert workspace_service.calls == ["attachment-1", "note-1"]

    async def set_note_tags(
        self, *_: object, note_id: str, tag_ids: list[str], **__: object
    ) -> None:
        self.executed.append(("assign_tags", (note_id, tag_ids)))

class FakeProvider:
    provider_name = "fake"
    model = "fake-model"
    max_completion_tokens = 16_384

    def __init__(self, result: GeneratedResult) -> None:
        self.result = result
        self.sources: list[GroundingSource] = []
        self.calls: list[dict[str, object]] = []

    async def generate(self, **values: object) -> GeneratedResult:
        self.sources = values["sources"]  # type: ignore[assignment]
        self.calls.append(values)
        return self.result


class UpdateRetrievalRouterProvider(FakeProvider):
    def __init__(
        self,
        result: GeneratedResult,
        *,
        retrieval_path: str = "topic_hybrid",
        topics: tuple[str, ...] = ("launch",),
    ) -> None:
        super().__init__(result)
        self.retrieval_path = retrieval_path
        self.topics = topics

    async def generate(self, **values: object) -> GeneratedResult:
        if values.get("route") == AssistantRoute.CREATE_RETRIEVAL_FILTER:
            self.calls.append(values)
            return GeneratedResult(
                kind="answer",
                answer=json.dumps(
                    {
                        "document_title": None,
                        "section_topic": None,
                        "has_equation": False,
                        "has_table": False,
                        "retrieval_path": self.retrieval_path,
                        "topics": list(self.topics),
                    }
                ),
            )
        return await super().generate(**values)


class FakeUpdateRouterCredentials:
    async def groq_key(self, *_: object, **__: object) -> str:
        return "test-key"


class MissingPersonalGroqCredential:
    async def groq_key(self, *_: object, **__: object) -> None:
        return None


@pytest.mark.anyio
async def test_selected_attachment_context_includes_all_selected_documents(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )

    revisions, metadata = await service._selected_attachment_context(
        db_session,
        user=user,
        workspace=workspace,
        attachment_ids=["document-one", "document-two"],
    )

    assert revisions == {
        "document-one": "attachment-revision-1",
        "document-two": "attachment-revision-1",
    }
    assert set(metadata) == {"document-one", "document-two"}


def _update_flow_chunk(
    chunk_id: str,
    *,
    note_id: str | None,
    attachment_id: str | None = None,
    text: str = "Launch plan approved Friday",
    importance: str = "core",
    score: float = 0.9,
    embedding: tuple[float, float] = (1.0, 0.0),
    section_path: tuple[str, ...] = ("Launch",),
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        note_id=note_id,
        attachment_id=attachment_id,
        source_type="attachment" if attachment_id else "note",
        drive_file_id=f"drive-{attachment_id or note_id}",
        name=f"{attachment_id or note_id}.md",
        revision_id="revision-1",
        text=text,
        section_path=section_path,
        line_start=1,
        line_end=2,
        score=score,
        embedding=embedding,
        card_importance=importance,
    )


@pytest.mark.anyio
async def test_broad_workspace_sources_filter_to_named_document_before_ranking() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="other-note-chunk", note_id="other-note", attachment_id=None,
            source_type="note", drive_file_id="drive-other", name="Other.md",
            revision_id="revision-1", text="Unrelated note evidence.", section_path=("Notes",),
            line_start=1, line_end=1,
        ),
        RetrievedChunk(
            chunk_id="named-note-chunk", note_id="named-note", attachment_id=None,
            source_type="note", drive_file_id="drive-named", name="Launch Brief.md",
            revision_id="revision-1", text="Launch approval evidence.", section_path=("Approvals",),
            line_start=1, line_end=1,
        ),
    ]

    class Retrieval:
        calls: list[dict[str, object]] = []

        async def retrieve_workspace(self, *_: object, **kwargs: object) -> list[RetrievedChunk]:
            self.calls.append(kwargs)
            title = str(kwargs.get("document_title") or "").casefold()
            return [chunk for chunk in chunks if title in chunk.name.casefold()] if title else chunks

    class Workspace:
        async def get_note(self, *_: object, note_id: str, **__: object) -> NoteView:
            name = "Launch Brief.md" if note_id == "named-note" else "Other.md"
            return NoteView(
                id=note_id, drive_file_id=f"drive-{note_id}", name=name,
                mime_type="text/markdown", parent_ids=("root",), trashed=False,
                modified_at=datetime.now(UTC), revision_id="revision-1",
                content="body", extraction_status="indexed",
            )

    retrieval = Retrieval()
    service = AssistantService(
        workspace_service=Workspace(),  # type: ignore[arg-type]
        provider=object(),
        retrieval_service=retrieval,  # type: ignore[arg-type]
    )
    sources = await service._workspace_sources(
        None,  # type: ignore[arg-type]
        user=SimpleNamespace(id="viewer"),  # type: ignore[arg-type]
        workspace=SimpleNamespace(id="workspace"),  # type: ignore[arg-type]
        prompt='What does "Launch Brief" say about approvals?',
        strategy=RetrievalStrategy.BROAD_DOCUMENT,
        document_title="Launch Brief",
    )

    assert [source.note_id for source in sources] == ["named-note"]
    assert all(not source.content.startswith("Card description:") for source in sources)
    assert retrieval.calls[0]["limit"] == service.retrieval_limit * 4
    assert retrieval.calls[0]["document_title"] == "Launch Brief"


@pytest.mark.anyio
async def test_broad_workspace_sources_return_no_evidence_when_named_document_does_not_match() -> None:
    unrelated = RetrievedChunk(
        chunk_id="other-note-chunk", note_id="other-note", attachment_id=None,
        source_type="note", drive_file_id="drive-other", name="Other.md",
        revision_id="revision-1", text="Unrelated note evidence.",
        section_path=("Notes",), line_start=1, line_end=1,
    )

    class Retrieval:
        calls: list[dict[str, object]] = []

        async def retrieve_workspace(self, *_: object, **kwargs: object) -> list[RetrievedChunk]:
            self.calls.append(kwargs)
            title = str(kwargs.get("document_title") or "").casefold()
            return [unrelated] if title in unrelated.name.casefold() else []

    class Workspace:
        async def get_note(self, *_: object, note_id: str, **__: object) -> NoteView:
            return NoteView(
                id=note_id, drive_file_id="drive-other", name="Other.md",
                mime_type="text/markdown", parent_ids=("root",), trashed=False,
                modified_at=datetime.now(UTC), revision_id="revision-1",
                content="body", extraction_status="indexed",
            )

    retrieval = Retrieval()
    service = AssistantService(
        workspace_service=Workspace(),  # type: ignore[arg-type]
        provider=object(),
        retrieval_service=retrieval,  # type: ignore[arg-type]
    )

    with pytest.raises(NoWorkspaceEvidenceError):
        await service._workspace_sources(
            None,  # type: ignore[arg-type]
            user=SimpleNamespace(id="viewer"),  # type: ignore[arg-type]
            workspace=SimpleNamespace(id="workspace"),  # type: ignore[arg-type]
            prompt="fetch me problems from neetcode_150",
            strategy=RetrievalStrategy.BROAD_DOCUMENT,
            document_title="neetcode_150",
        )
    assert retrieval.calls[0]["document_title"] == "neetcode_150"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("strategy", "expected_sources", "expected_candidate_limit"),
    [
        (RetrievalStrategy.BROAD_DOCUMENT, 16, 32),
        (RetrievalStrategy.TOPIC_HYBRID, 16, 32),
        (RetrievalStrategy.QA_HYBRID, 8, 8),
    ],
)
async def test_workspace_sources_apply_strategy_specific_final_limit(
    strategy: RetrievalStrategy,
    expected_sources: int,
    expected_candidate_limit: int,
) -> None:
    chunks = [
        RetrievedChunk(
            chunk_id=f"chunk-{index}", note_id=f"note-{index}", attachment_id=None,
            source_type="note", drive_file_id=f"drive-{index}", name=f"Guide {index}.md",
            revision_id="revision-1", text=f"Evidence {index}.",
            section_path=("target topic",), line_start=1, line_end=1,
        )
        for index in range(20)
    ]

    class Retrieval:
        calls: list[dict[str, object]] = []

        async def retrieve_workspace(self, *_: object, **kwargs: object) -> list[RetrievedChunk]:
            self.calls.append(kwargs)
            return chunks

    class Workspace:
        async def get_note(self, *_: object, note_id: str, **__: object) -> NoteView:
            suffix = note_id.removeprefix("note-")
            return NoteView(
                id=note_id, drive_file_id=f"drive-{suffix}", name=f"Guide {suffix}.md",
                mime_type="text/markdown", parent_ids=("root",), trashed=False,
                modified_at=datetime.now(UTC), revision_id="revision-1",
                content="body", extraction_status="indexed",
            )

    retrieval = Retrieval()
    service = AssistantService(
        workspace_service=Workspace(),  # type: ignore[arg-type]
        provider=object(),
        retrieval_service=retrieval,  # type: ignore[arg-type]
    )
    sources = await service._workspace_sources(
        None,  # type: ignore[arg-type]
        user=SimpleNamespace(id="viewer"),  # type: ignore[arg-type]
        workspace=SimpleNamespace(id="workspace"),  # type: ignore[arg-type]
        prompt="Summarize the target topic.",
        strategy=strategy,
        topics=("target topic",) if strategy == RetrievalStrategy.TOPIC_HYBRID else (),
        document_title="Guide" if strategy == RetrievalStrategy.BROAD_DOCUMENT else None,
    )

    assert len(sources) == expected_sources
    assert retrieval.calls[0]["limit"] == expected_candidate_limit


class FakeUpdateRetrieval:
    def __init__(
        self,
        *,
        selected_chunks: list[RetrievedChunk] | None = None,
        fallback_chunks: list[RetrievedChunk] | None = None,
        note_chunks: list[RetrievedChunk] | None = None,
        workspace_chunks: list[RetrievedChunk] | None = None,
    ) -> None:
        self.selected_chunks = selected_chunks or []
        self.fallback_chunks = fallback_chunks or []
        self.note_chunks = note_chunks or []
        self.workspace_chunks = workspace_chunks or []
        self.retrieve_calls: list[dict[str, object]] = []
        self.workspace_calls: list[dict[str, object]] = []

    async def retrieve(self, *_: object, **kwargs: object) -> list[RetrievedChunk]:
        self.retrieve_calls.append(kwargs)
        return self.selected_chunks if kwargs.get("min_score") == 0.75 else self.fallback_chunks

    async def retrieve_workspace(self, *_: object, **kwargs: object) -> list[RetrievedChunk]:
        self.workspace_calls.append(kwargs)
        chunks = self.note_chunks or self.workspace_chunks
        minimum = kwargs.get("min_score")
        if isinstance(minimum, (int, float)):
            chunks = [chunk for chunk in chunks if chunk.score >= minimum]
        limit = kwargs.get("limit")
        return chunks[:limit] if isinstance(limit, int) else chunks


@pytest.mark.anyio
async def test_update_flow_maps_selected_documents_only_to_selected_notes(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    retrieval = FakeUpdateRetrieval(
        selected_chunks=[_update_flow_chunk("doc-1", note_id=None, attachment_id="attachment-1")],
        note_chunks=[
            _update_flow_chunk("target-1", note_id="note-1"),
            _update_flow_chunk("target-2", note_id="note-2"),
            _update_flow_chunk("outside-target", note_id="note-3"),
        ],
    )
    workspace_service = FakeWorkspaceService()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=UpdateRetrievalRouterProvider(
            GeneratedResult(kind="answer", answer="unused")
        ),
        credential_service=FakeUpdateRouterCredentials(),  # type: ignore[arg-type]
        retrieval_service=retrieval,  # type: ignore[arg-type]
    )
    submitted: list[dict[str, object]] = []

    async def capture_updates(*_: object, **kwargs: object) -> list[object]:
        submitted.append(kwargs)
        return []

    service.submit_note_updates = capture_updates  # type: ignore[method-assign]

    await service.submit_update_flow(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update launch notes",
        note_ids=["note-1", "note-2"],
        attachment_ids=["attachment-1"],
    )

    assert len(submitted) == 1
    assert set(submitted[0]["note_ids"]) == {"note-1", "note-2"}
    assert retrieval.retrieve_calls[0]["min_score"] == 0.75
    assert retrieval.retrieve_calls[0]["limit"] is None
    assert retrieval.retrieve_calls[0]["revisions_by_attachment_id"] == {
        "attachment-1": "attachment-revision-1"
    }
    router_call = next(
        call
        for call in service.provider.calls
        if call["route"] == AssistantRoute.CREATE_RETRIEVAL_FILTER
    )
    assert router_call["prompt"] == "Update launch notes"
    assert all(call["note_only"] for call in retrieval.workspace_calls)
    assert all(call["limit"] is None for call in retrieval.workspace_calls)
    assert all(call["min_score"] == 0.70 for call in retrieval.workspace_calls)
    assert submitted[0]["selected_document_chunk_ids_by_note"] == {
        "note-1": ["doc-1"],
        "note-2": ["doc-1"],
    }


@pytest.mark.anyio
async def test_multi_update_progress_reports_completed_proposal_counts(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )
    events: list[tuple[str, int | None, int | None]] = []

    async def capture_submit(*_: object, **__: object) -> AssistantReply:
        return AssistantReply(
            "conversation", "run", "update_note", "proposal", None, (), "approval", {}
        )

    async def capture_progress(
        stage: str, completed: int | None, total: int | None
    ) -> None:
        events.append((stage, completed, total))

    service.submit = capture_submit  # type: ignore[method-assign]
    await service.submit_note_updates(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update these notes",
        note_ids=["note-1", "note-2"],
        progress=capture_progress,
    )

    assert events == [
        ("Drafting changes", 0, 2),
        ("Drafting changes", 1, 2),
        ("Saving proposals", 1, 2),
        ("Drafting changes", 2, 2),
        ("Saving proposals", 2, 2),
    ]


@pytest.mark.anyio
async def test_assistant_stream_emits_progress_and_logs_safe_error_events(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from starlette.requests import Request

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"", "more_body": True}

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/v1/assistant/requests/stream",
            "headers": [],
        },
        receive,
    )
    request.state.request_id = "stream-request-123"

    async def succeeds(progress: object) -> AssistantResponse:
        await progress("Generating answer", None, None)  # type: ignore[operator]
        return AssistantResponse(
            conversation_id="conversation-1",
            run_id="run-1",
            route="answer_from_notes",
            kind="answer",
            answer="safe answer",
            citations=[],
            approval_id=None,
            proposal=None,
        )

    response = await _assistant_event_stream(request=request, operation=succeeds)
    body = "".join([part async for part in response.body_iterator])
    assert 'event: progress\ndata: {"stage":"Generating answer"}' in body
    assert 'event: result\ndata: {"conversation_id":"conversation-1"' in body

    async def fails(_progress: object) -> AssistantResponse:
        raise RuntimeError("private prompt text")

    caplog.set_level("ERROR", logger="ai_notes.api.routes.assistant")
    failed_response = await _assistant_event_stream(request=request, operation=fails)
    failed_body = "".join([part async for part in failed_response.body_iterator])
    assert '"message":"Something went wrong. Please try again shortly."' in failed_body
    assert '"request_id":"stream-request-123"' in failed_body
    assert "private prompt text" not in failed_body
    failure_records = [
        record for record in caplog.records if record.name == "ai_notes.api.routes.assistant"
    ]
    assert any(
        "Assistant stream failed" in record.getMessage()
        and "request_id=stream-request-123" in record.getMessage()
        and "exception_type=RuntimeError" in record.getMessage()
        and "stack=" in record.getMessage()
        and "@" in record.getMessage()
        for record in failure_records
    )
    assert all("private prompt text" not in record.getMessage() for record in failure_records)


@pytest.mark.anyio
async def test_assistant_stream_route_returns_terminal_sse_and_keeps_replay_guard(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ai_notes.api.routes.assistant as assistant_routes

    monkeypatch.setattr(
        assistant_routes,
        "session_factory",
        async_sessionmaker(db_session.bind, expire_on_commit=False),
    )
    user, workspace = await context(db_session)
    user_id, workspace_id = user.id, workspace.id
    app = create_app()
    calls = 0

    class Operations:
        async def submit(
            self, *_: object, progress: object, prompt: str, **__: object
        ) -> AssistantReply:
            nonlocal calls
            calls += 1
            if prompt == "trigger safe failure":
                raise AssistantError("private provider details")
            if prompt == "trigger unexpected failure":
                raise RuntimeError("private traceback details")
            await progress("Generating answer", None, None)  # type: ignore[operator]
            return AssistantReply(
                "conversation-1",
                "run-1",
                "answer_from_notes",
                "answer",
                "safe answer",
                (),
                None,
                None,
            )

    async def override_session():
        yield db_session

    async def override_auth(request: Request) -> AuthContext:
        refreshed_user = await db_session.get(User, user_id)
        refreshed_workspace = await db_session.get(Workspace, workspace_id)
        assert refreshed_user is not None
        assert refreshed_workspace is not None
        request.state.actor_email = f" {refreshed_user.email.upper()} "
        request.state.household_id = refreshed_workspace.id
        return AuthContext(user=refreshed_user, workspace=refreshed_workspace)

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_auth_context] = override_auth
    app.dependency_overrides[get_assistant_service] = lambda: Operations()
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/api/v1/assistant/requests/stream",
                headers={"Idempotency-Key": "stream-route-test"},
                json={"prompt": "Summarize these notes.", "note_ids": []},
            )
            retry = await client.post(
                "/api/v1/assistant/requests/stream",
                headers={"Idempotency-Key": "stream-route-test"},
                json={"prompt": "Summarize these notes.", "note_ids": []},
            )
            failed = await client.post(
                "/api/v1/assistant/requests/stream",
                headers={"Idempotency-Key": "stream-route-failure"},
                json={"prompt": "trigger safe failure", "note_ids": []},
            )
            unexpected = await client.post(
                "/api/v1/assistant/requests/stream",
                headers={"Idempotency-Key": "stream-route-unexpected"},
                json={"prompt": "trigger unexpected failure", "note_ids": []},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert 'event: progress\ndata: {"stage":"Generating answer"}' in response.text
    assert 'event: result\ndata: {"conversation_id":"conversation-1"' in response.text
    assert retry.status_code == 409
    assert failed.status_code == 200
    assert 'event: error\ndata: {"code":"invalid_request"' in failed.text
    assert "private provider details" not in failed.text
    assert unexpected.status_code == 200
    assert 'event: error\ndata: {"code":"internal_error"' in unexpected.text
    assert '"message":"Something went wrong. Please try again shortly."' in unexpected.text
    assert "private traceback details" not in unexpected.text
    assert calls == 3

    unexpected_request_id = unexpected.headers["x-request-id"]
    event = await db_session.scalar(
        select(OperationalEvent).where(OperationalEvent.request_id == unexpected_request_id)
    )
    assert event is not None
    assert event.service == "api"
    assert event.level == "ERROR"
    assert event.message == "Assistant stream failed after headers"
    assert event.api_path == "/api/v1/assistant/requests/stream"
    assert event.method == "POST"
    assert event.status_code == 200
    assert event.actor_email == user.email.strip().casefold()


@pytest.mark.anyio
async def test_assistant_update_stream_records_only_unexpected_failure_as_error(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ai_notes.api.routes.assistant as assistant_routes

    monkeypatch.setattr(
        assistant_routes,
        "session_factory",
        async_sessionmaker(db_session.bind, expire_on_commit=False),
    )
    user, workspace = await context(db_session)
    user_id, workspace_id = user.id, workspace.id
    app = create_app()

    class Operations:
        async def submit_update_flow(self, *_: object, prompt: str, **__: object) -> list[object]:
            if prompt == "trigger unexpected update failure":
                raise RuntimeError("private update failure details")
            return []

    async def override_session():
        yield db_session

    async def override_auth(request: Request) -> AuthContext:
        refreshed_user = await db_session.get(User, user_id)
        refreshed_workspace = await db_session.get(Workspace, workspace_id)
        assert refreshed_user is not None
        assert refreshed_workspace is not None
        request.state.actor_email = f" {refreshed_user.email.upper()} "
        request.state.household_id = refreshed_workspace.id
        return AuthContext(user=refreshed_user, workspace=refreshed_workspace)

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_auth_context] = override_auth
    app.dependency_overrides[get_assistant_service] = lambda: Operations()
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            succeeded = await client.post(
                "/api/v1/assistant/requests/updates/stream",
                json={"prompt": "Update these notes.", "note_ids": []},
            )
            failed = await client.post(
                "/api/v1/assistant/requests/updates/stream",
                json={"prompt": "trigger unexpected update failure", "note_ids": []},
            )
    finally:
        app.dependency_overrides.clear()

    assert succeeded.status_code == 200
    assert 'event: result\ndata: {"results":[]}' in succeeded.text
    assert failed.status_code == 200
    assert 'event: error\ndata: {"code":"internal_error"' in failed.text
    assert '"message":"Something went wrong. Please try again shortly."' in failed.text
    assert "private update failure details" not in failed.text

    success_error_event = await db_session.scalar(
        select(OperationalEvent).where(
            OperationalEvent.request_id == succeeded.headers["x-request-id"],
            OperationalEvent.level == "ERROR",
        )
    )
    failure_event = await db_session.scalar(
        select(OperationalEvent).where(
            OperationalEvent.request_id == failed.headers["x-request-id"]
        )
    )
    assert success_error_event is None
    assert failure_event is not None
    assert failure_event.level == "ERROR"
    assert failure_event.message == "Assistant stream failed after headers"
    assert failure_event.api_path == "/api/v1/assistant/requests/updates/stream"
    assert failure_event.method == "POST"
    assert failure_event.status_code == 200
    assert failure_event.actor_email == user.email.strip().casefold()


@pytest.mark.anyio
async def test_update_provider_receives_unmapped_document_chunks_as_separate_sources(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    workspace_service.content = "# Plan\nExisting schedule and ownership details."
    note_chunk = _update_flow_chunk(
        "target-chunk",
        note_id="note-1",
        text="schedule ownership details",
        embedding=(1.0, 0.0),
    )
    document_chunks = [
        _update_flow_chunk(
            "doc-cobalt",
            note_id=None,
            attachment_id="attachment-1",
            text="Cobalt observatory instrumentation",
            embedding=(0.0, 1.0),
        ),
        _update_flow_chunk(
            "doc-saffron",
            note_id=None,
            attachment_id="attachment-1",
            text="Saffron greenhouse irrigation",
            embedding=(0.0, 1.0),
        ),
    ]

    class UnmappedDocumentRetrieval:
        def encode_query(self, _: str) -> tuple[float, float]:
            return (1.0, 0.0)

        async def retrieve(self, *_: object, **kwargs: object) -> list[RetrievedChunk]:
            return document_chunks if kwargs.get("revisions_by_attachment_id") else [note_chunk]

    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
        retrieval_service=UnmappedDocumentRetrieval(),  # type: ignore[arg-type]
    )

    provider_sources = await service._sources(
        db_session,
        user=user,
        workspace=workspace,
        note_ids=["note-1"],
        attachment_ids=["attachment-1"],
        prompt="Update the plan",
        grounding_scope="selected",
        route=AssistantRoute.UPDATE_NOTE,
        target_note_ids={"note-1"},
        selected_document_chunk_ids={"doc-cobalt", "doc-saffron"},
    )

    unmapped_sources = [
        source
        for source in provider_sources
        if "Cobalt observatory instrumentation" in source.content
        or "Saffron greenhouse irrigation" in source.content
    ]
    assert len(unmapped_sources) == 2
    assert any(
        "Cobalt observatory instrumentation" in source.content for source in unmapped_sources
    )
    assert any("Saffron greenhouse irrigation" in source.content for source in unmapped_sources)
    assert all(
        not (
            "Cobalt observatory instrumentation" in source.content
            and "Saffron greenhouse irrigation" in source.content
        )
        for source in unmapped_sources
    )


@pytest.mark.anyio
async def test_update_sources_allow_multiple_sections_over_legacy_aggregate_limit(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    workspace_service.content = (
        "# Plan\n\n## Alpha\nAlpha section details.\n\n"
        "## Beta\nBeta section details."
    )

    class SectionRetrieval:
        async def retrieve(self, *_: object, **kwargs: object) -> list[RetrievedChunk]:
            if kwargs.get("revisions_by_note_id"):
                return [
                    _update_flow_chunk(
                        "alpha", note_id="note-1", text="Alpha section details.",
                        embedding=(1.0, 0.0), section_path=("Alpha",),
                    ),
                    _update_flow_chunk(
                        "beta", note_id="note-1", text="Beta section details.",
                        embedding=(0.0, 1.0), section_path=("Beta",),
                    ),
                ]
            return []

    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
        retrieval_service=SectionRetrieval(),  # type: ignore[arg-type]
        max_context_characters=1,
    )

    sources = await service._sources(
        db_session,
        user=user,
        workspace=workspace,
        note_ids=["note-1"],
        attachment_ids=[],
        prompt="Update the plan",
        grounding_scope="notes",
        route=AssistantRoute.UPDATE_NOTE,
        target_note_ids={"note-1"},
    )

    section_sources = [source for source in sources if source.section_path]
    assert [source.section_path for source in section_sources] == [
        ("Alpha",), ("Beta",)
    ]
    assert sum(len(source.content) for source in section_sources) > service.max_context_characters


@pytest.mark.anyio
async def test_oversized_update_section_continues_with_full_patch_and_union_citations() -> None:
    class UpdateContinuationProvider(FakeProvider):
        async def generate(self, **values: object) -> GeneratedResult:
            self.calls.append(values)
            sources = values["sources"]
            assert isinstance(sources, list)
            call_number = len(self.calls)
            if call_number > 1:
                continuation = next(
                    (source for source in sources if source.source_type == "draft"),
                    None,
                )
                assert continuation is not None
                assert "First supported statement." in continuation.content
                assert "ORIGINAL CITATION REFS:" in continuation.content
            request_content = "\n".join(source.content for source in sources)
            has_first_document = "DOCUMENT SOURCE chunk-doc-1" in request_content
            has_second_document = "DOCUMENT SOURCE chunk-doc-2" in request_content
            refs = ("source-1",)
            if has_first_document:
                refs += ("chunk-doc-1",)
            if has_second_document:
                refs += ("chunk-doc-2",)
            content = "## Plan\nFirst supported statement."
            if has_second_document:
                content += "\nSecond supported statement."

            return GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="update_note",
                    target_id="note-1",
                    name=None,
                    content=None,
                    tag_ids=(),
                    preview="Update the plan.",
                    reason="The mapped documents support the update.",
                    source_refs=refs,
                    patches=(
                        SectionPatch(
                            "Plan", "replace", content, source_refs=refs
                        ),
                    ),
                ),
            )

    provider = UpdateContinuationProvider(GeneratedResult(kind="proposal"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        create_target_total_tokens=10_000,
        create_reserved_completion_tokens=1_000,
        create_safety_margin_tokens=0,
    )
    section_content = (
        "SOURCE NOTE CHUNK\nsection heading/path: Plan\nsection content:\n"
        "## Plan\nExisting section.\n\nMAPPED DOCUMENT CHUNKS:\n"
        "DOCUMENT SOURCE chunk-doc-1\nsection heading/path: Plan\ncontent:\n"
        "Mapped document evidence one.\n"
        + ("DOC_ONE_EVIDENCE " * 2_000)
        + "\nDOCUMENT SOURCE chunk-doc-2\nsection heading/path: Plan\ncontent:\n"
        "Mapped document evidence two.\n"
        + ("DOC_TWO_EVIDENCE " * 2_000)
    )
    sources = [
        GroundingSource(
            "source-1", "note-1", "drive-note-1", "Plan.md", "revision-1",
            section_content, section_path=("Plan",),
        ),
        GroundingSource(
            "chunk-doc-1", None, "drive-doc-1", "Evidence one", "document-revision-1",
            "Mapped document evidence one.", source_type="update_evidence_registry",
        ),
        GroundingSource(
            "chunk-doc-2", None, "drive-doc-2", "Evidence two", "document-revision-2",
            "Mapped document evidence two.", source_type="update_evidence_registry",
        ),
    ]

    result = await service._generate_update_proposal(
        provider=provider,
        prompt="Update the plan using mapped evidence.",
        sources=sources,
        instructions=[],
        safety_identifier="test",
        api_key=None,
        api_keys={},
        conversation_context=[],
    )

    assert len(provider.calls) >= 2
    for call in provider.calls:
        request_sources = call["sources"]
        assert isinstance(request_sources, list)
        assert call["max_completion_tokens"] <= provider.max_completion_tokens
        assert service._create_request_tokens(
            request_sources,
            prompt=call["prompt"],
            instructions=call["instructions"],
            conversation_context=call["conversation_context"],
            route=AssistantRoute.UPDATE_NOTE,
        ) <= service._create_input_budget(
            provider,
            completion_tokens_override=call["max_completion_tokens"],
        )
    assert result.proposal is not None
    assert len(result.proposal.patches) == 1
    assert result.proposal.patches[0].content == (
        "## Plan\nFirst supported statement.\nSecond supported statement."
    )
    assert result.proposal.source_refs == ("source-1", "chunk-doc-1", "chunk-doc-2")
    assert result.proposal.patches[0].source_refs == (
        "source-1", "chunk-doc-1", "chunk-doc-2"
    )


@pytest.mark.anyio
async def test_small_update_section_stays_on_single_provider_call() -> None:
    proposal = GeneratedProposal(
        operation="update_note",
        target_id="note-1",
        name=None,
        content=None,
        tag_ids=(),
        preview="Update the plan.",
        reason="The source supports this change.",
        source_refs=("chunk-doc-1",),
        patches=(
            SectionPatch("Plan", "replace", "## Plan\nShip on Friday.", ("chunk-doc-1",)),
        ),
    )
    provider = FakeProvider(GeneratedResult(kind="proposal", proposal=proposal))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )

    result = await service._generate_update_proposal(
        provider=provider,
        prompt="Update the plan",
        sources=[
            GroundingSource(
                "source-1", "note-1", "drive-note-1", "Plan.md", "revision-1",
                "## Plan\nShip on Friday.", section_path=("Plan",),
            ),
            GroundingSource(
                "chunk-doc-1", None, "drive-doc-1", "Evidence", "document-revision-1",
                "The launch date is Friday.", source_type="update_evidence_registry",
            ),
        ],
        instructions=[],
        safety_identifier="test",
        api_key=None,
        api_keys={},
        conversation_context=[],
    )

    assert len(provider.calls) == 1
    assert result.proposal == proposal


@pytest.mark.anyio
async def test_update_flow_falls_back_to_all_core_and_supporting_document_chunks(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    retrieval = FakeUpdateRetrieval(
        fallback_chunks=[
            _update_flow_chunk("core", note_id=None, attachment_id="attachment-1", importance="core"),
            _update_flow_chunk("support", note_id=None, attachment_id="attachment-1", importance="supporting"),
            _update_flow_chunk("ancillary", note_id=None, attachment_id="attachment-1", importance="ancillary"),
        ],
        note_chunks=[_update_flow_chunk("target-1", note_id="note-1")],
        workspace_chunks=[_update_flow_chunk("target-1", note_id="note-1")],
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=UpdateRetrievalRouterProvider(
            GeneratedResult(kind="answer", answer="unused")
        ),
        credential_service=FakeUpdateRouterCredentials(),  # type: ignore[arg-type]
        retrieval_service=retrieval,  # type: ignore[arg-type]
    )
    submitted: list[dict[str, object]] = []

    async def capture_updates(*_: object, **kwargs: object) -> list[object]:
        submitted.append(kwargs)
        return []

    service.submit_note_updates = capture_updates  # type: ignore[method-assign]

    await service.submit_update_flow(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update launch notes",
        note_ids=[],
        attachment_ids=["attachment-1"],
    )

    assert [call.get("min_score") for call in retrieval.retrieve_calls] == [0.75, None]
    assert retrieval.retrieve_calls[1]["limit"] is None
    assert [call["prompt"] for call in retrieval.workspace_calls] == [
        "Launch plan approved Friday",
        "Launch plan approved Friday",
    ]
    assert [call["note_ids"] for call in submitted] == [["note-1"]]
    assert submitted[0]["selected_document_chunk_ids_by_note"] == {
        "note-1": ["core", "support"]
    }


@pytest.mark.anyio
async def test_update_flow_routes_selected_documents_through_broad_document_context(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    document_ids = [f"doc-broad-{index}" for index in range(1, 10)]
    documents = [
        _update_flow_chunk(chunk_id, note_id=None, attachment_id="attachment-1")
        for chunk_id in document_ids
    ]

    class BroadRetrieval(FakeUpdateRetrieval):
        def encode_query(self, _: str) -> tuple[float, float]:
            return (1.0, 0.0)

        async def retrieve(self, *_: object, **kwargs: object) -> list[RetrievedChunk]:
            self.retrieve_calls.append(kwargs)
            return self.selected_chunks

    retrieval = BroadRetrieval(
        selected_chunks=documents,
        note_chunks=[_update_flow_chunk("target-1", note_id="note-1")],
    )

    class BroadCardContext:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def build_broad_document_context(self, *_: object, **kwargs: object) -> object:
            self.calls.append(kwargs)
            return SimpleNamespace(
                chunks=[(SimpleNamespace(id=chunk_id), None) for chunk_id in document_ids]
            )

    card_context = BroadCardContext()
    provider = UpdateRetrievalRouterProvider(
        GeneratedResult(kind="answer", answer="unused"),
        retrieval_path="broad_document",
        topics=("launch", "delivery"),
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        credential_service=FakeUpdateRouterCredentials(),  # type: ignore[arg-type]
        retrieval_service=retrieval,  # type: ignore[arg-type]
        card_context_builder=card_context,  # type: ignore[arg-type]
    )
    submitted: list[dict[str, object]] = []

    async def capture_updates(*_: object, **kwargs: object) -> list[object]:
        submitted.append(kwargs)
        return []

    service.submit_note_updates = capture_updates  # type: ignore[method-assign]

    await service.submit_update_flow(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update the full launch plan",
        note_ids=["note-1"],
        attachment_ids=["attachment-1"],
    )

    assert len(card_context.calls) == 1
    assert card_context.calls[0]["attachment_revisions"] == {
        "attachment-1": "attachment-revision-1"
    }
    assert card_context.calls[0]["instruction"] == "Update the full launch plan"
    assert card_context.calls[0]["topics"] == ["launch", "delivery"]
    assert retrieval.retrieve_calls[0]["limit"] is None
    assert retrieval.retrieve_calls[0]["revisions_by_attachment_id"] == {
        "attachment-1": "attachment-revision-1"
    }
    assert submitted[0]["note_ids"] == ["note-1"]
    assert submitted[0]["selected_document_chunk_ids_by_note"] == {
        "note-1": document_ids
    }


@pytest.mark.anyio
async def test_update_flow_broad_document_keeps_explicit_target_for_unmapped_sources(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    document = _update_flow_chunk(
        "unmapped-broad",
        note_id=None,
        attachment_id="attachment-1",
        text="unrelated attachment evidence",
        embedding=(0.0, 1.0),
    )

    class BroadRetrieval(FakeUpdateRetrieval):
        def encode_query(self, _: str) -> tuple[float, float]:
            return (1.0, 0.0)

        async def retrieve(self, *_: object, **kwargs: object) -> list[RetrievedChunk]:
            self.retrieve_calls.append(kwargs)
            return self.selected_chunks

    retrieval = BroadRetrieval(
        selected_chunks=[document],
        note_chunks=[
            _update_flow_chunk(
                "target-1",
                note_id="note-1",
                text="different material",
                embedding=(1.0, 0.0),
            )
        ],
    )

    class BroadCardContext:
        async def build_broad_document_context(self, *_: object, **__: object) -> object:
            return SimpleNamespace(chunks=[(SimpleNamespace(id="unmapped-broad"), None)])

    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=UpdateRetrievalRouterProvider(
            GeneratedResult(kind="answer", answer="unused"),
            retrieval_path="broad_document",
        ),
        credential_service=FakeUpdateRouterCredentials(),  # type: ignore[arg-type]
        retrieval_service=retrieval,  # type: ignore[arg-type]
        card_context_builder=BroadCardContext(),  # type: ignore[arg-type]
    )
    submitted: list[dict[str, object]] = []

    async def capture_updates(*_: object, **kwargs: object) -> list[object]:
        submitted.append(kwargs)
        return []

    service.submit_note_updates = capture_updates  # type: ignore[method-assign]

    await service.submit_update_flow(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Add this as a new launch section",
        note_ids=["note-1"],
        attachment_ids=["attachment-1"],
    )

    assert submitted[0]["note_ids"] == ["note-1"]
    assert submitted[0]["selected_document_chunk_ids_by_note"] == {
        "note-1": ["unmapped-broad"]
    }


@pytest.mark.anyio
async def test_update_flow_broad_document_without_card_matches_returns_no_match(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)

    class BroadRetrieval(FakeUpdateRetrieval):
        def encode_query(self, _: str) -> tuple[float, float]:
            return (1.0, 0.0)

    class EmptyBroadCardContext:
        async def build_broad_document_context(self, *_: object, **__: object) -> object:
            return None

    retrieval = BroadRetrieval()
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=UpdateRetrievalRouterProvider(
            GeneratedResult(kind="answer", answer="unused"),
            retrieval_path="broad_document",
        ),
        credential_service=FakeUpdateRouterCredentials(),  # type: ignore[arg-type]
        retrieval_service=retrieval,  # type: ignore[arg-type]
        card_context_builder=EmptyBroadCardContext(),  # type: ignore[arg-type]
    )

    with pytest.raises(AssistantError, match="No selected notes matched the update sources"):
        await service.submit_update_flow(
            db_session,
            user=user,
            workspace=workspace,
            prompt="Update the launch plan",
            note_ids=["note-1"],
            attachment_ids=["attachment-1"],
        )

    assert retrieval.retrieve_calls == []
    assert retrieval.workspace_calls == []


@pytest.mark.anyio
async def test_update_flow_with_documents_and_no_selected_notes_resolves_workspace_targets(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    retrieval = FakeUpdateRetrieval(
        selected_chunks=[
            _update_flow_chunk("doc-1", note_id=None, attachment_id="attachment-1"),
        ],
        note_chunks=[
            _update_flow_chunk("target-1", note_id="note-1"),
            _update_flow_chunk("target-2", note_id="note-2"),
        ],
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=UpdateRetrievalRouterProvider(
            GeneratedResult(kind="answer", answer="unused")
        ),
        credential_service=FakeUpdateRouterCredentials(),  # type: ignore[arg-type]
        retrieval_service=retrieval,  # type: ignore[arg-type]
    )
    submitted: list[dict[str, object]] = []

    async def capture_updates(*_: object, **kwargs: object) -> list[object]:
        submitted.append(kwargs)
        return []

    service.submit_note_updates = capture_updates  # type: ignore[method-assign]

    await service.submit_update_flow(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update launch notes",
        note_ids=[],
        attachment_ids=["attachment-1"],
    )

    assert set(submitted[0]["note_ids"]) == {"note-1", "note-2"}
    assert submitted[0]["selected_document_chunk_ids_by_note"] == {
        "note-1": ["doc-1"],
        "note-2": ["doc-1"],
    }


@pytest.mark.anyio
async def test_update_flow_accepts_nine_selected_documents_with_one_note_target(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    attachment_ids = [f"attachment-{index}" for index in range(1, 10)]
    retrieval = FakeUpdateRetrieval(
        selected_chunks=[
            _update_flow_chunk(
                f"doc-{index}",
                note_id=None,
                attachment_id=attachment_id,
            )
            for index, attachment_id in enumerate(attachment_ids, start=1)
        ],
        note_chunks=[_update_flow_chunk("target-1", note_id="note-1")],
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=UpdateRetrievalRouterProvider(
            GeneratedResult(kind="answer", answer="unused")
        ),
        credential_service=FakeUpdateRouterCredentials(),  # type: ignore[arg-type]
        retrieval_service=retrieval,  # type: ignore[arg-type]
    )
    submitted: list[dict[str, object]] = []

    async def capture_updates(*_: object, **kwargs: object) -> list[object]:
        submitted.append(kwargs)
        return []

    service.submit_note_updates = capture_updates  # type: ignore[method-assign]

    await service.submit_update_flow(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update launch notes",
        note_ids=["note-1"],
        attachment_ids=attachment_ids,
    )

    assert submitted[0]["note_ids"] == ["note-1"]
    assert submitted[0]["attachment_ids"] == attachment_ids
    assert submitted[0]["selected_document_chunk_ids_by_note"] == {
        "note-1": [f"doc-{index}" for index in range(1, 10)]
    }


@pytest.mark.anyio
async def test_update_flow_limits_each_note_to_its_mapped_document_chunks(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    attachment_ids = ["attachment-1", "attachment-2"]
    retrieval = FakeUpdateRetrieval(
        selected_chunks=[
            _update_flow_chunk(
                "doc-alpha",
                note_id=None,
                attachment_id="attachment-1",
                text="alpha release strategy",
                embedding=(1.0, 0.0),
            ),
            _update_flow_chunk(
                "doc-budget",
                note_id=None,
                attachment_id="attachment-2",
                text="budget forecast details",
                embedding=(0.0, 1.0),
            ),
        ],
        note_chunks=[
            _update_flow_chunk(
                "note-alpha",
                note_id="note-1",
                text="alpha release strategy",
                embedding=(1.0, 0.0),
            ),
            _update_flow_chunk(
                "note-budget",
                note_id="note-2",
                text="budget forecast details",
                embedding=(0.0, 1.0),
            ),
        ],
    )
    mappings = map_update_chunks(retrieval.selected_chunks, retrieval.note_chunks)
    assert {
        mapping.note_chunk.note_id: mapping.document_chunk.chunk_id
        for mapping in mappings
    } == {"note-1": "doc-alpha", "note-2": "doc-budget"}
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=UpdateRetrievalRouterProvider(
            GeneratedResult(kind="answer", answer="unused")
        ),
        credential_service=FakeUpdateRouterCredentials(),  # type: ignore[arg-type]
        retrieval_service=retrieval,  # type: ignore[arg-type]
    )
    submitted: list[dict[str, object]] = []

    async def capture_updates(*_: object, **kwargs: object) -> list[object]:
        submitted.append(kwargs)
        return []

    service.submit_note_updates = capture_updates  # type: ignore[method-assign]

    await service.submit_update_flow(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update the relevant notes",
        note_ids=[],
        attachment_ids=attachment_ids,
    )

    assert submitted[0]["selected_document_chunk_ids_by_note"] == {
        "note-1": ["doc-alpha"],
        "note-2": ["doc-budget"],
    }


@pytest.mark.anyio
async def test_update_flow_without_selected_documents_uses_workspace_note_retrieval(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    matching_chunks = [
        _update_flow_chunk("target-1", note_id="note-1", text="needle launch Friday"),
        *[
            _update_flow_chunk(f"target-{index}", note_id="note-1")
            for index in range(3, 11)
        ],
        _update_flow_chunk("target-2", note_id="note-2"),
    ]
    retrieval = FakeUpdateRetrieval(
        workspace_chunks=[
            *matching_chunks,
            _update_flow_chunk(
                "low-score-target",
                note_id="note-3",
                text="unrelated background material",
                score=0.5,
            ),
        ],
        note_chunks=[
            *matching_chunks,
            _update_flow_chunk(
                "low-score-target",
                note_id="note-3",
                text="unrelated background material",
                score=0.5,
            ),
        ],
    )
    provider = FakeProvider(GeneratedResult(kind="answer", answer="unused"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=retrieval,  # type: ignore[arg-type]
    )
    submitted: list[dict[str, object]] = []

    async def capture_updates(*_: object, **kwargs: object) -> list[object]:
        submitted.append(kwargs)
        return []

    service.submit_note_updates = capture_updates  # type: ignore[method-assign]

    await service.submit_update_flow(
        db_session,
        user=user,
        workspace=workspace,
        prompt="needle launch Friday",
        note_ids=[],
    )

    assert retrieval.workspace_calls == [
        {
            "workspace_id": workspace.id,
                "prompt": "needle launch Friday",
            "limit": None,
            "min_score": 0.75,
            "viewer_user_id": user.id,
            "note_only": True,
        }
    ]
    assert submitted[0]["note_ids"] == ["note-1", "note-2"]
    assert submitted[0]["selected_chunk_ids"] == [
        "target-1",
        "target-3",
        "target-4",
        "target-5",
        "target-6",
        "target-7",
        "target-8",
        "target-9",
        "target-10",
        "target-2",
    ]
    assert all(call["route"] != AssistantRoute.CREATE_RETRIEVAL_FILTER for call in provider.calls)


@pytest.mark.anyio
async def test_update_flow_raises_safe_error_when_no_notes_match(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
        retrieval_service=FakeUpdateRetrieval(),  # type: ignore[arg-type]
    )

    with pytest.raises(AssistantError, match="No matching notes were found"):
        await service.submit_update_flow(
            db_session,
            user=user,
            workspace=workspace,
            prompt="A request with no matching notes",
            note_ids=[],
        )


@pytest.mark.anyio
async def test_update_extraction_uses_one_call_without_note_candidates_and_keeps_item_results_scoped(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(
        GeneratedResult(
            kind="answer",
            answer=json.dumps(
                {
                    "kind": "answer",
                    "answer": None,
                    "citations": [],
                    "proposal": None,
                    "items": [
                        {"item_ref": "host-session-session-1-1", "content": "Use PostgreSQL.", "destination_note_names": []},
                        {"item_ref": "host-session-session-1-2", "content": "Launch Friday.", "destination_note_names": []},
                    ],
                }
            ),
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )
    sources = [
        GroundingSource(
            ref="host-session-session-1-1",
            note_id=None,
            attachment_id=None,
            drive_file_id="mcp-host-selected-content",
            name="Architecture Q&A",
            revision_id="session-1",
            source_type="host_selected_content",
            content="Question: Which database? Answer: PostgreSQL",
        ),
        GroundingSource(
            ref="host-session-session-1-2",
            note_id=None,
            attachment_id=None,
            drive_file_id="mcp-host-selected-content",
            name="Meeting excerpt",
            revision_id="session-1",
            source_type="host_selected_content",
            content="Launch is planned for Friday.",
        ),
    ]

    extracted = await service.extract_update_context(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Add these decisions to the architecture note.",
        additional_sources=sources,
    )

    assert len(provider.calls) == 1
    assert provider.calls[0]["prompt"] == "Add these decisions to the architecture note."
    assert provider.sources == sources
    assert all("NOTE CANDIDATE" not in (source.content or "") for source in provider.sources)
    assert all(source.note_id is None for source in provider.sources)
    assert isinstance(extracted, UpdateTargetContext)
    assert extracted.item_contents == (
        ("host-session-session-1-1", "Use PostgreSQL.", ()),
        ("host-session-session-1-2", "Launch Friday.", ()),
    )


@pytest.mark.anyio
async def test_add_to_notes_extraction_logs_scoped_provider_fallback(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    user, workspace = await context(db_session)
    caplog.set_level("INFO", logger="ai_notes.integrations.generative_ai")
    caplog.set_level("INFO", logger="ai_notes.integrations.langchain_provider")

    class Candidate:
        supports_vision = False
        api_key = None
        max_completion_tokens = 800

        def __init__(self, provider_name: str) -> None:
            self.provider_name = provider_name
            self.model = f"{provider_name}-model"
            self.last_response: dict[str, object] | None = None

        def create_input_token_capacity(
            self, *, completion_tokens: int, safety_margin_tokens: int
        ) -> int:
            return 200_000

        async def generate(self, **_: object) -> GeneratedResult:
            self.last_response = {"finish_reason": "stop"}
            return GeneratedResult(
                kind="answer",
                answer=json.dumps(
                    {
                        "kind": "answer",
                        "answer": None,
                        "citations": [],
                        "proposal": None,
                        "items": [
                            {
                                "item_ref": "host-session-session-1-1",
                                "content": "PostgreSQL decision.",
                                "destination_note_names": [],
                            }
                        ],
                    }
                ),
                metadata={"model": self.model},
            )

    class ProviderFailure(Exception):
        status_code = 200
        body = {
            "error": {
                "code": "invalid_request_error",
                "message": "private provider response content",
            }
        }

    class FailingModel:
        def with_structured_output(self, _: object, **__: object) -> "FailingModel":
            return self

        async def ainvoke(self, _: object) -> dict[str, object]:
            raise ProviderFailure()

    class FailingFactory:
        def create(self, **_: object) -> FailingModel:
            return FailingModel()

    failing_provider = LangChainGenerativeAiProvider(
        config=LangChainModelConfig("groq", "groq-model", "https://provider.test/v1", 12, 256),
        factory=FailingFactory(),  # type: ignore[arg-type]
    )

    class CredentialKeys:
        async def provider_key(
            self, *_: object, provider: str, **__: object
        ) -> str | None:
            return "test-key" if provider in {"groq", "openrouter"} else None

    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        credential_service=CredentialKeys(),  # type: ignore[arg-type]
        provider=BestFitGenerativeAiProvider(
            [failing_provider, Candidate("openrouter")]  # type: ignore[list-item]
        ),
    )
    source = GroundingSource(
        ref="host-session-session-1-1",
        note_id=None,
        attachment_id=None,
        drive_file_id="mcp-host-selected-content",
        name="Architecture Q&A",
        revision_id="session-1",
        source_type="host_selected_content",
        content="Question: Which database? Answer: PostgreSQL",
    )

    extracted = await service.extract_update_context(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Add the database decision.",
        additional_sources=[source],
    )

    assert extracted.item_contents == (
        ("host-session-session-1-1", "PostgreSQL decision.", ()),
    )
    assert f"household_id={workspace.id} actor_email=person@example.com" in caplog.text
    assert "operation_id=mcp_add_to_notes_update_extraction:" in caplog.text
    assert "provider=groq model=groq-model disposition=fallback" in caplog.text
    assert (
        "error_code=invalid_request_error status=200 finish_reason=unknown "
        "raw_response=not_captured"
    ) in caplog.text
    assert "provider=openrouter model=openrouter-model" in caplog.text
    assert (
        "disposition=selected fallback_count=1 status=unknown finish_reason=stop "
        "raw_response=not_captured"
    ) in caplog.text
    assert "private provider response content" not in caplog.text
    assert not any(
        record.name == "ai_notes.integrations.langchain_provider"
        and "LLM provider request failed" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.anyio
async def test_update_extraction_batches_sources_with_budgeted_structured_results(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user, workspace = await context(db_session)

    class PerBatchExtractionProvider(FakeProvider):
        async def generate(self, **values: object) -> GeneratedResult:
            sources = values["sources"]
            assert isinstance(sources, list)
            self.sources = sources
            self.calls.append(values)
            items = [
                {
                    "item_ref": source.ref,
                    "content": f"Extracted {source.ref}",
                    "destination_note_names": ["Research Notes"],
                }
                for source in sources
            ]
            return GeneratedResult(
                kind="answer",
                answer=json.dumps(
                    {
                        "kind": "answer",
                        "answer": None,
                        "citations": [],
                        "proposal": None,
                        "items": items,
                    }
                ),
            )

    provider = PerBatchExtractionProvider(GeneratedResult(kind="answer", answer="unused"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )
    expected_sources = [
        GroundingSource(
            ref=f"item-{index}",
            note_id=None,
            attachment_id=None,
            drive_file_id="mcp-host-selected-content",
            name=f"Item {index}",
            revision_id="session-1",
            source_type="host_selected_content",
            content=f"Content for item {index}",
        )
        for index in range(1, 4)
    ]
    packed_calls: list[tuple[list[GroundingSource], dict[str, object]]] = []

    def pack_two_batches(
        _provider: object,
        sources: list[GroundingSource],
        **kwargs: object,
    ) -> list[list[GroundingSource]]:
        packed_calls.append((sources, kwargs))
        return [sources[:2], sources[2:]]

    monkeypatch.setattr(service, "_source_batches", pack_two_batches)

    extracted = await service.extract_update_context(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Apply the shared instruction to each source.",
        additional_sources=expected_sources,
    )

    assert len(packed_calls) == 1
    assert packed_calls[0][0] == expected_sources
    assert len(provider.calls) == 2
    assert [call["max_completion_tokens"] for call in provider.calls] == [500, 500]
    assert "within 2000 characters" in str(provider.calls[0]["instructions"])
    assert "within 2000 characters" in str(provider.calls[1]["instructions"])
    for call in provider.calls:
        prompt_material = " ".join(
            [str(call.get("prompt", "")), *(str(value) for value in call.get("instructions", []))]
        ).casefold()
        assert "character" in prompt_material
        assert "output" in prompt_material
    assert extracted.item_contents == tuple(
        (source.ref, f"Extracted {source.ref}", ("Research Notes",))
        for source in expected_sources
    )


@pytest.mark.anyio
async def test_update_extraction_output_budget_uses_batch_characters_and_provider_caps(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user, workspace = await context(db_session)

    class CappedExtractionProvider(FakeProvider):
        def __init__(self, max_completion_tokens: int) -> None:
            super().__init__(GeneratedResult(kind="answer", answer="unused"))
            self.max_completion_tokens = max_completion_tokens

        async def generate(self, **values: object) -> GeneratedResult:
            sources = values["sources"]
            assert isinstance(sources, list)
            self.sources = sources
            self.calls.append(values)
            return GeneratedResult(
                kind="answer",
                answer=json.dumps(
                    {
                        "kind": "answer",
                        "answer": None,
                        "citations": [],
                        "proposal": None,
                        "items": [
                            {
                                "item_ref": source.ref,
                                "content": "Extracted content",
                                "destination_note_names": [],
                            }
                            for source in sources
                        ],
                    }
                ),
            )

    expected_sources = [
        GroundingSource(
            ref=f"budget-{index}",
            note_id=None,
            attachment_id=None,
            drive_file_id="mcp-host-selected-content",
            name=f"Item {index}",
            revision_id="session-budget",
            source_type="host_selected_content",
            content="x" * character_count,
        )
        for index, character_count in enumerate((0, 9, 10_000, 300_000), start=1)
    ]

    def pack_each_source(
        _provider: object,
        sources: list[GroundingSource],
        **_kwargs: object,
    ) -> list[list[GroundingSource]]:
        return [[source] for source in sources]

    monkeypatch.setattr(AssistantService, "_source_batches", staticmethod(pack_each_source))
    provider = CappedExtractionProvider(max_completion_tokens=65_536)
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )

    await service.extract_update_context(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Apply the instruction to each source.",
        additional_sources=expected_sources,
    )

    assert [call["max_completion_tokens"] for call in provider.calls] == [
        500,
        500,
        1_000,
        30_000,
    ]
    assert [
        next(
            instruction
            for instruction in call["instructions"]
            if "approximate total output" in instruction
        )
        for call in provider.calls
    ] == [
        "Keep this batch's approximate total output within 2000 characters (about 500 output tokens at 4 characters per token).",
        "Keep this batch's approximate total output within 2000 characters (about 500 output tokens at 4 characters per token).",
        "Keep this batch's approximate total output within 4000 characters (about 1000 output tokens at 4 characters per token).",
        "Keep this batch's approximate total output within 120000 characters (about 30000 output tokens at 4 characters per token).",
    ]

    capped_provider = CappedExtractionProvider(max_completion_tokens=900)
    capped_service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=capped_provider,
    )
    await capped_service.extract_update_context(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Apply the instruction to each source.",
        additional_sources=[expected_sources[2]],
    )
    assert capped_provider.calls[0]["max_completion_tokens"] == 900


def test_content_selection_extraction_completion_budget_has_500_token_floor() -> None:
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=SimpleNamespace(max_completion_tokens=2_000),  # type: ignore[arg-type]
    )
    small_source = GroundingSource(
        ref="small-selection",
        note_id=None,
        attachment_id=None,
        drive_file_id="mcp-host-selected-content",
        name="Small selection",
        revision_id="selection-1",
        source_type="host_selected_content",
        content="x" * 1_000,
    )

    assert service._update_extraction_desired_tokens([small_source]) == 100
    assert service._update_extraction_completion_tokens([small_source]) == 500


def test_content_selection_extraction_completion_budget_uses_larger_estimate() -> None:
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=SimpleNamespace(max_completion_tokens=2_000),  # type: ignore[arg-type]
    )
    larger_source = GroundingSource(
        ref="larger-selection",
        note_id=None,
        attachment_id=None,
        drive_file_id="mcp-host-selected-content",
        name="Larger selection",
        revision_id="selection-2",
        source_type="host_selected_content",
        content="x" * 8_000,
    )

    assert service._update_extraction_desired_tokens([larger_source]) == 800
    assert service._update_extraction_completion_tokens([larger_source]) == 800


def test_content_selection_extraction_budget_respects_provider_cap_below_floor() -> None:
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=SimpleNamespace(max_completion_tokens=300),  # type: ignore[arg-type]
    )
    source = GroundingSource(
        ref="capped-selection",
        note_id=None,
        attachment_id=None,
        drive_file_id="mcp-host-selected-content",
        name="Capped selection",
        revision_id="selection-3",
        source_type="host_selected_content",
        content="x" * 1_000,
    )

    assert service._update_extraction_desired_tokens([source]) == 100
    assert service._update_extraction_completion_tokens([source]) == 300


def test_content_selection_batches_use_floor_estimate_for_provider_cap() -> None:
    provider = SimpleNamespace(max_completion_tokens=750)
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,  # type: ignore[arg-type]
    )
    sources = [
        GroundingSource(
            ref=f"batch-selection-{index}",
            note_id=None,
            attachment_id=None,
            drive_file_id="mcp-host-selected-content",
            name=f"Selection {index}",
            revision_id="selection-batch",
            source_type="host_selected_content",
            content="x" * 1_000,
        )
        for index in range(2)
    ]

    batches = service._source_batches(
        provider,  # type: ignore[arg-type]
        sources,
        prompt="Extract useful content from each selection.",
        instructions=[],
        conversation_context=[],
        completion_tokens_for_sources=service._update_extraction_completion_tokens,
        completion_tokens_required_for_sources=service._update_extraction_desired_tokens,
        route=AssistantRoute.EXTRACT_UPDATE_TARGETS,
    )

    assert [[source.ref for source in batch] for batch in batches] == [
        ["batch-selection-0", "batch-selection-1"],
    ]
    assert [
        service._update_extraction_completion_tokens(batch) for batch in batches
    ] == [500]


@pytest.mark.anyio
async def test_update_extraction_chunks_large_single_source_and_merges_fragments(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)

    class FragmentExtractionProvider(FakeProvider):
        max_completion_tokens = 128

        async def generate(self, **values: object) -> GeneratedResult:
            sources = values["sources"]
            assert isinstance(sources, list)
            self.calls.append(values)
            return GeneratedResult(
                kind="answer",
                answer=json.dumps(
                    {
                        "kind": "answer",
                        "answer": None,
                        "citations": [],
                        "proposal": None,
                        "items": [
                            {
                                "item_ref": source.ref,
                                "content": f"cleaned:{source.ref}",
                                "destination_note_names": ["Research Notes", "Shared"],
                            }
                            for source in sources
                        ],
                    }
                ),
            )

    provider = FragmentExtractionProvider(GeneratedResult(kind="answer", answer="unused"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )
    source = GroundingSource(
        ref="large-selected-item",
        note_id=None,
        attachment_id=None,
        drive_file_id="mcp-host-selected-content",
        name="Large selected item",
        revision_id="large-session",
        source_type="host_selected_content",
        content="x" * 25_000,
    )

    extracted = await service.extract_update_context(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Extract actionable content from this item.",
        additional_sources=[source],
    )

    assert len(provider.calls) > 1
    call_refs = [
        item.ref
        for call in provider.calls
        for item in call["sources"]  # type: ignore[union-attr]
    ]
    assert len(call_refs) == len(set(call_refs))
    assert all(ref.startswith("large-selected-item::fragment-") for ref in call_refs)
    assert [call["max_completion_tokens"] for call in provider.calls] == [
        min(
            128,
            max(
                1,
                    max(
                        500,
                        math.ceil(
                            math.ceil(sum(len(source.content or "") for source in call["sources"]) / 4)
                            * 0.4
                        ),
                    ),
            ),
        )
        for call in provider.calls
    ]
    assert extracted.item_contents[0][0] == "large-selected-item"
    assert extracted.item_contents[0][1] == "\n\n".join(f"cleaned:{ref}" for ref in call_refs)
    assert extracted.item_contents[0][2] == ("Research Notes", "Shared")


@pytest.mark.anyio
async def test_update_extraction_chunks_batch_under_provider_cap_and_preserves_source_order(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)

    class FragmentExtractionProvider(FakeProvider):
        max_completion_tokens = 64

        async def generate(self, **values: object) -> GeneratedResult:
            sources = values["sources"]
            assert isinstance(sources, list)
            self.calls.append(values)
            return GeneratedResult(
                kind="answer",
                answer=json.dumps(
                    {
                        "kind": "answer",
                        "answer": None,
                        "citations": [],
                        "proposal": None,
                        "items": [
                            {
                                "item_ref": source.ref,
                                "content": f"part:{source.ref}",
                                "destination_note_names": ["Alpha", "Shared"],
                            }
                            for source in reversed(sources)
                        ],
                    }
                ),
            )

    provider = FragmentExtractionProvider(GeneratedResult(kind="answer", answer="unused"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )
    sources = [
        GroundingSource(
            ref=f"selected-{label}",
            note_id=None,
            attachment_id=None,
            drive_file_id="mcp-host-selected-content",
            name=f"Selected {label}",
            revision_id="batch-session",
            source_type="host_selected_content",
            content=label * 12_000,
        )
        for label in ("a", "b")
    ]

    extracted = await service.extract_update_context(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Extract each selected item.",
        additional_sources=sources,
    )

    assert len(provider.calls) > 1
    assert [call["max_completion_tokens"] for call in provider.calls] == [
        min(
            64,
            max(
                1,
                max(
                    500,
                    math.ceil(
                        math.ceil(sum(len(source.content or "") for source in call["sources"]) / 4)
                        * 0.4
                    ),
                ),
            ),
        )
        for call in provider.calls
    ]
    assert [item[0] for item in extracted.item_contents] == ["selected-a", "selected-b"]
    for item, source in zip(extracted.item_contents, sources, strict=True):
        fragment_refs = sorted(
            (
                fragment.ref
                for call in provider.calls
                for fragment in call["sources"]  # type: ignore[union-attr]
                if fragment.ref.startswith(f"{source.ref}::fragment-")
            ),
            key=lambda ref: int(ref.rsplit("-", 1)[1]),
        )
        assert fragment_refs
        assert item[1] == "\n\n".join(f"part:{ref}" for ref in fragment_refs)
        assert item[2] == ("Alpha", "Shared")


@pytest.mark.anyio
async def test_update_extraction_retries_mismatched_multi_source_batch_individually(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user, workspace = await context(db_session)

    class MismatchedBatchProvider(FakeProvider):
        async def generate(self, **values: object) -> GeneratedResult:
            sources = values["sources"]
            assert isinstance(sources, list)
            self.calls.append(values)
            refs = [source.ref for source in sources]
            if len(refs) > 1:
                items = [{"item_ref": refs[0], "content": "wrong batch response"}]
            else:
                items = [{"item_ref": refs[0], "content": f"Cleaned {refs[0]}"}]
            return GeneratedResult(
                kind="answer",
                answer=json.dumps(
                    {
                        "kind": "answer",
                        "answer": None,
                        "citations": [],
                        "proposal": None,
                        "items": items,
                    }
                ),
            )

    provider = MismatchedBatchProvider(GeneratedResult(kind="answer", answer="unused"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )
    sources = [
        GroundingSource(
            ref=f"item-{letter}",
            note_id=None,
            attachment_id=None,
            drive_file_id="mcp-host-selected-content",
            name=f"Item {letter}",
            revision_id="session-1",
            source_type="host_selected_content",
            content=f"Selected {letter}",
        )
        for letter in ("a", "b")
    ]
    monkeypatch.setattr(service, "_source_batches", lambda *_args, **_kwargs: [sources])

    extracted = await service.extract_update_context(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Apply this instruction.",
        additional_sources=sources,
    )

    assert [len(call["sources"]) for call in provider.calls] == [2, 1, 1]
    assert all(call["prompt"] == "Apply this instruction." for call in provider.calls)
    assert [call["max_completion_tokens"] for call in provider.calls] == [500, 500, 500]
    assert [source.ref for source in provider.calls[1]["sources"]] == ["item-a"]
    assert [source.ref for source in provider.calls[2]["sources"]] == ["item-b"]
    assert extracted.item_contents == (
        ("item-a", "Cleaned item-a", ()),
        ("item-b", "Cleaned item-b", ()),
    )


@pytest.mark.anyio
async def test_update_extraction_returns_structured_destinations_per_item_and_preserves_batch_refs(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user, workspace = await context(db_session)

    class PerItemDestinationProvider(FakeProvider):
        async def generate(self, **values: object) -> GeneratedResult:
            batch_sources = values["sources"]
            assert isinstance(batch_sources, list)
            self.calls.append(values)
            self.sources.extend(batch_sources)
            items = [
                {
                    "item_ref": source.ref,
                    "content": f"Extracted {source.ref}",
                    "destination_note_names": {
                        "item-a": ["Note A"],
                        "item-b": ["Note B"],
                        "item-c": ["Note A", "Note B"],
                    }[source.ref],
                }
                for source in batch_sources
            ]
            return GeneratedResult(
                kind="answer",
                answer=json.dumps(
                    {
                        "kind": "answer",
                        "answer": None,
                        "citations": [],
                        "proposal": None,
                        "items": items,
                    }
                ),
            )

    provider = PerItemDestinationProvider(GeneratedResult(kind="answer", answer="unused"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )
    sources = [
        GroundingSource(
            ref=f"item-{letter.lower()}",
            note_id=None,
            attachment_id=None,
            drive_file_id="mcp-host-selected-content",
            name=f"Item {letter}",
            revision_id="session-1",
            source_type="host_selected_content",
            content=f"Selected evidence {letter}",
        )
        for letter in "ABC"
    ]
    monkeypatch.setattr(
        service,
        "_source_batches",
        lambda _provider, all_sources, **_kwargs: [
            [all_sources[0], all_sources[1]],
            [all_sources[2]],
        ],
    )

    extracted = await service.extract_update_context(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Apply this shared instruction independently to every selected item.",
        additional_sources=sources,
    )

    assert len(provider.calls) == 2
    assert [[source.ref for source in call["sources"]] for call in provider.calls] == [
        ["item-a", "item-b"],
        ["item-c"],
    ]
    assert provider.sources == sources
    assert all(source.note_id is None for source in provider.sources)
    assert all(source.source_type == "host_selected_content" for source in provider.sources)
    assert extracted.item_contents == tuple(
        (source.ref, f"Extracted {source.ref}", destinations)
        for source, destinations in zip(
            sources,
            (("Note A",), ("Note B",), ("Note A", "Note B")),
            strict=True,
        )
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "batch_items",
    [
        [{"item_ref": "selected", "content": "one"}, {"item_ref": "selected", "content": "duplicate"}],
        [{"item_ref": "unknown", "content": "unmapped"}],
        [],
    ],
)
async def test_update_extraction_rejects_duplicate_unknown_or_missing_refs_within_batch(
    db_session: AsyncSession,
    batch_items: list[dict[str, str]],
) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(
        GeneratedResult(
            kind="answer",
            answer=json.dumps(
                {
                    "kind": "answer",
                    "answer": None,
                    "citations": [],
                    "proposal": None,
                    "items": batch_items,
                }
            ),
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )
    source = GroundingSource(
        ref="selected",
        note_id=None,
        attachment_id=None,
        drive_file_id="mcp-host-selected-content",
        name="Selected item",
        revision_id="session-1",
        source_type="host_selected_content",
        content="Selected content",
    )

    with pytest.raises(GenerativeAiError, match="item references|invalid output"):
        await service.extract_update_context(
            db_session,
            user=user,
            workspace=workspace,
            prompt="Apply this instruction.",
            additional_sources=[source],
        )


@pytest.mark.anyio
async def test_update_extraction_rejects_mismatched_selected_item_refs(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(
        GeneratedResult(
            kind="answer",
            answer=json.dumps(
                {
                    "kind": "answer",
                    "answer": None,
                    "citations": [],
                    "proposal": None,
                        "items": [{"item_ref": "unknown-item", "content": "unmapped", "destination_note_names": []}],
                }
            ),
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )
    source = GroundingSource(
        ref="selected-item",
        note_id=None,
        attachment_id=None,
        drive_file_id="mcp-host-selected-content",
        name="Selected item",
        revision_id="session-1",
        source_type="host_selected_content",
        content="Selected content",
    )

    with pytest.raises(GenerativeAiError, match="mismatched item references"):
        await service.extract_update_context(
            db_session,
            user=user,
            workspace=workspace,
            prompt="Apply this instruction to each item.",
            additional_sources=[source],
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("chunk_ref", "destination_id", "error_match"),
    [
        ("not-the-supplied-chunk", "General", "mismatched chunk references"),
        ("clean-chunk-1", "unauthorized-note", "disallowed destination"),
    ],
)
async def test_unmapped_update_routing_rejects_invalid_refs_and_destinations(
    db_session: AsyncSession,
    chunk_ref: str,
    destination_id: str,
    error_match: str,
) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(
        GeneratedResult(
            kind="answer",
            answer=json.dumps(
                {
                    "kind": "answer",
                    "answer": None,
                    "citations": [],
                    "proposal": None,
                    "assignments": [
                        {"chunk_ref": chunk_ref, "destination_id": destination_id}
                    ],
                }
            ),
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )

    with pytest.raises(GenerativeAiError, match=error_match):
        await service.route_unmapped_update_chunks(
            db_session,
            user=user,
            workspace=workspace,
            prompt="Route the unmatched update.",
            chunks=[("clean-chunk-1", "Cleaned update evidence")],
            allowed_notes=[("mapped-note", "Mapped note")],
        )


class PerSelectedNoteUpdateProvider(FakeProvider):
    async def generate(self, **values: object) -> GeneratedResult:
        sources = values["sources"]
        assert isinstance(sources, list) and len(sources) == 1
        source = sources[0]
        assert isinstance(source, GroundingSource) and source.note_id is not None
        self.result = GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="update_note",
                target_id=source.note_id,
                name=source.name,
                content="# Updated\nSelected note changed.",
                tag_ids=(),
                preview=f"Update {source.name}.",
                reason="Requested update.",
                source_refs=(source.ref,),
            ),
        )
        return await super().generate(**values)


class FakeWorkspaceRetrievalService:
    async def retrieve(
        self,
        *_: object,
        revisions_by_note_id: dict[str, str],
        revisions_by_attachment_id: dict[str, str] | None = None,
        prompt: str,
        **__: object,
    ) -> list[RetrievedChunk]:
        section = "Timeline" if "timeline" in prompt.casefold() else "Plan"
        chunks = [
            RetrievedChunk(
                chunk_id=f"chunk-{note_id}",
                note_id=note_id,
                attachment_id=None,
                source_type="note",
                drive_file_id=f"drive-{note_id}",
                name="Plan.md",
                revision_id=revision_id,
                text=f"Relevant {section} evidence.",
                section_path=(section,),
                line_start=1,
                line_end=2,
                embedding=(1.0, 0.0),
                card_description=f"{section} evidence",
                card_topics=(section.casefold(),),
            )
            for note_id, revision_id in revisions_by_note_id.items()
        ]
        chunks.extend(
            RetrievedChunk(
                chunk_id=f"attachment-chunk-{attachment_id}",
                note_id=None,
                attachment_id=attachment_id,
                source_type="attachment",
                drive_file_id=f"drive-{attachment_id}",
                name="Meeting notes",
                revision_id=revision_id,
                text="Source document evidence for the requested update.",
                section_path=("Source",),
                line_start=1,
                line_end=2,
                embedding=(1.0, 0.0),
                card_description="Launch decision summary",
                card_topics=("decision",),
            )
            for attachment_id, revision_id in (revisions_by_attachment_id or {}).items()
        )
        return chunks

    async def retrieve_workspace(self, *_: object, **__: object) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id="chunk-1",
                note_id="note-1",
                attachment_id=None,
                source_type="note",
                drive_file_id="drive-note-1",
                name="Plan.md",
                revision_id="revision-1",
                text="Ship the assistant this week.",
                section_path=("Plan",),
                line_start=2,
                line_end=2,
            )
        ]


@pytest.mark.anyio
async def test_card_context_returns_no_evidence_when_query_embedding_is_unavailable() -> None:
    def chunk(ordinal: int, heading: str) -> ContentChunk:
        return ContentChunk(
            id=f"chunk-{ordinal}",
            workspace_id="workspace",
            content_extraction_id="extraction",
            ordinal=ordinal,
            text=f"Evidence {ordinal}",
            section_path=[heading],
            page_start=None,
            page_end=None,
            line_start=None,
            line_end=None,
            character_start=0,
            character_end=10,
            content_checksum=f"checksum-{ordinal}",
            search_text=f"{heading} evidence",
        )

    class FakeReranker:
        def score(self, _instruction: str, texts: list[str]) -> list[float]:
            return list(range(len(texts)))

    builder = CardContextBuilder(
        provider_name="groq",
        model="test",
        reranker=FakeReranker(),
        rerank_retention_fraction=0.15,
    )

    async def rows(
        *_: object,
    ) -> list[tuple[ContentChunk, ChunkCard, str | None, str | None, str, str]]:
        return [
            (
                chunk(2, "Later"),
                ChunkCard(description="Useful later detail", importance="core", coverage_roles=[]),
                "note",
                None,
                "note",
                "revision",
            ),
            (
                chunk(1, "First"),
                ChunkCard(description="Useful first detail", importance="core", coverage_roles=[]),
                "note",
                None,
                "note",
                "revision",
            ),
            (
                chunk(3, "Later"),
                ChunkCard(description="Filler", importance="boilerplate", coverage_roles=[]),
                "note",
                None,
                "note",
                "revision",
            ),
        ]

    builder._rows = rows  # type: ignore[method-assign]
@pytest.mark.anyio
async def test_card_context_topic_hybrid_fuses_topics_with_relative_max_filter() -> None:
    class Reranker:
        def score(self, _: str, chunks: list[str]) -> list[float]:
            assert all(
                all(label in chunk for label in ("Heading:", "Topics:", "Description:", "Chunk:"))
                for chunk in chunks
            )
            return [1.0 if "keep" in chunk else -1.0 for chunk in chunks]

    def row(index: int, *, keep: bool) -> tuple[ContentChunk, ChunkCard, None, str, str, str]:
        chunk = ContentChunk(
            id=f"chunk-{index}", workspace_id="workspace", content_extraction_id="extraction",
            ordinal=index, text=f"{'keep' if keep else 'drop'} evidence {index}",
            section_path=[f"Section {index}"], page_start=None, page_end=None, line_start=None,
            line_end=None, character_start=0, character_end=10, content_checksum=f"sum-{index}",
            search_text="evidence",
        )
        card = ChunkCard(
            description=f"topic evidence {index}", section_topic=f"Section {index}",
            topics=["relativity"], description_vector_data=[1.0, 0.0] if keep else [0.0, 1.0], importance="core",
            coverage_roles=[],
        )
        return chunk, card, None, "attachment", "attachment", "revision"

    builder = CardContextBuilder(provider_name="groq", model="test", reranker=Reranker())

    async def rows(*_: object) -> list[tuple[ContentChunk, ChunkCard, None, str, str, str]]:
        return [row(index, keep=index < 12) for index in range(25)]

    builder._rows = rows  # type: ignore[method-assign]
    context = await builder.build_topic_hybrid_context(
        None, workspace_id="workspace", attachment_revisions={"attachment": "revision"},
        instruction="explain relativity", topics=["relativity"], query_vector=(1.0, 0.0),
    )

    assert context is not None
    assert len(context.chunks) == 12
    assert all("keep" in item[0].text for item in context.chunks)


@pytest.mark.anyio
async def test_card_context_broad_document_uses_topics_as_metadata_lexical_filter() -> None:
    def row(chunk_id: str, topic: str) -> tuple[ContentChunk, ChunkCard, None, str, str, str]:
        chunk = ContentChunk(
            id=chunk_id, workspace_id="workspace", content_extraction_id="extraction", ordinal=1,
            text=f"{topic} evidence", section_path=[topic], page_start=None, page_end=None,
            line_start=None, line_end=None, character_start=0, character_end=10,
            content_checksum=f"sum-{chunk_id}", search_text=f"{topic} evidence",
        )
        card = ChunkCard(
            description=f"{topic} evidence", document_title="outline — Plan",
            document_title_candidates=["outline", "Plan"], section_topic=topic,
            topics=[topic], description_vector_data=[1.0, 0.0], importance="core",
            coverage_roles=[],
        )
        return chunk, card, None, "attachment", "attachment", "revision"

    builder = CardContextBuilder(provider_name="groq", model="test")

    async def rows(*_: object) -> list[tuple[ContentChunk, ChunkCard, None, str, str, str]]:
        return [row(f"matching-{index}", "retrieval") for index in range(10)] + [
            row("other", "cooking")
        ]

    builder._rows = rows  # type: ignore[method-assign]
    context = await builder.build_broad_document_context(
        None, workspace_id="workspace", attachment_revisions={"attachment": "revision"},
        instruction="Create a broad note", topics=["retrieval"], query_vector=(),
    )

    assert context is not None
    assert len(context.chunks) == 10
    assert all(item[0].id.startswith("matching-") for item in context.chunks)


@pytest.mark.anyio
async def test_create_retrieval_router_extracts_topics_without_title_context() -> None:
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )
    provider = FakeProvider(
        GeneratedResult(
            kind="answer",
            answer=(
                '{"document_title":"Physics Primer","section_topic":"Relativity",'
                '"has_equation":true,"has_table":false,"retrieval_path":"topic_hybrid",'
                '"topics":["relativity equation"]}'
            ),
        )
    )

    filters = await service._create_retrieval_filters(
        provider=provider, prompt="Use the relativity equation.", safety_identifier="safe",
        api_key=None, api_keys={},
    )

    assert filters == {
        "document_title": "Physics Primer", "section_topic": "Relativity",
        "has_equation": True, "has_table": False,
        "retrieval_path": "topic_hybrid", "topics": ["relativity equation"],
    }
    assert provider.calls[0]["max_completion_tokens"] == 1600
    assert "AVAILABLE DOCUMENT TITLES" not in str(provider.calls[0]["prompt"])


@pytest.mark.anyio
async def test_answer_retrieval_router_uses_structured_provider_decision() -> None:
    provider = FakeProvider(GeneratedResult(
        kind="answer",
        answer=json.dumps({
            "retrieval_path": "topic_hybrid", "document_title": "Launch Brief",
            "section_topic": "Approvals", "topics": ["owner approval", "deadline"],
        }),
    ))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )

    decision = await service._answer_retrieval_decision(
        provider=provider, prompt='What does "Launch Brief" say about approvals?',
        workspace=SimpleNamespace(id="workspace"),  # type: ignore[arg-type]
        user=SimpleNamespace(id="user", email="Owner@Example.Test"),  # type: ignore[arg-type]
        safety_identifier="safe", api_key=None, api_keys={}, enabled_models={},
        session=None,  # type: ignore[arg-type]
    )

    assert decision.strategy == RetrievalStrategy.TOPIC_HYBRID
    assert decision.constraints.document_title == "Launch Brief"
    assert decision.constraints.section_topic == "Approvals"
    assert decision.topics == ("owner approval", "deadline")
    assert provider.calls[0]["route"] == AssistantRoute.ANSWER_RETRIEVAL_ROUTER
    assert provider.calls[0]["sources"] == []


@pytest.mark.anyio
@pytest.mark.parametrize("failure", ["malformed", "provider_error"])
async def test_answer_retrieval_router_falls_back_when_provider_fails(failure: str) -> None:
    class FailingProvider(FakeProvider):
        async def generate(self, **values: object) -> GeneratedResult:
            self.calls.append(values)
            if failure == "provider_error":
                raise GenerativeAiError("Router unavailable")
            return GeneratedResult(kind="answer", answer="not-json")

    provider = FailingProvider(GeneratedResult(kind="answer", answer="unused"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )

    decision = await service._answer_retrieval_decision(
        provider=provider, prompt="Summarize the whole project plan.",
        workspace=SimpleNamespace(id="workspace"),  # type: ignore[arg-type]
        user=SimpleNamespace(id="user", email="owner@example.test"),  # type: ignore[arg-type]
        safety_identifier="safe", api_key=None, api_keys={}, enabled_models={},
        session=None,  # type: ignore[arg-type]
    )

    assert decision.strategy == RetrievalStrategy.BROAD_DOCUMENT
    assert len(provider.calls) == 1


@pytest.mark.anyio
async def test_explicit_answer_strategy_skips_llm_router(db_session: AsyncSession) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(GeneratedResult(kind="answer", answer="A grounded answer."))

    class NamedWorkspace(FakeWorkspaceService):
        async def get_note(self, *_: object, note_id: str, **__: object) -> NoteView:
            return NoteView(
                id=note_id, drive_file_id=f"drive-{note_id}", name="neetcode_150.md",
                mime_type="text/markdown", parent_ids=("root",), trashed=False,
                modified_at=datetime.now(UTC), revision_id="revision-1",
                content="problem evidence", extraction_status="indexed",
            )

    class NamedRetrieval:
        calls: list[dict[str, object]] = []

        async def retrieve_workspace(self, *_: object, **kwargs: object) -> list[RetrievedChunk]:
            self.calls.append(kwargs)
            return [RetrievedChunk(
                chunk_id="neetcode-chunk", note_id="note-1", attachment_id=None,
                source_type="note", drive_file_id="drive-note-1", name="neetcode_150.md",
                revision_id="revision-1", text="problem evidence", section_path=("Arrays",),
                line_start=1, line_end=1,
            )]

    retrieval = NamedRetrieval()
    service = AssistantService(
        workspace_service=NamedWorkspace(),  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=retrieval,  # type: ignore[arg-type]
    )

    async def unexpected_router(**_: object) -> None:
        raise AssertionError("Explicit strategy must bypass the LLM router")

    service._answer_retrieval_decision = unexpected_router  # type: ignore[method-assign]
    reply = await service.submit(
        db_session, user=user, workspace=workspace, prompt="fetch me problems from neetcode_150",
        note_ids=[], explicit_route="answer_from_notes", grounding_scope="workspace",
        retrieval_strategy=RetrievalStrategy.BROAD_DOCUMENT,
    )

    assert reply.retrieval_strategy == RetrievalStrategy.BROAD_DOCUMENT
    assert retrieval.calls[0]["document_title"] == "neetcode_150"
    assert all(call["route"] != AssistantRoute.ANSWER_RETRIEVAL_ROUTER for call in provider.calls)


@pytest.mark.anyio
async def test_auto_answer_route_flows_from_router_through_retrieval_to_reply(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    events: list[str] = []

    class RoutingProvider(FakeProvider):
        async def generate(self, **values: object) -> GeneratedResult:
            route = values["route"]
            self.calls.append(values)
            events.append(str(route))
            if route == AssistantRoute.ANSWER_RETRIEVAL_ROUTER:
                return GeneratedResult(kind="answer", answer=json.dumps({
                    "retrieval_path": "topic_hybrid", "document_title": "Plan",
                    "section_topic": "Launch", "topics": ["approval"],
                }))
            assert route == AssistantRoute.ANSWER_FROM_NOTES
            return GeneratedResult(
                kind="answer", answer="The launch was approved.",
                citations=(GeneratedCitation("chunk-chunk-1"),),
            )

    provider = RoutingProvider(GeneratedResult(kind="answer", answer="unused"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )
    original_workspace_sources = service._workspace_sources
    chosen_strategies: list[RetrievalStrategy] = []

    async def capture_workspace_sources(*args: object, **kwargs: object) -> list[GroundingSource]:
        events.append("retrieval")
        chosen_strategies.append(kwargs["strategy"])  # type: ignore[arg-type]
        return await original_workspace_sources(*args, **kwargs)  # type: ignore[arg-type]

    service._workspace_sources = capture_workspace_sources  # type: ignore[method-assign]
    reply = await service.submit(
        db_session, user=user, workspace=workspace,
        prompt="What does the Plan say about launch approval?", note_ids=[],
        explicit_route="answer_from_notes", grounding_scope="workspace",
    )

    assert events == [
        str(AssistantRoute.ANSWER_RETRIEVAL_ROUTER), "retrieval",
        str(AssistantRoute.ANSWER_FROM_NOTES),
    ]
    assert chosen_strategies == [RetrievalStrategy.TOPIC_HYBRID]
    assert reply.retrieval_strategy == RetrievalStrategy.TOPIC_HYBRID
    assert reply.answer == "The launch was approved."


@pytest.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


async def context(session: AsyncSession) -> tuple[User, Workspace]:
    user = User(google_subject="assistant-user", email="Person@Example.com")
    workspace = Workspace(name="Assistant Notes")
    session.add_all([user, workspace])
    await session.commit()
    return user, workspace


@pytest.mark.anyio
async def test_provider_truncation_is_logged_and_saved_on_assistant_run(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="ai_notes.services.assistant")
    user, workspace = await context(db_session)

    class TruncatedProvider(FakeProvider):
        async def generate(self, **_: object) -> GeneratedResult:
            raise GenerativeAiError(
                "Provider returned an incomplete response.",
                error_code="provider_truncated",
                metadata={"finish_reason": "length"},
            )

    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=TruncatedProvider(GeneratedResult(kind="answer", answer="unused")),
    )

    with pytest.raises(GenerativeAiError) as raised:
        await service.submit(
            db_session,
            user=user,
            workspace=workspace,
            prompt="What is the answer?",
            note_ids=[],
            explicit_route=AssistantRoute.GENERAL_ANSWER.value,
        )

    run = await db_session.scalar(select(AiRun).order_by(AiRun.created_at.desc()))
    assert run is not None
    assert run.status == "failed"
    assert run.error_code == "provider_truncated"
    assert raised.value.metadata["finish_reason"] == "length"
    assert (
        f"household_id={workspace.id} actor_email=person@example.com "
        f"run_id={run.id} error_code=provider_truncated finish_reason=length"
    ) in caplog.text


@pytest.mark.anyio
async def test_fallback_success_logs_truncated_provider_attempt_with_household_context(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="ai_notes.services.assistant")
    user, workspace = await context(db_session)
    run = AiRun(
        workspace_id=workspace.id,
        conversation_id=None,
        requested_by_user_id=user.id,
        operation=AssistantRoute.GENERAL_ANSWER.value,
        status="running",
        provider="best_fit",
        model="best-fit",
        input_references=[],
    )
    db_session.add(run)
    await db_session.commit()

    class Candidate:
        supports_vision = False
        api_key = None

        def __init__(self, name: str, capacity: int, fail: bool = False) -> None:
            self.provider_name = name
            self.model = f"{name}-model"
            self.capacity = capacity
            self.fail = fail
            self.last_response: dict[str, object] | None = None

        def create_input_token_capacity(
            self, *, completion_tokens: int, safety_margin_tokens: int
        ) -> int:
            return self.capacity

        async def generate(self, **_: object) -> GeneratedResult:
            if self.fail:
                self.last_response = {
                    "finish_reason": "length",
                    "error_code": "provider_truncated",
                }
                raise GenerativeAiError(
                    "Provider returned an incomplete response.",
                    error_code="provider_truncated",
                    metadata={"finish_reason": "length"},
                )
            return GeneratedResult(
                kind="answer", answer="Fallback answer.", metadata={"model": self.model}
            )

    dispatcher = BestFitGenerativeAiProvider(
        [Candidate("groq", 10_000, fail=True), Candidate("openrouter", 20_000)]  # type: ignore[list-item]
    )
    audited = _AuditedProvider(
        provider=dispatcher,
        audit=None,
        session=db_session,
        workspace=workspace,
        user=user,
        run=run,
    )

    result = await audited.generate(
        prompt="Answer this general question.",
        route=AssistantRoute.GENERAL_ANSWER,
        sources=[],
        instructions=[],
        safety_identifier="test",
        api_keys={"groq": "secret", "openrouter": "secret"},
    )

    assert result.answer == "Fallback answer."
    assert result.metadata["selected_provider"] == "openrouter"
    assert result.metadata["fallback_count"] == 1
    assert (
        f"household_id={workspace.id} actor_email=person@example.com "
        f"run_id={run.id} provider=groq model=groq-model "
        "disposition=fallback reason=provider_truncated "
        "error_code=provider_truncated finish_reason=length"
    ) in caplog.text


@pytest.mark.anyio
async def test_langchain_length_finish_reason_falls_back_and_logs_provider_attempt(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="ai_notes.services.assistant")
    user, workspace = await context(db_session)
    run = AiRun(
        workspace_id=workspace.id,
        conversation_id=None,
        requested_by_user_id=user.id,
        operation=AssistantRoute.GENERAL_ANSWER.value,
        status="running",
        provider="best_fit",
        model="best-fit",
        input_references=[],
    )
    db_session.add(run)
    await db_session.commit()

    async def truncated_response(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert payload["model"] == "groq-model"
        assert payload["response_format"]["type"] == "json_schema"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-truncated",
                "object": "chat.completion",
                "created": 0,
                "model": "groq-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": '{"kind":"answer","answer":"partial"',
                        },
                        "finish_reason": "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 256,
                    "total_tokens": 259,
                },
            },
        )

    http_client = httpx.AsyncClient(
        transport=httpx.MockTransport(truncated_response)
    )

    class HttpFactory:
        def create(self, *, config: LangChainModelConfig, api_key: str) -> ChatOpenAI:
            return ChatOpenAI(
                model=config.model,
                api_key=api_key,
                base_url=config.base_url,
                http_async_client=http_client,
                timeout=config.timeout_seconds,
                max_completion_tokens=config.max_completion_tokens,
                max_retries=0,
                temperature=0,
                use_responses_api=False,
            )

    class FallbackCandidate:
        provider_name = "openrouter"
        model = "openrouter-model"
        api_key = None
        supports_vision = False

        def create_input_token_capacity(
            self, *, completion_tokens: int, safety_margin_tokens: int
        ) -> int:
            return 30_000

        async def generate(self, **_: object) -> GeneratedResult:
            return GeneratedResult(
                kind="answer", answer="Fallback answer.", metadata={"model": self.model}
            )

    truncated_provider = LangChainGenerativeAiProvider(
        config=LangChainModelConfig(
            "groq", "groq-model", "https://provider.test/v1", 12, 256,
            structured_output="json_schema", context_window_tokens=20_000,
        ),
        factory=HttpFactory(),  # type: ignore[arg-type]
    )
    dispatcher = BestFitGenerativeAiProvider(
        [truncated_provider, FallbackCandidate()]  # type: ignore[list-item]
    )
    audited = _AuditedProvider(
        provider=dispatcher,
        audit=None,
        session=db_session,
        workspace=workspace,
        user=user,
        run=run,
    )

    try:
        result = await audited.generate(
            prompt="Answer this general question.",
            route=AssistantRoute.GENERAL_ANSWER,
            sources=[],
            instructions=[],
            safety_identifier="test",
            api_keys={"groq": "groq-secret", "openrouter": "openrouter-secret"},
        )
    finally:
        await http_client.aclose()

    assert result.answer == "Fallback answer."
    assert result.metadata["selected_provider"] == "openrouter"
    assert result.metadata["fallback_count"] == 1
    assert truncated_provider.last_response == {
        "model": "groq-model",
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 256,
            "total_tokens": 259,
        },
        "finish_reason": "length",
        "error_code": "provider_truncated",
    }
    assert (
        f"household_id={workspace.id} actor_email=person@example.com "
        f"run_id={run.id} provider=groq model=groq-model "
        "disposition=fallback reason=provider_truncated "
        "error_code=provider_truncated finish_reason=length"
    ) in caplog.text


@pytest.mark.anyio
async def test_http_200_invalid_structured_response_is_logged_before_fallback(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO", logger="ai_notes.services.assistant")
    user, workspace = await context(db_session)
    run = AiRun(
        workspace_id=workspace.id,
        conversation_id=None,
        requested_by_user_id=user.id,
        operation=AssistantRoute.GENERAL_ANSWER.value,
        status="running",
        provider="best_fit",
        model="best-fit",
        input_references=[],
    )
    db_session.add(run)
    await db_session.commit()
    secret_marker = "private-schema-response-marker"

    async def invalid_response(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-invalid-schema",
                "object": "chat.completion",
                "created": 0,
                "model": "groq-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f'{{"unexpected":"{secret_marker}"}}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(invalid_response))

    class HttpFactory:
        def create(self, *, config: LangChainModelConfig, api_key: str) -> ChatOpenAI:
            return ChatOpenAI(
                model=config.model,
                api_key=api_key,
                base_url=config.base_url,
                http_async_client=http_client,
                timeout=config.timeout_seconds,
                max_completion_tokens=config.max_completion_tokens,
                max_retries=0,
                temperature=0,
                use_responses_api=False,
            )

    class FallbackCandidate:
        provider_name = "openrouter"
        model = "openrouter-model"
        api_key = None
        supports_vision = False

        def create_input_token_capacity(
            self, *, completion_tokens: int, safety_margin_tokens: int
        ) -> int:
            return 30_000

        async def generate(self, **_: object) -> GeneratedResult:
            return GeneratedResult(
                kind="answer", answer="Fallback answer.", metadata={"model": self.model}
            )

    invalid_provider = LangChainGenerativeAiProvider(
        config=LangChainModelConfig(
            "groq", "groq-model", "https://provider.test/v1", 12, 256,
            structured_output="json_schema", context_window_tokens=20_000,
        ),
        factory=HttpFactory(),  # type: ignore[arg-type]
    )
    audited = _AuditedProvider(
        provider=BestFitGenerativeAiProvider(
            [invalid_provider, FallbackCandidate()]  # type: ignore[list-item]
        ),
        audit=None,
        session=db_session,
        workspace=workspace,
        user=user,
        run=run,
    )
    try:
        result = await audited.generate(
            prompt=f"Question containing {secret_marker}",
            route=AssistantRoute.GENERAL_ANSWER,
            sources=[],
            instructions=[],
            safety_identifier="test",
            api_keys={"groq": "private-api-key", "openrouter": "private-api-key"},
        )
    finally:
        await http_client.aclose()

    assert result.answer == "Fallback answer."
    assert result.metadata["selected_provider"] == "openrouter"
    assert result.metadata["fallback_count"] == 1
    assert "disposition=fallback reason=invalid_structured_response" in caplog.text
    assert "error_code=invalid_structured_response finish_reason=none" in caplog.text
    assert "disposition=selected" in caplog.text
    assert "provider=openrouter model=openrouter-model fallback_count=1" in caplog.text
    assert f"household_id={workspace.id} actor_email=person@example.com run_id={run.id}" in caplog.text
    assert secret_marker not in caplog.text
    assert "private-api-key" not in caplog.text


@pytest.mark.anyio
async def test_assistant_request_replay_returns_completed_response_without_reexecution(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    auth = AuthContext(user=user, workspace=workspace)
    payload = AssistantRequest(prompt="Summarize this note.", note_ids=["note-1"])
    claimed = await _claim_request_replay(
        db_session, auth=auth, payload=payload, idempotency_key="same-request"
    )
    assert not isinstance(claimed, AssistantResponse)
    response = AssistantResponse(
        conversation_id="conversation-1", run_id="run-1", route="answer_from_notes",
        kind="answer", answer="Summary", citations=[], approval_id=None, proposal=None,
    )
    await _complete_request_replay(db_session, claimed, response)

    record = await db_session.scalar(select(AssistantRequestReplay))
    assert record is not None
    assert record.response_payload is None
    with pytest.raises(HTTPException, match="already being processed"):
        await _claim_request_replay(
            db_session, auth=auth, payload=payload, idempotency_key="same-request"
        )


def test_explicit_action_commands_override_response_mode() -> None:
    route, prompt, response_mode = AssistantService._resolve_request(
        prompt="/update Change the deadline.",
        explicit_route=None,
        response_mode="combined",
    )

    assert route == AssistantRoute.UPDATE_NOTE
    assert prompt == "Change the deadline."
    assert response_mode is None


def test_explicit_action_route_alias_overrides_response_mode() -> None:
    route, prompt, response_mode = AssistantService._resolve_request(
        prompt="Change the deadline.",
        explicit_route="/update",
        response_mode="combined",
    )

    assert route == AssistantRoute.UPDATE_NOTE
    assert prompt == "Change the deadline."
    assert response_mode is None


def test_response_mode_controls_requests_without_an_action_command() -> None:
    route, prompt, response_mode = AssistantService._resolve_request(
        prompt="Please create a note about the meeting.",
        explicit_route=None,
        response_mode="general",
    )

    assert route == AssistantRoute.GENERAL_ANSWER
    assert prompt == "Please create a note about the meeting."
    assert response_mode == "general"


@pytest.mark.parametrize(
    "legacy_route",
    ["search_notes", "summarize", "extract_tasks", "organize_notes", "manage_topics"],
)
def test_legacy_assistant_routes_are_not_supported(legacy_route: str) -> None:
    with pytest.raises(AssistantError, match="not supported"):
        AssistantService._resolve_request(
            prompt="Find my onboarding plan.",
            explicit_route=legacy_route,
            response_mode=None,
        )


def test_action_command_without_a_request_uses_a_default_prompt() -> None:
    route, prompt, response_mode = AssistantService._resolve_request(
        prompt="/create",
        explicit_route=None,
        response_mode="notes",
    )

    assert route == AssistantRoute.CREATE_NOTE
    assert prompt == (
        "Create a clear, well-structured note from the selected context. "
        "If no context is selected, create a useful note appropriate to the workspace."
    )
    assert response_mode is None


def test_explicit_empty_update_route_uses_a_default_prompt() -> None:
    route, prompt, response_mode = AssistantService._resolve_request(
        prompt="",
        explicit_route="/update",
        response_mode=None,
    )

    assert route == AssistantRoute.UPDATE_NOTE
    assert prompt == (
        "Update the selected note using the selected context. Preserve accurate existing "
        "content and make only well-supported improvements."
    )
    assert response_mode is None


def test_section_patches_change_only_the_named_markdown_section() -> None:
    updated = AssistantService._apply_section_patches(
        "# Plan\nKeep this.\n\n# Timeline\nOld date.\n",
        (SectionPatch("Timeline", "replace", "New date."),),
    )

    assert updated == "# Plan\nKeep this.\n\n# Timeline\nNew date.\n"


@pytest.mark.parametrize(
    ("operation", "patch_content", "expected"),
    [
        (
            "add",
            "Added detail.",
            "# Parent\n## Child\nExisting detail.\nAdded detail.\n## Sibling\nKeep sibling.\n",
        ),
        (
            "replace",
            "Replacement detail.",
            "# Parent\n## Child\nReplacement detail.\n## Sibling\nKeep sibling.\n",
        ),
        (
            "remove",
            "",
            "# Parent\n## Sibling\nKeep sibling.\n",
        ),
    ],
)
def test_section_patches_support_parent_child_paths(
    operation: str, patch_content: str, expected: str
) -> None:
    updated = AssistantService._apply_section_patches(
        "# Parent\n## Child\nExisting detail.\n## Sibling\nKeep sibling.\n",
        (SectionPatch("Parent > Child", operation, patch_content),),
    )

    assert updated == expected


def test_section_patch_child_name_is_scoped_to_its_parent() -> None:
    updated = AssistantService._apply_section_patches(
        "# Parent A\n## Child\nA detail.\n\n# Parent B\n## Child\nB detail.\n",
        (SectionPatch("Parent B > Child", "replace", "Updated B detail."),),
    )

    assert updated == (
        "# Parent A\n## Child\nA detail.\n\n"
        "# Parent B\n## Child\nUpdated B detail.\n"
    )


def test_stale_parent_child_patch_rebases_when_only_sibling_changed() -> None:
    base_content = (
        "# Parent A\n## Child\nOriginal child.\n## Sibling\nOriginal sibling.\n\n"
        "# Parent B\n## Child\nOther parent's child.\n"
    )
    current_content = (
        "# Parent A\n## Child\nOriginal child.\n## Sibling\nEdited sibling.\n\n"
        "# Parent B\n## Child\nOther parent's child.\n"
    )
    proposal = GeneratedProposal(
        operation="update_note",
        target_id="note-1",
        name=None,
        content=None,
        tag_ids=(),
        preview="Update Parent A child.",
        reason="Requested by the user.",
        patches=(SectionPatch("Parent A > Child", "replace", "Updated child."),),
    )

    rebased = AssistantService._merge_stale_section_patch_proposal(
        proposal=proposal,
        stored_proposal={"before": {"content": base_content}},
        current_content=current_content,
    )

    assert rebased.content == (
        "# Parent A\n## Child\nUpdated child.\n## Sibling\nEdited sibling.\n\n"
        "# Parent B\n## Child\nOther parent's child.\n"
    )
    assert rebased.patches == ()


def test_stale_parent_child_patch_conflicts_when_target_snapshot_changed() -> None:
    base_content = (
        "# Parent A\n## Child\nOriginal child.\n\n"
        "# Parent B\n## Child\nOther parent's child.\n"
    )
    current_content = (
        "# Parent A\n## Child\nEdited child.\n\n"
        "# Parent B\n## Child\nOther parent's child.\n"
    )
    proposal = GeneratedProposal(
        operation="update_note",
        target_id="note-1",
        name=None,
        content=None,
        tag_ids=(),
        preview="Update Parent A child.",
        reason="Requested by the user.",
        patches=(SectionPatch("Parent A > Child", "replace", "Updated child."),),
    )

    with pytest.raises(AssistantConflictError, match="target section changed"):
        AssistantService._merge_stale_section_patch_proposal(
            proposal=proposal,
            stored_proposal={"before": {"content": base_content}},
            current_content=current_content,
        )


@pytest.mark.anyio
async def test_personal_groq_key_is_encrypted_and_retrieved_for_its_owner(
    db_session: AsyncSession,
) -> None:
    user, _ = await context(db_session)
    service = AiCredentialService(cipher=TokenCipher(Fernet.generate_key().decode()))

    await service.save_groq_key(db_session, user=user, api_key="personal-groq-key")

    stored = await db_session.scalar(select(AiProviderCredential))
    assert stored is not None
    assert stored.encrypted_api_key != "personal-groq-key"
    assert await service.groq_key(db_session, user=user) == "personal-groq-key"


@pytest.mark.anyio
async def test_provider_credentials_manage_groq_with_the_other_assistant_providers(
    db_session: AsyncSession,
) -> None:
    user, _ = await context(db_session)
    service = AiCredentialService(cipher=TokenCipher(Fernet.generate_key().decode()))

    await service.save_provider_key(
        db_session, user=user, provider="groq", api_key="personal-groq-key"
    )

    assert await service.provider_key(db_session, user=user, provider="groq") == "personal-groq-key"
    assert await service.delete_provider_key(db_session, user=user, provider="groq")
    assert await service.provider_key(db_session, user=user, provider="groq") is None


@pytest.mark.anyio
async def test_provider_quota_ledger_is_key_isolated_and_persists_failure_cooldown(
    db_session: AsyncSession,
) -> None:
    quota = ProviderQuotaService(fingerprint_secret="test-fingerprint-secret")
    reservation = await quota.reserve(
        db_session,
        provider="groq",
        api_key="first-personal-key",
        estimated_tokens=100,
        tokens_per_minute=100,
        requests_per_minute=30,
        tokens_per_day=100,
        requests_per_day=30,
    )
    await quota.fail(db_session, reservation=reservation)

    with pytest.raises(ProviderQuotaUnavailableError, match="cooldown"):
        await quota.reserve(
            db_session,
            provider="groq",
            api_key="first-personal-key",
            estimated_tokens=1,
            tokens_per_minute=100,
            requests_per_minute=30,
            tokens_per_day=100,
            requests_per_day=30,
        )

    other = await quota.reserve(
        db_session,
        provider="groq",
        api_key="second-personal-key",
        estimated_tokens=100,
        tokens_per_minute=100,
        requests_per_minute=30,
        tokens_per_day=100,
        requests_per_day=1,
    )
    await quota.complete(db_session, reservation=other, actual_tokens=80)

    with pytest.raises(ProviderQuotaUnavailableError, match="daily"):
        await quota.reserve(
            db_session,
            provider="groq",
            api_key="second-personal-key",
            estimated_tokens=1,
            tokens_per_minute=100,
            requests_per_minute=30,
            tokens_per_day=100,
            requests_per_day=1,
        )

    daily = await quota.reserve(
        db_session,
        provider="groq",
        api_key="third-personal-key",
        estimated_tokens=100,
        tokens_per_minute=1_000,
        requests_per_minute=30,
        tokens_per_day=100,
        requests_per_day=30,
    )
    await quota.complete(db_session, reservation=daily, actual_tokens=80)
    with pytest.raises(ProviderQuotaUnavailableError, match="daily_token"):
        await quota.reserve(
            db_session,
            provider="groq",
            api_key="third-personal-key",
            estimated_tokens=21,
            tokens_per_minute=1_000,
            requests_per_minute=30,
            tokens_per_day=100,
            requests_per_day=30,
        )


@pytest.mark.anyio
async def test_personal_llamaparse_key_is_encrypted_and_isolated_from_groq(
    db_session: AsyncSession,
) -> None:
    user, _ = await context(db_session)
    service = AiCredentialService(cipher=TokenCipher(Fernet.generate_key().decode()))

    await service.save_llama_parse_key(db_session, user=user, api_key="personal-llamaparse-key")

    credentials = list(await db_session.scalars(select(AiProviderCredential)))
    assert len(credentials) == 1
    assert credentials[0].provider == "llamaparse"
    assert credentials[0].encrypted_api_key != "personal-llamaparse-key"
    with pytest.raises(InvalidSessionTokenError):
        TokenCipher(Fernet.generate_key().decode()).decrypt(credentials[0].encrypted_api_key)
    assert await service.llama_parse_key(db_session, user=user) == "personal-llamaparse-key"
    assert await service.groq_key(db_session, user=user) is None


@pytest.mark.anyio
async def test_note_question_persists_audit_and_validated_citation_without_transcript(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(
        GeneratedResult(
            kind="answer",
            answer="The plan is to ship the assistant.",
            citations=(GeneratedCitation("source-1"),),
            metadata={"total_tokens": 24},
        )
    )
    workspace_service = FakeWorkspaceService()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Summarize this note",
        note_ids=["note-1"],
    )

    assert result.kind == "answer"
    assert result.citations[0].drive_file_id == "drive-note-1"
    assert provider.sources[0].content.startswith("# Plan")
    run = await db_session.get(AiRun, result.run_id)
    assert run is not None and run.status == "completed"
    assert workspace_service.conversation_messages == {}


def test_response_citations_deduplicate_by_document_identity() -> None:
    first = Citation(
        "chunk-note-1", "note-1", None, "note", "drive-1", "Project plan", "revision-1"
    )
    duplicate = Citation(
        "chunk-note-2", "note-1", None, "note", "drive-1", "Project plan", "revision-1"
    )
    same_name_other_document = Citation(
        "chunk-note-3", "note-2", None, "note", "drive-2", "Project plan", "revision-1"
    )
    web = Citation(
        "web-1", None, None, "web", None, "OAuth", None,
        url="https://Example.com/oauth#section-a", verification="unverified",
    )
    duplicate_web = Citation(
        "web-2", None, None, "web", None, "OAuth", None,
        url="https://example.com/oauth#section-b", verification="unverified",
    )

    assert AssistantService._deduplicate_citations(
        [first, duplicate, same_name_other_document, web, duplicate_web]
    ) == [first, same_name_other_document, web]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("approve", "filter_to_second"), [(True, False), (False, False), (True, True)]
)
async def test_mcp_proposal_transcript_is_written_only_after_acceptance(
    db_session: AsyncSession, approve: bool, filter_to_second: bool
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    mcp_add_sessions = McpAddSessionService(
        cipher=TokenCipher(Fernet.generate_key().decode())
    )
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        mcp_add_sessions=mcp_add_sessions,
        provider=FakeProvider(
            GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="update_note",
                    target_id="note-1",
                    name=None,
                    content="# Accepted plan",
                    tag_ids=(),
                    preview="Replace the plan with the accepted revision.",
                    reason="The user selected this proposal.",
                    source_refs=("source-1",),
                ),
            )
        ),
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )
    created = await mcp_add_sessions.create(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=[
            SelectedContent(
                "Selected answer",
                "Private selected text",
                "assistant",
                "host",
            ),
            SelectedContent(
                "Asked answer",
                "The selected answer.",
                "assistant",
                "host",
                question="What did I select?",
                answer="The selected answer.",
            ),
        ],
        idempotency_key=f"transcript-{approve}",
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update the plan",
        note_ids=["note-1"],
        explicit_route="update_note",
        defer_conversation_persistence=True,
    )
    assert result.approval_id is not None
    approval = await db_session.get(ApprovalRequest, result.approval_id)
    assert approval is not None
    approval.mcp_add_session_id = created.session.id
    if filter_to_second:
        approval.proposal = {
            **approval.proposal,
            "source_refs": [f"host-session-{created.session.id}-2"],
        }
    await db_session.commit()

    assert workspace_service.conversation_messages == {}

    decided = await service.decide_approval(
        db_session,
        user=user,
        workspace=workspace,
        approval_id=result.approval_id,
        approve=approve,
    )

    if approve:
        assert decided.status == "executed"
        transcript = workspace_service.conversation_messages[result.conversation_id]
        second_item = (
            "user: Source: Asked answer\n\nQuestion:\nWhat did I select?\n\n"
            "Answer:\nThe selected answer."
        )
        if filter_to_second:
            assert second_item in transcript
            assert "user: Source: Selected answer\n\nPrivate selected text" not in transcript
        else:
            assert "user: Source: Selected answer\n\nPrivate selected text" in transcript
            assert second_item in transcript
        assert "assistant: Replace the plan with the accepted revision." in transcript
    else:
        assert decided.status == "rejected"
        assert workspace_service.conversation_messages == {}


@pytest.mark.anyio
async def test_add_to_note_answer_builds_the_update_prompt_on_the_backend(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    provider = PerSelectedNoteUpdateProvider(GeneratedResult(kind="proposal"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="",
        add_to_note_answer="The project plan is ready.",
        note_ids=["note-1"],
        explicit_route="/update",
    )

    assert provider.calls[0]["prompt"] == (
        "Incorporate this assistant answer into the selected note where it improves the document. "
        "Preserve accurate existing content and return a complete proposed revision.\n\n"
        "ANSWER TO INCORPORATE:\nThe project plan is ready."
    )


@pytest.mark.anyio
async def test_workspace_question_retrieves_ranked_current_chunks_without_selection(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(
        GeneratedResult(
            kind="answer",
            answer="Ship the assistant this week.",
            citations=(GeneratedCitation("chunk-chunk-1"),),
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Find the delivery plan",
        note_ids=[],
        grounding_scope="workspace",
    )

    assert result.answer == "Ship the assistant this week."
    assert provider.sources[0].ref == "chunk-chunk-1"
    assert provider.sources[0].content == "Ship the assistant this week."


@pytest.mark.anyio
async def test_selected_note_updates_create_independent_approvals(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    provider = PerSelectedNoteUpdateProvider(GeneratedResult(kind="proposal"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    results = await service.submit_note_updates(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Add the new deadline.",
        note_ids=["note-1", "note-2"],
    )

    assert [result.route for result in results] == ["update_note", "update_note"]
    assert len({result.approval_id for result in results}) == 2
    approvals = list(await db_session.scalars(select(ApprovalRequest)))
    assert {approval.target_id for approval in approvals} == {"note-1", "note-2"}


@pytest.mark.anyio
async def test_update_keeps_targets_separate_from_supporting_sources(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(
        GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="update_note",
                target_id="note-1",
                name="Plan.md",
                content="# Updated\nSupported by another note.",
                tag_ids=(),
                preview="Update Plan.md.",
                reason="Requested update.",
                source_refs=("source-1",),
            ),
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Use the supporting note to update the plan.",
        note_ids=["note-1"],
        source_note_ids=["note-2"],
        explicit_route="/update",
    )

    assert result.kind == "proposal"
    assert [source.note_id for source in provider.sources] == ["note-1", "note-2"]
    approval = await db_session.get(ApprovalRequest, result.approval_id)
    assert approval is not None and approval.target_id == "note-1"


@pytest.mark.anyio
async def test_update_sends_only_the_semantically_matched_target_section(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    workspace_service.content = "# Plan\nShip this week.\n\n# Timeline\nReview next month.\n"
    provider = FakeProvider(
        GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="update_note",
                target_id="note-1",
                name=None,
                content=None,
                tag_ids=(),
                preview="Update the plan.",
                reason="Requested update.",
                source_refs=("source-1",),
                patches=(SectionPatch("Plan", "replace", "Ship on Friday."),),
            ),
        )
    )
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update the plan.",
        note_ids=["note-1"],
        explicit_route="/update",
    )

    assert len(provider.sources) == 1
    assert "section heading/path: Plan" in provider.sources[0].content
    assert "section content:\n# Plan\nShip this week." in provider.sources[0].content
    assert "Timeline" not in provider.sources[0].content


@pytest.mark.anyio
async def test_update_uses_indexed_attachment_chunks_as_add_section_evidence(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(
        GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="update_note",
                target_id="note-1",
                name=None,
                content=None,
                tag_ids=(),
                preview="Add source-backed details.",
                reason="The selected document contains new information.",
                source_refs=("chunk-attachment-chunk-attachment-1",),
                patches=(
                    SectionPatch(
                        "Decisions", "add", "Approve the launch.", ("source-1",)
                    ),
                ),
            ),
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Add the decisions from the selected document.",
        note_ids=["note-1"],
        attachment_ids=["attachment-1"],
        selected_chunk_ids=["chunk-note-1"],
        explicit_route="/update",
    )

    assert result.kind == "proposal"
    assert len(provider.sources) == 1
    assert provider.sources[0].attachment_id is None
    assert "section heading/path: Plan" in provider.sources[0].content
    assert provider.sources[0].content.endswith(
        "Chunk description: Launch decision summary\n\n"
        "Original text:\nSource document evidence for the requested update."
    )
    assert provider.sources[0].ref == "source-1"
    assert "DOCUMENT SOURCE chunk-attachment-chunk-attachment-1" in provider.sources[0].content
    assert "Mapping score" not in provider.sources[0].content
    assert "lexical=" not in provider.sources[0].content
    assert "Relevance card:" not in provider.sources[0].content
    assert "Evidence:" not in provider.sources[0].content


@pytest.mark.anyio
async def test_update_retrieves_selected_attachments_with_the_update_query(
    db_session: AsyncSession,
) -> None:
    class RecordingRetrieval(FakeWorkspaceRetrievalService):
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        async def retrieve(
            self,
            *args: object,
            revisions_by_note_id: dict[str, str],
            revisions_by_attachment_id: dict[str, str] | None = None,
            prompt: str,
            **kwargs: object,
        ) -> list[RetrievedChunk]:
            self.calls.append(
                {
                    "revisions_by_note_id": revisions_by_note_id,
                    "revisions_by_attachment_id": revisions_by_attachment_id,
                    "prompt": prompt,
                    **kwargs,
                }
            )
            if revisions_by_note_id and prompt.startswith("Use the selected launch report"):
                return []
            return await super().retrieve(
                *args,
                revisions_by_note_id=revisions_by_note_id,
                revisions_by_attachment_id=revisions_by_attachment_id,
                prompt=prompt,
                **kwargs,
            )

    user, workspace = await context(db_session)
    retrieval = RecordingRetrieval()
    provider = FakeProvider(
        GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="update_note",
                target_id="note-1",
                name=None,
                content=None,
                tag_ids=(),
                preview="Update from the selected source.",
                reason="The selected source supports the update.",
                source_refs=("chunk-attachment-chunk-attachment-1",),
                patches=(
                    SectionPatch("Plan", "replace", "Ship on Friday.", ("source-1",)),
                ),
            ),
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=retrieval,  # type: ignore[arg-type]
    )

    await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Use the selected launch report to update the plan.",
        note_ids=["note-1"],
        attachment_ids=["attachment-1"],
        selected_chunk_ids=["unrelated-candidate"],
        explicit_route="/update",
    )

    attachment_call = next(
        call for call in retrieval.calls if call["revisions_by_attachment_id"]
    )
    assert attachment_call["prompt"] == "Use the selected launch report to update the plan."
    assert attachment_call["revisions_by_attachment_id"] == {
        "attachment-1": "attachment-revision-1"
    }
    assert any(
        call["revisions_by_note_id"] == {"note-1": "revision-1"}
        and call["prompt"] == "Source document evidence for the requested update."
        for call in retrieval.calls
    )
    assert [source.ref for source in provider.sources] == ["source-1"]
    assert "DOCUMENT SOURCE chunk-attachment-chunk-attachment-1" in provider.sources[0].content


@pytest.mark.anyio
async def test_update_falls_back_to_selected_attachment_core_and_supporting_chunks_only(
    db_session: AsyncSession,
) -> None:
    query = "Use the selected report to update the plan."

    def fallback_chunk(chunk_id: str, text: str, importance: str) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=chunk_id,
            note_id=None,
            attachment_id="attachment-1",
            source_type="attachment",
            drive_file_id="drive-attachment-1",
            name="Selected report.pdf",
            revision_id="attachment-revision-1",
            text=text,
            section_path=("Source",),
            line_start=1,
            line_end=2,
            card_importance=importance,
        )

    class QueryThenFallbackRetrieval:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []
            self.workspace_retrieval_called = False

        async def retrieve(
            self,
            *_: object,
            revisions_by_note_id: dict[str, str],
            revisions_by_attachment_id: dict[str, str] | None = None,
            prompt: str,
            **kwargs: object,
        ) -> list[RetrievedChunk]:
            self.calls.append(
                {
                    "revisions_by_note_id": revisions_by_note_id,
                    "revisions_by_attachment_id": revisions_by_attachment_id,
                    "prompt": prompt,
                    **kwargs,
                }
            )
            if revisions_by_attachment_id and prompt == query and kwargs.get("limit") is not None:
                return []
            if revisions_by_attachment_id and prompt == query and kwargs.get("limit") is None:
                return [
                    fallback_chunk("selected-core", "Core fallback evidence.", "core"),
                    fallback_chunk(
                        "selected-supporting", "Supporting fallback evidence.", "supporting"
                    ),
                    fallback_chunk("selected-boilerplate", "Boilerplate fallback.", "boilerplate"),
                ]
            if revisions_by_note_id:
                return [
                    RetrievedChunk(
                        chunk_id="note-target",
                        note_id="note-1",
                        attachment_id=None,
                        source_type="note",
                        drive_file_id="drive-note-1",
                        name="Plan.md",
                        revision_id="revision-1",
                        text="Current plan section.",
                        section_path=("Plan",),
                        line_start=1,
                        line_end=2,
                        embedding=(0.0, 1.0),
                    )
                ]
            return []

        async def retrieve_workspace(self, *_: object, **__: object) -> list[RetrievedChunk]:
            self.workspace_retrieval_called = True
            raise AssertionError("Update fallback must remain attachment-scoped.")

    user, workspace = await context(db_session)
    retrieval = QueryThenFallbackRetrieval()

    class FallbackEvidenceProvider(FakeProvider):
        async def generate(self, **values: object) -> GeneratedResult:
            sources = values["sources"]
            self.sources = sources  # type: ignore[assignment]
            self.calls.append(values)
            cited_source = next(
                source
                for source in self.sources
                if "Core fallback evidence." in source.content
            )
            target_source = next(source for source in self.sources if source.note_id == "note-1")
            return GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="update_note",
                    target_id="note-1",
                    name=None,
                    content=None,
                    tag_ids=(),
                    preview="Update from selected attachment evidence.",
                    reason="The selected attachment supports the update.",
                    source_refs=(cited_source.ref,),
                    patches=(
                        SectionPatch(
                            "Plan",
                            "replace",
                            "Update with verified evidence.",
                            (target_source.ref, cited_source.ref),
                        ),
                    ),
                ),
            )

    provider = FallbackEvidenceProvider(GeneratedResult(kind="answer", answer="unused"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=retrieval,  # type: ignore[arg-type]
    )

    await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt=query,
        note_ids=["note-1"],
        attachment_ids=["attachment-1"],
        explicit_route="/update",
    )

    fallback_call = next(
        call
        for call in retrieval.calls
        if call["prompt"] == query and call.get("limit") is None
    )
    assert fallback_call["prompt"] == query
    assert fallback_call["revisions_by_attachment_id"] == {
        "attachment-1": "attachment-revision-1"
    }
    assert retrieval.workspace_retrieval_called is False
    provider_content = "\n".join(source.content for source in provider.sources)
    assert "Core fallback evidence." in provider_content
    assert "Supporting fallback evidence." in provider_content
    assert "Boilerplate fallback." not in provider_content
    assert "Workspace-wide attachment leak." not in provider_content


@pytest.mark.anyio
async def test_update_inverts_multiple_document_chunks_into_one_note_section_source(
    db_session: AsyncSession,
) -> None:
    class MultipleAttachmentRetrieval(FakeWorkspaceRetrievalService):
        async def retrieve(
            self,
            *args: object,
            revisions_by_attachment_id: dict[str, str] | None = None,
            **kwargs: object,
        ) -> list[RetrievedChunk]:
            chunks = await super().retrieve(
                *args,
                revisions_by_attachment_id=revisions_by_attachment_id,
                **kwargs,
            )
            if revisions_by_attachment_id:
                chunks.append(
                    RetrievedChunk(
                        chunk_id="attachment-chunk-attachment-2",
                        note_id=None,
                        attachment_id="attachment-1",
                        source_type="attachment",
                        drive_file_id="drive-attachment-1",
                        name="Meeting notes",
                        revision_id="attachment-revision-1",
                        text="Second source document evidence.",
                        section_path=("Source",),
                        line_start=3,
                        line_end=4,
                        embedding=(1.0, 0.0),
                        card_description="Second launch decision summary",
                    )
                )
            return chunks

    user, workspace = await context(db_session)
    provider = FakeProvider(
        GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="update_note",
                target_id="note-1",
                name=None,
                content=None,
                tag_ids=(),
                preview="Add source-backed details.",
                reason="The selected document contains new information.",
                source_refs=(
                    "chunk-attachment-chunk-attachment-1",
                    "chunk-attachment-chunk-attachment-2",
                ),
                patches=(
                    SectionPatch(
                        "Plan", "replace", "Ship with both decisions.", ("source-1",)
                    ),
                ),
            ),
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=MultipleAttachmentRetrieval(),  # type: ignore[arg-type]
    )

    await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update the plan from the selected document.",
        note_ids=["note-1"],
        attachment_ids=["attachment-1"],
        explicit_route="/update",
    )

    assert len(provider.sources) == 1
    grouped = provider.sources[0].content
    assert "section heading/path: Plan" in grouped
    assert "Source document evidence for the requested update." in grouped
    assert "Second source document evidence." in grouped
    assert "Mapping score" not in grouped
    assert "semantic=" not in grouped
    assert "lexical=" not in grouped


@pytest.mark.anyio
async def test_update_without_a_semantic_match_can_propose_a_new_section(
    db_session: AsyncSession,
) -> None:
    class EmptyRetrievalService:
        async def retrieve(self, *_: object, **__: object) -> list[RetrievedChunk]:
            return []

    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    workspace_service.content = "# Plan\nShip this week.\n\n## Risks\nMonitor quality.\n"
    provider = FakeProvider(
        GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="update_note",
                target_id="note-1",
                name=None,
                content=None,
                tag_ids=(),
                preview="Add decisions.",
                reason="Requested update.",
                source_refs=("source-1",),
                patches=(SectionPatch("Decisions", "add", "Approve the launch."),),
            ),
        )
    )
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=EmptyRetrievalService(),  # type: ignore[arg-type]
    )

    await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Add the launch decision.",
        note_ids=["note-1"],
        explicit_route="/update",
    )

    assert "No semantically matching section was found" in provider.sources[0].content
    assert "- Plan" in provider.sources[0].content
    assert "  - Risks" in provider.sources[0].content


@pytest.mark.anyio
async def test_notes_mode_implicitly_searches_workspace_without_selection(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(
        GeneratedResult(
            kind="answer", answer="Ship it.", citations=(GeneratedCitation("chunk-chunk-1"),)
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="What is the plan?",
        note_ids=[],
        response_mode="notes",
    )

    assert result.response_mode == "notes"
    assert provider.sources[0].ref == "chunk-chunk-1"


@pytest.mark.anyio
async def test_update_candidates_are_note_sections(db_session: AsyncSession) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer")),
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    candidates = await service.update_candidates(
        db_session, user=user, workspace=workspace, prompt="Update the plan"
    )

    assert [(value.note_id, value.section_path) for value in candidates] == [("note-1", ("Plan",))]
    assert workspace_service.get_note_calls == ["note-1"]


@pytest.mark.anyio
async def test_update_candidates_skip_notes_trashed_during_drive_verification(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    workspace_service.not_found_note_ids.add("note-1")
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer")),
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    candidates = await service.update_candidates(
        db_session, user=user, workspace=workspace, prompt="Update the plan"
    )

    assert candidates == []
    assert workspace_service.get_note_calls == ["note-1"]


def test_trashed_selected_note_maps_to_not_found() -> None:
    with pytest.raises(HTTPException) as error:
        _raise_api_error(WorkspaceItemNotFoundError("Note not found."))

    assert error.value.status_code == 404


@pytest.mark.anyio
async def test_update_drafting_uses_indexed_content_without_a_drive_read(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    provider = FakeProvider(
        GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="update_note",
                target_id="note-1",
                name=None,
                content="# Updated plan",
                tag_ids=(),
                preview="Update the plan.",
                reason="Requested update.",
                source_refs=("source-1",),
            ),
        )
    )
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    answer_service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="A transient answer.")),
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )
    answer_result = await answer_service.submit(
        db_session, user=user, workspace=workspace, prompt="Question before update",
        note_ids=[], explicit_route="general_answer",
    )
    conversation_id = answer_result.conversation_id
    assert workspace_service.conversation_messages == {}

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update the plan",
        note_ids=["note-1"],
        explicit_route="update_note",
        conversation_id=conversation_id,
    )

    assert result.conversation_id == conversation_id
    assert result.approval_id is not None
    conversation = await db_session.get(AiConversation, conversation_id)
    assert conversation is not None
    staged = conversation.pending_transcript[result.approval_id]
    assert [f"{entry['role']}: {entry['content']}" for entry in staged] == [
        "user: Update the plan",
        "assistant: Update the plan.",
    ]
    assert workspace_service.conversation_messages == {}
    assert workspace_service.update_grounding_calls == ["note-1", "note-1"]
    # The explicit update preflight refreshes the selected live revision before
    # drafting; grounding itself continues to use indexed content without a Drive read.
    assert workspace_service.get_note_calls == ["note-1"]
    assert provider.calls[0]["max_completion_tokens"] == 160


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("route", "generated"),
    [
        ("answer_from_notes", GeneratedResult(kind="answer", answer="A grounded answer.")),
        ("general_answer", GeneratedResult(kind="answer", answer="A general answer.")),
        ("combined_answer", GeneratedResult(kind="answer", answer="A combined answer.")),
        (
            "create_note",
            GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="create_note", target_id=None, name="Draft.md",
                    content="# Draft", tag_ids=(), preview="Create the draft.",
                    reason="Requested draft.",
                ),
            ),
        ),
    ],
)
async def test_non_update_assistant_routes_do_not_write_drive_transcripts(
    db_session: AsyncSession, route: str, generated: GeneratedResult
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(generated),
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    await service.submit(
        db_session, user=user, workspace=workspace, prompt="Do the request",
        note_ids=[], explicit_route=route,
    )

    assert workspace_service.conversation_messages == {}


@pytest.mark.anyio
async def test_update_provider_error_does_not_write_drive_transcripts(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    class FailingProvider(FakeProvider):
        async def generate(self, **_: object) -> GeneratedResult:
            raise GenerativeAiError("Provider failed.")

    provider = FailingProvider(GeneratedResult(kind="answer", answer="unused"))
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    with pytest.raises(GenerativeAiError):
        await service.submit(
            db_session, user=user, workspace=workspace, prompt="Update the plan",
            note_ids=["note-1"], explicit_route="update_note",
        )

    assert workspace_service.conversation_messages == {}


@pytest.mark.anyio
async def test_groq_assistant_requires_a_personal_key(db_session: AsyncSession) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(GeneratedResult(kind="answer", answer="Never called."))
    provider.provider_name = "groq"
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        credential_service=MissingPersonalGroqCredential(),  # type: ignore[arg-type]
    )

    with pytest.raises(AssistantUnavailableError, match="personal Groq API key"):
        await service.submit(
            db_session,
            user=user,
            workspace=workspace,
            prompt="Summarize this.",
            note_ids=["note-1"],
            response_mode="notes",
        )
    assert provider.calls == []


@pytest.mark.anyio
async def test_general_mode_uses_no_note_sources_and_records_mode(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(GeneratedResult(kind="answer", answer="A general explanation."))
    service = AssistantService(workspace_service=FakeWorkspaceService(), provider=provider)  # type: ignore[arg-type]

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Explain OAuth",
        note_ids=[],
        response_mode="general",
    )

    assert result.response_mode == "general"
    assert provider.sources == []
    assert provider.calls[0]["instructions"] == []
    assert provider.calls[0]["allow_general_knowledge"] is True


@pytest.mark.anyio
async def test_general_mode_accepts_and_persists_unverified_web_citations(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(
        GeneratedResult(
            kind="answer",
            answer="OAuth delegates authorization.",
            citations=(
                GeneratedCitation(
                    "web-1",
                    name="OAuth 2.0",
                    url="https://oauth.net/2/",
                ),
            ),
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Explain OAuth",
        note_ids=[],
        response_mode="general",
    )

    assert result.citations == (
        Citation(
            source_ref="web-1",
            note_id=None,
            attachment_id=None,
            source_type="web",
            drive_file_id=None,
            name="OAuth 2.0",
            revision_id=None,
            url="https://oauth.net/2/",
            verification="unverified",
        ),
    )
    run = await db_session.get(AiRun, result.run_id)
    assert run is not None
    assert run.result_metadata is not None
    assert run.result_metadata["unverified_web_citations"] == [
        {
            "source_ref": "web-1",
            "name": "OAuth 2.0",
            "url": "https://oauth.net/2/",
            "verification": "unverified",
        }
    ]


@pytest.mark.anyio
async def test_reusing_conversation_refreshes_cleanup_activity(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    old = datetime(2026, 1, 1, tzinfo=UTC)
    conversation = AiConversation(
        workspace_id=workspace.id, created_by_user_id=user.id, updated_at=old
    )
    db_session.add(conversation)
    await db_session.commit()
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="Unused.")),
    )

    reused = await service._conversation(
        db_session, user=user, workspace=workspace,
        conversation_id=conversation.id, prompt="Continue",
    )
    await db_session.commit()

    assert reused.updated_at > old


@pytest.mark.anyio
async def test_conversation_context_is_limited_by_route_and_prior_operation(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    conversation = AiConversation(workspace_id=workspace.id, created_by_user_id=user.id)
    db_session.add(conversation)
    await db_session.flush()
    start = datetime(2026, 1, 1, tzinfo=UTC)
    workspace_service = FakeWorkspaceService()
    workspace_service.conversation_messages[conversation.id] = [
        value
        for index in range(5)
        for value in (f"user: Question {index}", f"assistant: Answer {index}")
    ]
    await db_session.commit()
    service = AssistantService(
        workspace_service=workspace_service,
        provider=FakeProvider(  # type: ignore[arg-type]
            GeneratedResult(kind="answer", answer="Unused.")
        ),
    )

    answer_context = await service._conversation_context(
        db_session,
        user=user,
        workspace=workspace,
        conversation_id=conversation.id,
        route=AssistantRoute.GENERAL_ANSWER,
    )
    assert len(answer_context) == 8
    assert answer_context[0] == "user: Question 1"
    assert answer_context[-1] == "assistant: Answer 4"

    assert (
        await service._conversation_context(
            db_session,
            user=user,
            workspace=workspace,
            conversation_id=conversation.id,
            route=AssistantRoute.UPDATE_NOTE,
        )
        == []
    )

    db_session.add(
        AiRun(
            workspace_id=workspace.id,
            conversation_id=conversation.id,
            requested_by_user_id=user.id,
            operation="update_note",
            status="completed",
            created_at=start + timedelta(minutes=20),
        )
    )
    await db_session.commit()
    update_context = await service._conversation_context(
        db_session,
        user=user,
        workspace=workspace,
        conversation_id=conversation.id,
        route=AssistantRoute.UPDATE_NOTE,
    )
    assert update_context == ["user: Question 4", "assistant: Answer 4"]


@pytest.mark.anyio
async def test_combined_mode_runs_note_general_and_synthesis_paths(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(
        GeneratedResult(
            kind="answer",
            answer="Combined answer.",
            citations=(GeneratedCitation("chunk-chunk-1"),),
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Explain the plan",
        note_ids=[],
        response_mode="combined",
    )

    assert result.response_mode == "combined"
    assert len(provider.calls) == 3
    assert provider.calls[1]["allow_general_knowledge"] is True


@pytest.mark.anyio
async def test_write_proposal_requires_approval_then_executes(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    provider = FakeProvider(
        GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="update_note",
                target_id="note-1",
                name=None,
                content="# Updated plan",
                tag_ids=(),
                preview="Replace the selected note body.",
                reason="The user requested an update.",
                source_refs=("source-1",),
            ),
        )
    )
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update this note",
        note_ids=["note-1"],
        explicit_route="update_note",
    )

    assert result.kind == "proposal"
    assert workspace_service.executed == []
    conversation = await db_session.get(AiConversation, result.conversation_id)
    assert conversation is not None
    assert result.approval_id is not None
    staged = conversation.pending_transcript[result.approval_id]
    assert [entry["role"] for entry in staged] == ["user", "assistant"]
    assert [entry["content"] for entry in staged] == [
        "Update this note",
        "Replace the selected note body.",
    ]
    assert all(entry.get("id") and entry.get("created_at") for entry in staged)
    assert workspace_service.conversation_messages == {}
    approval = await db_session.get(ApprovalRequest, result.approval_id)
    assert approval is not None
    assert approval.proposal["before"] == {
        "name": "Plan.md",
        "content": "# Plan\nShip the assistant.",
        "revision_id": "revision-1",
    }
    approval = await service.decide_approval(
        db_session,
        user=user,
        workspace=workspace,
        approval_id=result.approval_id,
        approve=True,
    )
    assert approval.status == "executed"
    assert workspace_service.executed == [("update_note", ("note-1", "# Updated plan"))]
    run = await db_session.get(AiRun, approval.ai_run_id)
    assert run is not None and run.conversation_id is not None
    links = list(await db_session.scalars(select(NoteConversationLink)))
    assert [(link.note_id, link.conversation_id) for link in links] == [
        ("note-1", run.conversation_id)
    ]


@pytest.mark.anyio
async def test_section_patches_create_independent_approvals_for_one_note(
    db_session: AsyncSession,
) -> None:
    class TwoSectionRetrieval(FakeWorkspaceRetrievalService):
        async def retrieve(
            self,
            *_: object,
            revisions_by_note_id: dict[str, str],
            revisions_by_attachment_id: dict[str, str] | None = None,
            prompt: str,
            **__: object,
        ) -> list[RetrievedChunk]:
            return [
                _update_flow_chunk(
                    "chunk-plan", note_id=note_id, text="Plan evidence.",
                    section_path=("Plan",),
                    score=0.95,
                )
                for note_id in revisions_by_note_id
            ] + [
                _update_flow_chunk(
                    "chunk-timeline", note_id=note_id, text="Timeline evidence.",
                    section_path=("Timeline",),
                    score=0.94,
                )
                for note_id in revisions_by_note_id
            ]

    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    workspace_service.content = "# Plan\nShip the assistant.\n# Timeline\nCurrent timeline."
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(
            GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="update_note",
                    target_id="note-1",
                    name=None,
                    content=None,
                    tag_ids=(),
                    preview="Update the plan and timeline.",
                    reason="Requested update.",
                    source_refs=("source-1",),
                    patches=(
                        SectionPatch("Plan", "replace", "Updated plan.", ("source-1",)),
                        SectionPatch(
                            "Timeline", "replace", "Updated timeline.",
                            ("source-1-section-2",),
                        ),
                    ),
                ),
            )
        ),
        retrieval_service=TwoSectionRetrieval(),  # type: ignore[arg-type]
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update the plan and timeline.",
        note_ids=["note-1"],
        explicit_route="/update",
    )

    approvals = list(await db_session.scalars(select(ApprovalRequest)))
    assert len(approvals) == 2
    assert {approval.proposal["patches"][0]["section"] for approval in approvals} == {
        "Plan",
        "Timeline",
    }
    accepted = next(
        approval for approval in approvals if approval.proposal["patches"][0]["section"] == "Plan"
    )
    rejected = next(
        approval
        for approval in approvals
        if approval.proposal["patches"][0]["section"] == "Timeline"
    )
    assert result.approval_id is not None
    run = await db_session.get(AiRun, accepted.ai_run_id)
    assert run is not None and run.conversation_id is not None
    conversation = await db_session.get(AiConversation, run.conversation_id)
    assert conversation is not None
    assert set(conversation.pending_transcript) == {accepted.id, rejected.id}
    for approval in (accepted, rejected):
        staged = conversation.pending_transcript[approval.id]
        assert [entry["content"] for entry in staged] == [
            "Update the plan and timeline.",
            approval.proposal["preview"],
        ]
    await service.decide_approval(
        db_session, user=user, workspace=workspace, approval_id=accepted.id, approve=True
    )
    await service.decide_approval(
        db_session, user=user, workspace=workspace, approval_id=rejected.id, approve=False
    )
    accepted_after = await db_session.get(ApprovalRequest, accepted.id)
    rejected_after = await db_session.get(ApprovalRequest, rejected.id)
    assert accepted_after is not None and accepted_after.status == "executed"
    assert rejected_after is not None and rejected_after.status == "rejected"
    assert workspace_service.executed == [
        ("update_note", ("note-1", "# Plan\nUpdated plan.\n# Timeline\nCurrent timeline.\n"))
    ]
    links = list(await db_session.scalars(select(NoteConversationLink)))
    assert len(links) == 1
    assert links[0].note_id == "note-1"


@pytest.mark.anyio
async def test_batch_note_approvals_apply_independent_sections_in_one_write(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    workspace_service.content = "# Plan\nOriginal plan.\n\n# Timeline\nOriginal timeline.\n"
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )
    before = {"name": "Plan.md", "content": workspace_service.content, "revision_id": "revision-1"}
    approvals = [
        ApprovalRequest(
            workspace_id=workspace.id, requested_by_user_id=user.id, operation="update_note",
            target_type="note", target_id="note-1", expected_drive_revision_id="revision-1",
            proposal={"operation": "update_note", "target_id": "note-1", "name": None,
                      "content": None, "tag_ids": [], "preview": "", "reason": "", "source_refs": ["source-1"],
                      "patches": [{"section": section, "operation": "replace", "content": content}], "before": before},
        )
        for section, content in (("Plan", "Updated plan."), ("Timeline", "Updated timeline."))
    ]
    db_session.add_all(approvals)
    await db_session.commit()

    result = await service.decide_note_approvals(
        db_session, user=user, workspace=workspace, approval_ids=[value.id for value in approvals], approve=True
    )

    assert [value.status for value in result] == ["executed", "executed"]
    assert workspace_service.executed == [(
        "update_note", ("note-1", "# Plan\nUpdated plan.\n# Timeline\nUpdated timeline.\n")
    )]


@pytest.mark.anyio
async def test_group_decision_applies_selected_and_rejects_unchecked(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    before = {"name": "Plan.md", "content": workspace_service.content, "revision_id": "revision-1"}
    approvals = [
        ApprovalRequest(
            workspace_id=workspace.id, requested_by_user_id=user.id, operation="update_note",
            target_type="note", target_id="note-1", expected_drive_revision_id="revision-1",
            proposal={"operation": "update_note", "target_id": "note-1", "name": None,
                      "content": None, "tag_ids": [], "preview": "", "reason": "", "source_refs": ["source-1"],
                      "patches": [{"section": section, "operation": "replace", "content": content}], "before": before},
        )
        for section, content in (("Plan", "Selected plan."), ("Timeline", "Ignored timeline."))
    ]
    db_session.add_all(approvals)
    await db_session.commit()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )

    result = await service.decide_approval_group(
        db_session,
        user=user,
        workspace=workspace,
        reviewed_approval_ids=[value.id for value in approvals],
        selected_approval_ids=[approvals[0].id],
    )

    assert [value.status for value in result] == ["executed", "rejected"]
    assert workspace_service.executed == [("update_note", ("note-1", "# Plan\nSelected plan.\n"))]
    execution = await db_session.get(ApprovalExecution, approvals[0].execution_id)
    assert execution is not None
    assert execution.status == "completed"
    assert execution.reviewed_approval_ids == [value.id for value in approvals]
    assert execution.selected_approval_ids == [approvals[0].id]


@pytest.mark.anyio
async def test_empty_group_selection_rejects_all_without_writing_to_drive(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    before = {"name": "Plan.md", "content": workspace_service.content, "revision_id": "revision-1"}
    approvals = [
        ApprovalRequest(
            workspace_id=workspace.id,
            requested_by_user_id=user.id,
            operation="update_note",
            target_type="note",
            target_id="note-1",
            expected_drive_revision_id="revision-1",
            proposal={
                "operation": "update_note",
                "target_id": "note-1",
                "name": None,
                "content": None,
                "tag_ids": [],
                "preview": "",
                "reason": "",
                "source_refs": [],
                "patches": [{"section": section, "operation": "replace", "content": "Updated."}],
                "before": before,
            },
        )
        for section in ("Plan", "Timeline")
    ]
    db_session.add_all(approvals)
    await db_session.commit()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )

    result = await service.decide_approval_group(
        db_session,
        user=user,
        workspace=workspace,
        reviewed_approval_ids=[value.id for value in approvals],
        selected_approval_ids=[],
    )

    assert [value.status for value in result] == ["rejected", "rejected"]
    assert workspace_service.executed == []
    assert workspace_service.get_note_calls == []
    execution = await db_session.get(ApprovalExecution, approvals[0].execution_id)
    assert execution is not None
    assert execution.status == "completed"
    assert execution.reviewed_approval_ids == [value.id for value in approvals]
    assert execution.selected_approval_ids == []


@pytest.mark.anyio
async def test_stale_empty_group_selection_conflicts_when_same_note_proposal_arrives(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    before = {"name": "Plan.md", "content": workspace_service.content, "revision_id": "revision-1"}

    def update_approval(section: str) -> ApprovalRequest:
        return ApprovalRequest(
            workspace_id=workspace.id,
            requested_by_user_id=user.id,
            operation="update_note",
            target_type="note",
            target_id="note-1",
            expected_drive_revision_id="revision-1",
            proposal={
                "operation": "update_note",
                "target_id": "note-1",
                "name": None,
                "content": None,
                "tag_ids": [],
                "preview": "",
                "reason": "",
                "source_refs": [],
                "patches": [{"section": section, "operation": "replace", "content": "Updated."}],
                "before": before,
            },
        )

    reviewed = [update_approval("Plan"), update_approval("Timeline")]
    db_session.add_all(reviewed)
    await db_session.commit()
    db_session.add(update_approval("Decision"))
    await db_session.commit()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )

    with pytest.raises(AssistantConflictError, match="proposal group changed"):
        await service.decide_approval_group(
            db_session,
            user=user,
            workspace=workspace,
            reviewed_approval_ids=[approval.id for approval in reviewed],
            selected_approval_ids=[],
        )

    statuses = await db_session.scalars(
        select(ApprovalRequest.status).where(
            ApprovalRequest.workspace_id == workspace.id,
            ApprovalRequest.target_id == "note-1",
        )
    )
    assert list(statuses) == ["pending"] * 3
    assert workspace_service.executed == []
    assert workspace_service.get_note_calls == []
    assert workspace_service.update_grounding_calls == []


@pytest.mark.anyio
async def test_empty_create_selection_rejects_proposal_without_writing_to_drive(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    approval = ApprovalRequest(
        workspace_id=workspace.id,
        requested_by_user_id=user.id,
        operation="create_note",
        target_type="workspace",
        target_id=workspace.id,
        proposal={
            "operation": "create_note",
            "target_id": None,
            "name": "Draft.md",
            "content": "A proposed note that must not be created.",
            "tag_ids": [],
            "preview": "",
            "reason": "",
            "source_refs": [],
        },
    )
    db_session.add(approval)
    await db_session.commit()
    workspace_service = FakeWorkspaceService()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )

    result = await service.decide_approval_group(
        db_session,
        user=user,
        workspace=workspace,
        reviewed_approval_ids=[approval.id],
        selected_approval_ids=[],
    )

    assert result[0].status == "rejected"
    assert workspace_service.executed == []
    assert workspace_service.get_note_calls == []
    execution = await db_session.get(ApprovalExecution, approval.execution_id)
    assert execution is not None
    assert execution.status == "completed"
    assert execution.reviewed_approval_ids == [approval.id]
    assert execution.selected_approval_ids == []


@pytest.mark.anyio
async def test_group_decision_rejects_partial_update_note_review(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    approvals = [
        ApprovalRequest(
            workspace_id=workspace.id, requested_by_user_id=user.id, operation="update_note",
            target_type="note", target_id="note-1", expected_drive_revision_id="revision-1",
            proposal={"operation": "update_note", "target_id": "note-1", "name": None, "content": None,
                      "tag_ids": [], "preview": "", "reason": "", "source_refs": ["source-1"],
                      "patches": [{"section": section, "operation": "replace", "content": section}]},
        )
        for section in ("Plan", "Timeline")
    ]
    db_session.add_all(approvals)
    await db_session.commit()
    service = AssistantService(workspace_service=FakeWorkspaceService(), provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")))  # type: ignore[arg-type]

    with pytest.raises(AssistantConflictError, match="proposal group changed"):
        await service.decide_approval_group(
            db_session, user=user, workspace=workspace,
            reviewed_approval_ids=[approvals[0].id], selected_approval_ids=[approvals[0].id],
        )

    assert [approval.status for approval in approvals] == ["pending", "pending"]


@pytest.mark.anyio
async def test_pending_update_proposal_edit_preserves_immutable_fields(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    approval = ApprovalRequest(
        workspace_id=workspace.id, requested_by_user_id=user.id, operation="update_note",
        target_type="note", target_id="note-1", expected_drive_revision_id="revision-1",
        proposal={"operation": "update_note", "target_id": "note-1", "name": None,
                  "content": None, "tag_ids": [], "preview": "generated", "reason": "why",
                  "source_refs": ["source-1"],
                  "patches": [{"section": "Plan", "operation": "replace", "content": "old"}]},
    )
    db_session.add(approval)
    await db_session.commit()
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )

    edited = await service.edit_approval_proposal(
        db_session, user=user, workspace=workspace, approval_id=approval.id, content="new"
    )

    assert edited.edited_proposal is not None
    assert edited.edited_proposal["preview"] == "generated"
    assert edited.edited_proposal["source_refs"] == ["source-1"]
    assert edited.edited_proposal["patches"][0]["content"] == "new"  # type: ignore[index]


@pytest.mark.anyio
async def test_pending_add_section_edit_preserves_citations_and_applies_edited_heading(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    approval = ApprovalRequest(
        workspace_id=workspace.id,
        requested_by_user_id=user.id,
        operation="update_note",
        target_type="note",
        target_id="note-1",
        expected_drive_revision_id="revision-1",
        proposal={
            "operation": "update_note",
            "target_id": "note-1",
            "name": None,
            "content": None,
            "tag_ids": [],
            "preview": "generated preview",
            "reason": "why",
            "source_refs": ["source-1"],
            "patches": [{
                "section": "Next steps",
                "operation": "add",
                "content": "Old body",
                "source_refs": ["source-1"],
            }],
        },
    )
    db_session.add(approval)
    await db_session.commit()
    workspace_service = FakeWorkspaceService()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )

    edited = await service.edit_approval_proposal(
        db_session,
        user=user,
        workspace=workspace,
        approval_id=approval.id,
        section="Follow up",
        content="Confirm the launch date.",
    )

    assert edited.edited_proposal is not None
    proposal = edited.edited_proposal
    assert proposal["preview"] == "generated preview"
    assert proposal["source_refs"] == ["source-1"]
    patch = proposal["patches"][0]  # type: ignore[index]
    assert patch == {
        "section": "Follow up",
        "operation": "add",
        "content": "Confirm the launch date.",
        "source_refs": ["source-1"],
    }

    await service.decide_approval_group(
        db_session,
        user=user,
        workspace=workspace,
        reviewed_approval_ids=[approval.id],
        selected_approval_ids=[approval.id],
    )

    assert workspace_service.executed
    assert workspace_service.executed == [(
        "update_note",
        ("note-1", "# Plan\nShip the assistant.\n\n# Follow up\nConfirm the launch date.\n"),
    )]


@pytest.mark.anyio
async def test_pending_add_section_edit_appends_to_selected_existing_section(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    approval = ApprovalRequest(
        workspace_id=workspace.id,
        requested_by_user_id=user.id,
        operation="update_note",
        target_type="note",
        target_id="note-1",
        expected_drive_revision_id="revision-1",
        proposal={
            "operation": "update_note",
            "target_id": "note-1",
            "name": None,
            "content": None,
            "tag_ids": [],
            "preview": "generated preview",
            "reason": "why",
            "source_refs": ["source-1"],
            "patches": [{
                "section": "Next steps",
                "operation": "add",
                "content": "Original addition.",
                "source_refs": ["source-1"],
            }],
        },
    )
    db_session.add(approval)
    await db_session.commit()
    workspace_service = FakeWorkspaceService()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )

    await service.edit_approval_proposal(
        db_session,
        user=user,
        workspace=workspace,
        approval_id=approval.id,
        section="Plan",
        content="Add this after the existing plan.",
    )
    await service.decide_approval_group(
        db_session,
        user=user,
        workspace=workspace,
        reviewed_approval_ids=[approval.id],
        selected_approval_ids=[approval.id],
    )

    assert workspace_service.executed == [(
        "update_note",
        ("note-1", "# Plan\nShip the assistant.\nAdd this after the existing plan.\n"),
    )]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("operation", "section", "content"),
    [
        ("add", "", "Body"),
        ("add", "x" * 501, "Body"),
        ("replace", "Renamed", "Body"),
        ("remove", "Renamed", "Body"),
    ],
)
async def test_invalid_or_unsupported_section_edits_are_rejected(
    db_session: AsyncSession,
    operation: str,
    section: str,
    content: str,
) -> None:
    user, workspace = await context(db_session)
    approval = ApprovalRequest(
        workspace_id=workspace.id,
        requested_by_user_id=user.id,
        operation="update_note",
        target_type="note",
        target_id="note-1",
        expected_drive_revision_id="revision-1",
        proposal={
            "operation": "update_note",
            "target_id": "note-1",
            "name": None,
            "content": None,
            "tag_ids": [],
            "preview": "generated preview",
            "reason": "why",
            "source_refs": ["source-1"],
            "patches": [{"section": "Plan", "operation": operation, "content": "Old body"}],
        },
    )
    db_session.add(approval)
    await db_session.commit()
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )

    with pytest.raises(AssistantError):
        await service.edit_approval_proposal(
            db_session,
            user=user,
            workspace=workspace,
            approval_id=approval.id,
            section=section,
            content=content,
        )


@pytest.mark.anyio
async def test_create_proposal_rejects_section_selection(db_session: AsyncSession) -> None:
    user, workspace = await context(db_session)
    approval = ApprovalRequest(
        workspace_id=workspace.id,
        requested_by_user_id=user.id,
        operation="create_note",
        target_type="workspace",
        target_id=workspace.id,
        proposal={
            "operation": "create_note",
            "target_id": None,
            "name": "Draft.md",
            "content": "Original",
            "tag_ids": [],
            "preview": "",
            "reason": "",
            "source_refs": [],
        },
    )
    db_session.add(approval)
    await db_session.commit()
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )

    with pytest.raises(AssistantError, match="do not accept a section selection"):
        await service.edit_approval_proposal(
            db_session,
            user=user,
            workspace=workspace,
            approval_id=approval.id,
            name="Edited.md",
            content="Edited content",
            section="Plan",
        )


@pytest.mark.anyio
async def test_create_proposal_uses_edited_content_in_group_decision(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    approval = ApprovalRequest(
        workspace_id=workspace.id, requested_by_user_id=user.id, operation="create_note",
        target_type="workspace", target_id=workspace.id,
        proposal={"operation": "create_note", "target_id": None, "name": "Draft.md",
                  "content": "Original", "tag_ids": [], "preview": "", "reason": "",
                  "source_refs": []},
    )
    db_session.add(approval)
    await db_session.commit()
    workspace_service = FakeWorkspaceService()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )

    await service.edit_approval_proposal(
        db_session,
        user=user,
        workspace=workspace,
        approval_id=approval.id,
        name="Edited.md",
        content="Edited content",
    )
    result = await service.decide_approval_group(
        db_session,
        user=user,
        workspace=workspace,
        reviewed_approval_ids=[approval.id],
        selected_approval_ids=[approval.id],
    )

    assert result[0].status == "executed"
    assert workspace_service.executed == [("create_note", ("Edited.md", "Edited content"))]


@pytest.mark.anyio
@pytest.mark.parametrize("title", ["Bad/Title.md", "Bad\x00Title.md"])
async def test_group_create_with_invalid_title_fails_before_execution_claim(
    db_session: AsyncSession,
    title: str,
) -> None:
    user, workspace = await context(db_session)
    approval = ApprovalRequest(
        workspace_id=workspace.id,
        requested_by_user_id=user.id,
        operation="create_note",
        target_type="workspace",
        target_id=workspace.id,
        proposal={
            "operation": "create_note",
            "target_id": None,
            "name": title,
            "content": "Content remains available for a corrected retry.",
            "tag_ids": [],
            "preview": "",
            "reason": "",
            "source_refs": [],
        },
    )
    db_session.add(approval)
    await db_session.commit()
    workspace_service = FakeWorkspaceService()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(GeneratedResult(kind="answer", answer="unused")),
    )

    with pytest.raises(AssistantError, match="unsupported characters"):
        await service.decide_approval_group(
            db_session,
            user=user,
            workspace=workspace,
            reviewed_approval_ids=[approval.id],
            selected_approval_ids=[approval.id],
        )

    await db_session.refresh(approval)
    assert approval.status == "pending"
    assert approval.execution_id is None
    assert list(await db_session.scalars(select(ApprovalExecution))) == []
    assert workspace_service.executed == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("raw_name", "raw_heading", "normalized_name", "normalized_heading"),
    [
        ("Bad/Title.md", "Bad/Title", "Bad - Title.md", "Bad - Title"),
        ("Bad\x00Title.md", "Bad\x00Title", "BadTitle.md", "BadTitle"),
        ("Valid title", "Valid title", "Valid title", "Valid title"),
    ],
)
async def test_generated_create_title_is_normalized_before_pending_approval_persists(
    db_session: AsyncSession,
    raw_name: str,
    raw_heading: str,
    normalized_name: str,
    normalized_heading: str,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(
            GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="create_note",
                    target_id=None,
                    name=raw_name,
                    content=f"# {raw_heading}\nGenerated content.",
                    tag_ids=(),
                    preview="Create generated note.",
                    reason="Requested.",
                ),
            )
        ),
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Create a note.",
        note_ids=[],
        explicit_route="create_note",
    )

    assert result.kind == "proposal"
    assert result.proposal is not None
    assert result.approval_id is not None
    assert result.proposal["name"] == normalized_name
    assert result.proposal["content"] == f"# {normalized_heading}\nGenerated content."
    approval = await db_session.get(ApprovalRequest, result.approval_id)
    assert approval is not None
    assert approval.status == "pending"
    assert approval.proposal["name"] == normalized_name
    assert approval.proposal["content"] == result.proposal["content"]
    assert WorkspaceService.validate_note_name(normalized_name) == normalized_heading
    assert workspace_service.executed == []


@pytest.mark.anyio
async def test_explicit_named_create_preserves_valid_expected_title_exactly(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    exact_name = "Exact title.md"
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=FakeProvider(
            GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="create_note",
                    target_id=None,
                    name=exact_name,
                    content="# Exact title\nGenerated content.",
                    tag_ids=(),
                    preview="Create exact title note.",
                    reason="Explicit destination.",
                ),
            )
        ),
    )

    result = await service.submit_named_create(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Generated content.",
        name=exact_name,
    )

    assert result.kind == "proposal"
    assert result.proposal is not None
    assert result.approval_id is not None
    assert result.proposal["name"] == exact_name
    approval = await db_session.get(ApprovalRequest, result.approval_id)
    assert approval is not None
    assert approval.status == "pending"
    assert approval.proposal["name"] == exact_name


@pytest.mark.anyio
@pytest.mark.parametrize("invalid_name", ["Bad/Title.md", "Bad\x00Title.md"])
async def test_explicit_named_create_rejects_invalid_expected_title_before_proposal(
    db_session: AsyncSession,
    invalid_name: str,
) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(
        GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="create_note",
                target_id=None,
                name=invalid_name,
                content="# Bad title\nGenerated content.",
                tag_ids=(),
                preview="Create invalid title note.",
                reason="Explicit destination.",
            ),
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )

    with pytest.raises(AssistantError, match="unsupported characters"):
        await service.submit_named_create(
            db_session,
            user=user,
            workspace=workspace,
            prompt="Generated content.",
            name=invalid_name,
        )

    assert len(provider.calls) == 1
    assert list(await db_session.scalars(select(ApprovalRequest))) == []


@pytest.mark.anyio
async def test_update_sends_direct_rules_file_text_to_groq_without_resolution(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    workspace_service.rules_file = "Use British spelling for this note."
    provider = FakeProvider(
        GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="update_note",
                target_id="note-1",
                name=None,
                content="# Updated plan",
                tag_ids=(),
                preview="Replace the selected note body.",
                reason="Requested update.",
                source_refs=("source-1",),
            ),
        )
    )
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update this note",
        note_ids=["note-1"],
        explicit_route="update_note",
    )

    assert provider.calls[0]["instructions"] == [
        "Use British spelling for this note.",
    ]
    run = await db_session.scalar(select(AiRun).order_by(AiRun.created_at.desc()))
    assert run is not None
    assert {
        "rules_source": "RULES.md",
        "effective_instruction_count": 1,
    } in run.input_references


@pytest.mark.anyio
async def test_update_rejects_images_when_vision_is_not_configured(db_session: AsyncSession) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    workspace_service.attachment_mime_type = "image/png"
    provider = FakeProvider(GeneratedResult(kind="answer", answer="Should not run."))
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=provider,
    )

    with pytest.raises(AssistantError, match="Images cannot be used"):
        await service.submit(
            db_session,
            user=user,
            workspace=workspace,
            prompt="Update this note",
            note_ids=["note-1"],
            attachment_ids=["attachment-1"],
            explicit_route="update_note",
        )

    assert provider.calls == []


@pytest.mark.anyio
async def test_approval_detects_changed_drive_revision(db_session: AsyncSession) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(
            GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="trash_note",
                    target_id="note-1",
                    name=None,
                    content=None,
                    tag_ids=(),
                    preview="Move the note to Drive trash.",
                    reason="Requested by the user.",
                ),
            )
        ),
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )
    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Trash this note",
        note_ids=["note-1"],
        explicit_route="trash_note",
    )
    workspace_service.revision = "revision-2"

    with pytest.raises(AssistantConflictError):
        await service.decide_approval(
            db_session,
            user=user,
            workspace=workspace,
            approval_id=result.approval_id or "",
            approve=True,
        )
    approval = await db_session.get(ApprovalRequest, result.approval_id)
    assert approval is not None and approval.status == "pending"


@pytest.mark.anyio
async def test_stale_section_patch_merges_when_another_section_changed(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    workspace_service.content = "# Plan\nOriginal plan.\n\n# Timeline\nOriginal timeline.\n"
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(
            GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="update_note",
                    target_id="note-1",
                    name=None,
                    content=None,
                    tag_ids=(),
                    preview="Update the timeline.",
                    reason="Requested by the user.",
                    source_refs=("source-1",),
                    patches=(SectionPatch("Timeline", "replace", "New timeline."),),
                ),
            )
        ),
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )
    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update the timeline",
        note_ids=["note-1"],
        explicit_route="update_note",
    )
    workspace_service.revision = "revision-2"
    workspace_service.content = (
        "# Plan\nEdited by another user.\n\n# Timeline\nOriginal timeline.\n"
    )

    approval = await service.decide_approval(
        db_session,
        user=user,
        workspace=workspace,
        approval_id=result.approval_id or "",
        approve=True,
    )

    assert approval.status == "executed"
    assert workspace_service.executed == [
        (
            "update_note",
            ("note-1", "# Plan\nEdited by another user.\n\n# Timeline\nNew timeline.\n"),
        )
    ]


@pytest.mark.anyio
async def test_stale_section_patch_conflicts_when_its_section_changed(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    workspace_service.content = "# Plan\nOriginal plan.\n\n# Timeline\nOriginal timeline.\n"
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(
            GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="update_note",
                    target_id="note-1",
                    name=None,
                    content=None,
                    tag_ids=(),
                    preview="Update the timeline.",
                    reason="Requested by the user.",
                    source_refs=("source-1",),
                    patches=(SectionPatch("Timeline", "replace", "New timeline."),),
                ),
            )
        ),
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )
    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update the timeline",
        note_ids=["note-1"],
        explicit_route="update_note",
    )
    workspace_service.revision = "revision-2"
    workspace_service.content = "# Plan\nOriginal plan.\n\n# Timeline\nEdited by another user.\n"

    with pytest.raises(AssistantConflictError, match="target section changed"):
        await service.decide_approval(
            db_session,
            user=user,
            workspace=workspace,
            approval_id=result.approval_id or "",
            approve=True,
        )


@pytest.mark.anyio
async def test_interrupted_approval_requires_safe_user_recovery(db_session: AsyncSession) -> None:
    user, workspace = await context(db_session)
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=FakeProvider(
            GeneratedResult(kind="answer", answer="unused", citations=(), proposal=None)
        ),
    )
    approval = ApprovalRequest(
        workspace_id=workspace.id,
        requested_by_user_id=user.id,
        status="executing",
        operation="create_note",
        target_type="workspace",
        target_id=workspace.id,
        proposal={"operation": "create_note", "name": "Potential duplicate", "content": ""},
    )
    db_session.add(approval)
    await db_session.commit()

    assert (
        await service.recover_interrupted_approvals(db_session, user=user, workspace=workspace) == 1
    )
    recovered = await db_session.get(ApprovalRequest, approval.id)
    assert recovered is not None and recovered.status == "recovery_required"
    dismissed = await service.dismiss_interrupted_approval(
        db_session, user=user, workspace=workspace, approval_id=approval.id
    )
    assert dismissed.status == "rejected"


@pytest.mark.anyio
async def test_create_note_proposal_requires_approval_in_the_single_mode(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    provider = FakeProvider(
        GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="create_note",
                target_id=None,
                name="Generated.md",
                content="# Generated",
                tag_ids=(),
                preview="Create Generated.md.",
                reason="Requested by the user.",
            ),
        )
    )
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=provider,
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Create a note",
        note_ids=[],
        attachment_ids=["attachment-1"],
        explicit_route="create_note",
    )

    assert result.kind == "proposal"
    assert result.approval_id is not None
    assert provider.sources == []
    approval = await db_session.get(ApprovalRequest, result.approval_id)
    assert approval is not None
    assert workspace_service.executed == []


@pytest.mark.anyio
async def test_create_note_oversized_section_continues_with_draft_and_appends_deterministically() -> None:
    class ContinuationProvider(FakeProvider):
        async def generate(self, **values: object) -> GeneratedResult:
            sources = values["sources"]
            context = values["conversation_context"]
            assert isinstance(sources, list)
            assert isinstance(context, list)
            self.calls.append(values)
            call_number = len(self.calls)
            if call_number == 1:
                assert [source.ref for source in sources] == [
                    "chunk-1", "chunk-2", "chunk-3", "chunk-4"
                ]
                assert context == []
                return GeneratedResult(
                    kind="proposal",
                    proposal=GeneratedProposal(
                        operation="create_note", target_id=None, name="Generated.md",
                        content="## Plan\nFirst sentence.", tag_ids=(), preview="Create a note.",
                        reason="Requested.",
                        source_refs=("chunk-1", "chunk-2", "chunk-3", "chunk-4"),
                    ),
                )

            assert [source.ref for source in sources] == ["continuation-draft", "chunk-5"]
            assert sources[0].source_type == "draft"
            assert "UNFINISHED SECTION DRAFT" in sources[0].content
            assert "## Plan\nFirst sentence." in sources[0].content
            assert "ORIGINAL SOURCE REFS:\nchunk-1" in sources[0].content
            assert all(
                raw_text not in source.content
                for source in sources
                for raw_text in (
                    "raw chunk one", "raw chunk two", "raw chunk three", "raw chunk four"
                )
            )
            assert sources[1].content == "raw chunk five"
            assert context == []
            return GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="create_note", target_id=None, name="Generated.md",
                    content="## Plan\nFirst sentence.\nSecond sentence.", tag_ids=(),
                    preview="Create a note.", reason="Requested.",
                    source_refs=("chunk-1", "chunk-2", "chunk-3", "chunk-4", "chunk-5"),
                ),
            )

    provider = ContinuationProvider(GeneratedResult(kind="proposal"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        create_reserved_completion_tokens=4_096,
        create_safety_margin_tokens=0,
    )
    sources = [
        GroundingSource(
            f"chunk-{value}", "note", "drive", "Note", "r1",
            f"raw chunk {['one', 'two', 'three', 'four', 'five'][value - 1]}",
            section_path=("Plan",),
        )
        for value in range(1, 6)
    ]

    result = await service._generate_create_proposal(
        provider=provider, prompt="Create a note", sources=sources, instructions=[],
        safety_identifier="test", api_key=None, conversation_context=[],
    )

    assert [call["route"] for call in provider.calls] == [
        AssistantRoute.CREATE_NOTE, AssistantRoute.CREATE_NOTE
    ]
    assert result.proposal is not None
    assert result.proposal.source_refs == (
        "chunk-1", "chunk-2", "chunk-3", "chunk-4", "chunk-5"
    )
    assert result.proposal.content == (
        "# Generated.md\n\n## Plan\n\nFirst sentence.\nSecond sentence."
    )


@pytest.mark.anyio
async def test_create_note_sections_group_in_stable_first_seen_and_source_order() -> None:
    class StableSectionProvider(FakeProvider):
        async def generate(self, **values: object) -> GeneratedResult:
            self.calls.append(values)
            sources = values["sources"]
            assert isinstance(sources, list)
            refs = tuple(source.ref for source in sources if source.source_type != "draft")
            assert values["conversation_context"] == []
            if len(self.calls) == 1:
                assert refs == ("a-1", "a-2")
                return GeneratedResult(
                    kind="proposal",
                    proposal=GeneratedProposal(
                        operation="create_note", target_id=None, name="Generated.md",
                        content="## A\nCompleted A.", tag_ids=(), preview="Create a note.",
                        reason="Requested.", source_refs=refs,
                    ),
                )
            assert refs == ("b-1",)
            assert all("Completed A." not in source.content for source in sources)
            return GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="create_note", target_id=None, name="Generated.md",
                    content="## B\nCompleted B.", tag_ids=(), preview="Create a note.",
                    reason="Requested.", source_refs=refs,
                ),
            )

    provider = StableSectionProvider(GeneratedResult(kind="proposal"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type],
        provider=provider,
        create_reserved_completion_tokens=8_192,
    )
    sources = [
        GroundingSource("a-1", "note", "drive", "Note", "r1", "first", section_path=("A",)),
        GroundingSource("b-1", "note", "drive", "Note", "r1", "second", section_path=("B",)),
        GroundingSource("a-2", "note", "drive", "Note", "r1", "third", section_path=("A",)),
    ]

    result = await service._generate_create_proposal(
        provider=provider, prompt="Create a note", sources=sources, instructions=[],
        safety_identifier="test", api_key=None, conversation_context=[],
    )

    assert len(provider.calls) == 2
    assert result.proposal is not None
    assert result.proposal.content.index("## A") < result.proposal.content.index("## B")


@pytest.mark.anyio
async def test_create_note_same_section_path_in_different_documents_has_independent_drafts() -> None:
    class DocumentSectionProvider(FakeProvider):
        async def generate(self, **values: object) -> GeneratedResult:
            self.calls.append(values)
            sources = values["sources"]
            assert isinstance(sources, list)
            if len(self.calls) == 1:
                assert [source.ref for source in sources] == [
                    "doc-1-chunk-1", "doc-1-chunk-2", "doc-1-chunk-3", "doc-1-chunk-4"
                ]
                return GeneratedResult(
                    kind="proposal",
                    proposal=GeneratedProposal(
                        operation="create_note", target_id=None, name="Generated.md",
                        content="## Plan\nDoc one unfinished.", tag_ids=(),
                        preview="Create a note.", reason="Requested.",
                        source_refs=tuple(source.ref for source in sources),
                    ),
                )
            if len(self.calls) == 2:
                assert [source.ref for source in sources] == [
                    "continuation-draft", "doc-1-chunk-5"
                ]
                assert "Doc one unfinished." in sources[0].content
                assert "doc-1-chunk-1" in sources[0].content
                return GeneratedResult(
                    kind="proposal",
                    proposal=GeneratedProposal(
                        operation="create_note", target_id=None, name="Generated.md",
                        content="## Plan\nDoc one completed.", tag_ids=(),
                        preview="Create a note.", reason="Requested.",
                        source_refs=(
                            "doc-1-chunk-1", "doc-1-chunk-2", "doc-1-chunk-3",
                            "doc-1-chunk-4", "doc-1-chunk-5",
                        ),
                    ),
                )

            assert len(self.calls) == 3
            assert [source.ref for source in sources] == ["doc-2-chunk-1"]
            assert all(source.source_type != "draft" for source in sources)
            assert all("Doc one" not in source.content for source in sources)
            assert all("doc-1-chunk-1" not in source.content for source in sources)
            return GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="create_note", target_id=None, name="Generated.md",
                    content="## Plan\nDoc two draft.", tag_ids=(), preview="Create a note.",
                    reason="Requested.", source_refs=("doc-2-chunk-1",),
                ),
            )

    provider = DocumentSectionProvider(GeneratedResult(kind="proposal"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        create_reserved_completion_tokens=4_096,
    )
    sources = [
        GroundingSource(
            f"doc-1-chunk-{index}", "doc-1", "drive-doc-1", "Doc 1", "r1", "evidence",
            section_path=("Plan",),
        )
        for index in range(1, 6)
    ] + [
        GroundingSource(
            "doc-2-chunk-1", "doc-2", "drive-doc-2", "Doc 2", "r1", "other evidence",
            section_path=("Plan",),
        )
    ]

    result = await service._generate_create_proposal(
        provider=provider, prompt="Create a note", sources=sources, instructions=[],
        safety_identifier="test", api_key=None, conversation_context=[],
    )

    assert len(provider.calls) == 3
    assert result.proposal is not None
    assert "Doc one completed." in result.proposal.content
    assert "Doc two draft." in result.proposal.content


@pytest.mark.anyio
async def test_create_note_rejects_unknown_refs_during_section_continuation() -> None:
    class InvalidContinuationProvider(FakeProvider):
        async def generate(self, **values: object) -> GeneratedResult:
            self.calls.append(values)
            refs = ("chunk-1",) if len(self.calls) == 1 else ("untrusted-ref",)
            return GeneratedResult(
                kind="proposal",
                proposal=GeneratedProposal(
                    operation="create_note", target_id=None, name="Generated.md",
                    content="## Plan\nDraft.", tag_ids=(), preview="Create a note.",
                    reason="Requested.", source_refs=refs,
                ),
            )

    provider = InvalidContinuationProvider(GeneratedResult(kind="proposal"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        create_reserved_completion_tokens=4_096,
    )
    sources = [
        GroundingSource(f"chunk-{value}", "note", "drive", "Note", "r1", "x" * 8,
                        section_path=("Plan",))
        for value in range(1, 6)
    ]

    with pytest.raises(GenerativeAiError, match="unknown create-note source"):
        await service._generate_create_proposal(
            provider=provider, prompt="Create a note", sources=sources, instructions=[],
            safety_identifier="test", api_key=None, conversation_context=[],
        )


class CreateBatchCaptureProvider(FakeProvider):
    async def generate(self, **values: object) -> GeneratedResult:
        self.sources = values["sources"]  # type: ignore[assignment]
        self.calls.append(values)
        sources = values["sources"]
        assert isinstance(sources, list)
        carried_refs = tuple(
            line.strip()
            for source in sources
            if source.source_type == "draft"
            for line in source.content.split("ORIGINAL SOURCE REFS:\n", 1)[-1].splitlines()
            if line.strip()
        )
        raw_refs = tuple(source.ref for source in sources if source.source_type != "draft")
        cited_refs = tuple(dict.fromkeys((*carried_refs, *raw_refs)))
        return GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="create_note",
                target_id=None,
                name="Generated.md",
                content="Draft grounded in the supplied sources.",
                tag_ids=(),
                preview="Create a note.",
                reason="Requested.",
                source_refs=cited_refs,
            ),
        )


@pytest.mark.anyio
async def test_create_note_default_completion_reservation_is_300_per_source() -> None:
    provider = CreateBatchCaptureProvider(GeneratedResult(kind="proposal"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )

    await service._generate_create_proposal(
        provider=provider,
        prompt="Create a note",
        sources=[GroundingSource("chunk-1", "note", "drive", "Note", "r1", "tiny")],
        instructions=[],
        safety_identifier="test",
        api_key=None,
        conversation_context=[],
    )

    assert len(provider.calls) == 1
    assert provider.calls[0]["max_completion_tokens"] == 300


@pytest.mark.anyio
async def test_create_note_single_batch_returns_generated_proposal_unchanged() -> None:
    generated = GeneratedResult(
        kind="proposal",
        proposal=GeneratedProposal(
            operation="create_note", target_id=None, name="Original title",
            content="# Original title\n\nBody.", tag_ids=("tag-1",),
            preview="Original preview.", reason="Original reason.",
            source_refs=("chunk-1",),
        ),
        metadata={"provider_field": "preserved"},
    )
    provider = FakeProvider(generated)
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )

    result = await service._generate_create_proposal(
        provider=provider,
        prompt="Create a note",
        sources=[GroundingSource("chunk-1", "note", "drive", "Note", "r1", "tiny")],
        instructions=[],
        safety_identifier="test",
        api_key=None,
        conversation_context=[],
    )

    assert result is generated
    assert len(provider.calls) == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("source_count", "expected_batches"),
    [(54, [54]), (55, [54, 1])],
)
async def test_create_note_batch_boundary_respects_16384_output_cap(
    source_count: int, expected_batches: list[int]
) -> None:
    provider = CreateBatchCaptureProvider(GeneratedResult(kind="proposal"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )
    sources = [
        GroundingSource(f"chunk-{value}", "note", "drive", "Note", "r1", "x")
        for value in range(source_count)
    ]

    await service._generate_create_proposal(
        provider=provider,
        prompt="Create a note",
        sources=sources,
        instructions=[],
        safety_identifier="test",
        api_key=None,
        conversation_context=[],
    )

    draft_calls = [call for call in provider.calls if call["route"] == AssistantRoute.CREATE_NOTE]
    assert [
        sum(source.source_type != "draft" for source in call["sources"])
        for call in draft_calls
    ] == expected_batches
    assert all(call["max_completion_tokens"] <= 16_384 for call in draft_calls)
    assert len(provider.calls) == len(draft_calls)


@pytest.mark.anyio
async def test_create_note_180_sources_are_packed_without_losing_citations() -> None:
    provider = CreateBatchCaptureProvider(GeneratedResult(kind="proposal"))
    provider.max_completion_tokens = 4_096  # type: ignore[attr-defined]
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )
    sources = [
        GroundingSource(f"chunk-{value}", "note", "drive", "Note", "r1", "x")
        for value in range(180)
    ]

    result = await service._generate_create_proposal(
        provider=provider,
        prompt="Create a note",
        sources=sources,
        instructions=[],
        safety_identifier="test",
        api_key=None,
        conversation_context=[],
    )

    draft_calls = [call for call in provider.calls if call["route"] == AssistantRoute.CREATE_NOTE]
    draft_batches = [call["sources"] for call in draft_calls]
    assert len(draft_calls) == 4
    assert all(len(batch) <= 54 for batch in draft_batches)  # type: ignore[arg-type]
    assert all(
        call["max_completion_tokens"] <= 16_384
        and call["max_completion_tokens"] >= len(batch) * 300
        for call, batch in zip(draft_calls, draft_batches, strict=True)
    )
    assert all(call["max_completion_tokens"] <= 16_384 for call in draft_calls)
    observed_refs = [
        source.ref
        for batch in draft_batches
        for source in batch
        if source.source_type != "draft"
    ]  # type: ignore[union-attr]
    expected_refs = [source.ref for source in sources]
    assert sorted(observed_refs) == sorted(expected_refs)
    assert len(observed_refs) == len(set(observed_refs))
    assert result.proposal is not None
    assert sorted(result.proposal.source_refs) == sorted(expected_refs)
    assert result.metadata["create_evidence_batches"] == 4
    assert len(provider.calls) == len(draft_calls) == 4
    assert all(call["route"] == AssistantRoute.CREATE_NOTE for call in provider.calls)


@pytest.mark.parametrize(
    ("route", "include_default_create_guidance"),
    [
        (AssistantRoute.CREATE_NOTE, False),
        (AssistantRoute.CREATE_NOTE, True),
        (AssistantRoute.MERGE_NOTE, False),
    ],
)
def test_create_request_estimator_counts_exact_route_specific_messages(
    route: AssistantRoute, include_default_create_guidance: bool
) -> None:
    sources = [
        GroundingSource(
            "chunk-1", "note-1", "drive-1", "Source note", "rev-1", "Evidence text."
        )
    ]
    prompt = "Create a concise note from the evidence."
    instructions = ["Prefer short headings."]
    conversation_context = ["Earlier create request.", "Earlier assistant proposal."]

    estimate = AssistantService._create_request_tokens(
        sources,
        prompt=prompt,
        instructions=instructions,
        conversation_context=conversation_context,
        route=route,
        include_default_create_guidance=include_default_create_guidance,
    )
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

    assert estimate == max(1, len(serialized_messages) // 4)
    if include_default_create_guidance:
        assert "DEFAULT CREATE GUIDANCE" in messages.system
    if route == AssistantRoute.MERGE_NOTE:
        assert "draft-merging assistant" in messages.system


def test_create_batch_packing_counts_default_guidance_in_system_prompt() -> None:
    provider = FakeProvider(GeneratedResult(kind="proposal"))
    sources = [
        GroundingSource(
            f"chunk-{index}", "note-1", "drive-1", "Source note", "rev-1", "Evidence text " * 12
        )
        for index in range(2)
    ]
    prompt = "Create a note from these sources."
    guidance = True
    two_source_tokens = AssistantService._create_request_tokens(
        sources,
        prompt=prompt,
        instructions=[],
        conversation_context=[],
        include_default_create_guidance=guidance,
    )
    one_source_tokens = AssistantService._create_request_tokens(
        sources[:1],
        prompt=prompt,
        instructions=[],
        conversation_context=[],
        include_default_create_guidance=guidance,
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        create_target_total_tokens=two_source_tokens + 2 * 300 + 512 - 1,
    )

    batches = service._source_batches(
        provider,
        sources,
        prompt=prompt,
        instructions=[],
        conversation_context=[],
        include_default_create_guidance=guidance,
        completion_tokens_per_source=300,
    )

    assert one_source_tokens <= service._create_input_budget(
        provider, source_count=1, completion_tokens_per_source=300
    )
    assert two_source_tokens > service._create_input_budget(
        provider, source_count=2, completion_tokens_per_source=300
    )
    assert [[source.ref for source in batch] for batch in batches] == [
        ["chunk-0"],
        ["chunk-1"],
    ]


@pytest.mark.anyio
async def test_create_note_is_batched_without_a_merge_request() -> None:
    class CapacityLimitedProvider(CreateBatchCaptureProvider):
        def create_input_token_capacity(
            self, *, completion_tokens: int, safety_margin_tokens: int
        ) -> int:
            return 50_000 - completion_tokens - safety_margin_tokens

    provider = CapacityLimitedProvider(GeneratedResult(kind="proposal"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )
    sources = [
        GroundingSource(f"chunk-{value}", "note", "drive", "Note", "r1", "x")
        for value in range(180)
    ]

    result = await service._generate_create_proposal(
        provider=provider,
        prompt="Create a note",
        sources=sources,
        instructions=[],
        safety_identifier="test",
        api_key=None,
        conversation_context=[],
    )

    assert sum(call["route"] == AssistantRoute.CREATE_NOTE for call in provider.calls) == 4
    assert not any(call["route"] == AssistantRoute.MERGE_NOTE for call in provider.calls)
    assert result.proposal is not None


def test_create_batch_budget_honors_provider_context_and_quota_capacity() -> None:
    provider = FakeProvider(GeneratedResult(kind="proposal"))
    provider.create_input_token_capacity = lambda **_: 3_000  # type: ignore[attr-defined]
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        create_target_total_tokens=50_000,
        create_reserved_completion_tokens=4_096,
        create_safety_margin_tokens=512,
    )

    assert service._create_input_budget(provider) == 3_000


def test_groq_create_capacity_honors_context_and_token_quota() -> None:
    provider = GroqChatProvider(
        api_key="secret",
        models=["test-model"],
        context_window_tokens=20_000,
        tokens_per_minute=8_000,
    )

    assert provider.create_input_token_capacity(
        completion_tokens=4_096, safety_margin_tokens=512
    ) == 3_392


@pytest.mark.anyio
async def test_best_fit_dispatcher_uses_smallest_eligible_provider_and_falls_back() -> None:
    calls: list[str] = []

    class Candidate:
        api_key = None
        supports_vision = False
        model = "model"

        def __init__(self, name: str, capacity: int, fail: bool = False) -> None:
            self.provider_name, self.capacity, self.fail = name, capacity, fail

        def create_input_token_capacity(self, **_: object) -> int:
            return self.capacity

        async def generate(self, **_: object) -> GeneratedResult:
            calls.append(self.provider_name)
            if self.fail:
                raise GenerativeAiError("failed")
            return GeneratedResult(kind="answer", answer="ok", metadata={"model": self.model})

    dispatcher = BestFitGenerativeAiProvider(
        [Candidate("large", 50_000), Candidate("small", 8_000, fail=True)]  # type: ignore[list-item]
    )
    result = await dispatcher.generate(
        prompt="short",
        route=AssistantRoute.GENERAL_ANSWER,
        sources=[],
        instructions=[],
        safety_identifier="test",
        api_keys={"small": "key", "large": "key"},
    )

    assert calls == ["small", "large"]
    assert result.metadata["selected_provider"] == "large"
    assert result.metadata["fallback_count"] == 1


@pytest.mark.anyio
async def test_best_fit_dispatcher_falls_back_on_transport_failure() -> None:
    calls: list[str] = []

    class Candidate:
        api_key = None
        supports_vision = False
        model = "model"

        def __init__(self, name: str, fail: bool = False) -> None:
            self.provider_name, self.fail = name, fail

        def create_input_token_capacity(self, **_: object) -> int:
            return 50_000

        async def generate(self, **_: object) -> GeneratedResult:
            calls.append(self.provider_name)
            if self.fail:
                raise ConnectionError("provider connection reset")
            return GeneratedResult(kind="answer", answer="ok", metadata={"model": self.model})

    dispatcher = BestFitGenerativeAiProvider(
        [Candidate("first", fail=True), Candidate("second")],  # type: ignore[list-item]
    )
    result = await dispatcher.generate(
        prompt="short",
        route=AssistantRoute.GENERAL_ANSWER,
        sources=[],
        instructions=[],
        safety_identifier="test",
        api_keys={"first": "key", "second": "key"},
    )

    assert calls == ["first", "second"]
    assert result.answer == "ok"
    assert result.metadata["fallback_count"] == 1


@pytest.mark.anyio
async def test_best_fit_timeout_log_uses_safe_timeout_reason(caplog: pytest.LogCaptureFixture) -> None:
    class Candidate:
        api_key = None
        supports_vision = False
        model = "test-model"

        def __init__(self, name: str, *, fail: bool = False) -> None:
            self.provider_name = name
            self.fail = fail
            self.last_response: dict[str, str] = {}

        def create_input_token_capacity(self, **_: object) -> int:
            return 50_000

        async def generate(self, **_: object) -> GeneratedResult:
            if self.fail:
                self.last_response = {"error_code": "provider_timeout"}
                raise GenerativeAiError(
                    "private timeout details", error_code="provider_timeout"
                )
            return GeneratedResult(kind="answer", answer="ok", metadata={"model": self.model})

    caplog.set_level("INFO", logger="ai_notes.integrations.generative_ai")
    dispatcher = BestFitGenerativeAiProvider(
        [Candidate("groq", fail=True), Candidate("openrouter")],  # type: ignore[list-item]
    )
    result = await dispatcher.generate(
        prompt="short",
        route=AssistantRoute.GENERAL_ANSWER,
        sources=[],
        instructions=[],
        safety_identifier="test",
        api_keys={"groq": "key", "openrouter": "key"},
        log_context={
            "household_id": "workspace-1",
            "actor_email": " Person@Example.com ",
            "operation_id": "timeout-test",
        },
    )

    assert result.answer == "ok"
    assert "household_id=workspace-1 actor_email=person@example.com" in caplog.text
    assert "provider=groq model=test-model disposition=fallback" in caplog.text
    assert "reason=provider_timeout error_code=provider_timeout" in caplog.text
    assert "private timeout details" not in caplog.text


@pytest.mark.anyio
async def test_best_fit_dispatcher_does_not_fallback_on_authentication_failure() -> None:
    calls: list[str] = []

    class Candidate:
        api_key = None
        supports_vision = False
        model = "model"

        def __init__(self, name: str, fail: bool = False) -> None:
            self.provider_name, self.fail = name, fail

        def create_input_token_capacity(self, **_: object) -> int:
            return 50_000

        async def generate(self, **_: object) -> GeneratedResult:
            calls.append(self.provider_name)
            if self.fail:
                raise GenerativeAiAuthenticationError(self.provider_name, 401)
            return GeneratedResult(kind="answer", answer="ok", metadata={"model": self.model})

    dispatcher = BestFitGenerativeAiProvider(
        [Candidate("first", fail=True), Candidate("second")]  # type: ignore[list-item]
    )

    with pytest.raises(GenerativeAiAuthenticationError):
        await dispatcher.generate(
            prompt="short",
            route=AssistantRoute.GENERAL_ANSWER,
            sources=[],
            instructions=[],
            safety_identifier="test",
            api_keys={"first": "key", "second": "key"},
        )

    assert calls == ["first"]


@pytest.mark.anyio
async def test_best_fit_dispatcher_stops_when_quota_failure_cannot_persist(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    rollbacks = 0

    class Candidate:
        api_key = None
        supports_vision = False
        model = "model"
        tokens_per_minute = None
        requests_per_minute = None
        tokens_per_day = None
        requests_per_day = None

        def __init__(self, name: str) -> None:
            self.provider_name = name

        def create_input_token_capacity(self, **_: object) -> int:
            return 50_000

        async def generate(self, **_: object) -> GeneratedResult:
            calls.append(self.provider_name)
            raise GenerativeAiError("provider unavailable")

    class FailingQuota:
        async def reserve(self, *_: object, **__: object) -> QuotaReservation:
            return QuotaReservation(ledger_id="ledger", reserved_tokens=1)

        async def fail(self, *_: object, **__: object) -> None:
            raise RuntimeError("quota database unavailable")

    async def record_rollback() -> None:
        nonlocal rollbacks
        rollbacks += 1

    monkeypatch.setattr(db_session, "rollback", record_rollback)
    dispatcher = BestFitGenerativeAiProvider(
        [Candidate("first"), Candidate("second")],  # type: ignore[list-item]
        quota_service=FailingQuota(),  # type: ignore[arg-type]
    )

    with pytest.raises(GenerativeAiError, match="quota accounting"):
        await dispatcher.generate(
            prompt="short",
            route=AssistantRoute.GENERAL_ANSWER,
            sources=[],
            instructions=[],
            safety_identifier="test",
            api_keys={"first": "key", "second": "key"},
            quota_session=db_session,
        )

    assert calls == ["first"]
    assert rollbacks == 1


@pytest.mark.anyio
async def test_create_note_rejects_note_sources(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    provider = FakeProvider(GeneratedResult(kind="answer", answer="Should not be generated."))
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=provider,
    )

    with pytest.raises(AssistantError, match="Notes cannot be used"):
        await service.submit(
            db_session,
            user=user,
            workspace=workspace,
            prompt="Create a note",
            note_ids=[],
            source_note_ids=["note-1"],
            explicit_route="create_note",
        )

    assert provider.calls == []


@pytest.mark.anyio
async def test_create_note_accepts_indexed_markdown_attachment(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    workspace_service.attachment_mime_type = "text/markdown"
    provider = FakeProvider(
        GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="create_note",
                target_id=None,
                name="Generated.md",
                content="# Generated",
                tag_ids=(),
                preview="Create Generated.md.",
                reason="Requested by the user.",
            ),
        )
    )
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=provider,
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Create a note",
        note_ids=[],
        attachment_ids=["attachment-1"],
        explicit_route="create_note",
    )

    assert result.kind == "proposal"
    assert provider.calls


@pytest.mark.anyio
async def test_create_preflight_queues_live_stale_revision_before_provider_call(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)

    class LiveRevisionWorkspace(FakeWorkspaceService):
        queued: list[str] = []

        async def get_attachment(self, *_: object, attachment_id: str, **__: object) -> AttachmentView:
            # Cached workspace view still says indexed; the live revision check below
            # finds that its extraction is missing.
            return AttachmentView(
                id=attachment_id, drive_file_id=f"drive-{attachment_id}",
                name="Quarterly plan.md", mime_type="text/markdown", trashed=False,
                modified_at=datetime.now(UTC), revision_id="live-revision-2",
                extraction_status="indexed",
            )

        async def ensure_attachment_ingestion(self, *_: object, attachment_id: str, **__: object) -> AttachmentView:
            self.queued.append(attachment_id)
            return AttachmentView(
                id=attachment_id, drive_file_id=f"drive-{attachment_id}",
                name="Quarterly plan.md", mime_type="text/markdown", trashed=False,
                modified_at=datetime.now(UTC), revision_id="live-revision-2",
                extraction_status="pending",
            )

    workspace_service = LiveRevisionWorkspace()
    provider = FakeProvider(GeneratedResult(kind="proposal"))
    service = AssistantService(workspace_service=workspace_service, provider=provider)  # type: ignore[arg-type]

    with pytest.raises(AssistantIndexingError, match=r"Quarterly plan\.md.*Try again"):
        await service.submit(
            db_session,
            user=user,
            workspace=workspace,
            prompt="Create a note from the selected source.",
            note_ids=[],
            attachment_ids=["attachment-1"],
            explicit_route="create_note",
        )

    assert workspace_service.queued == ["attachment-1"]
    assert provider.calls == []


@pytest.mark.anyio
async def test_create_provider_receives_chunk_description_and_original_text(
    db_session: AsyncSession,
) -> None:
    class CreateProvider(FakeProvider):
        async def generate(self, **values: object) -> GeneratedResult:
            self.sources = values["sources"]  # type: ignore[assignment]
            self.calls.append(values)
            if values["route"] == AssistantRoute.CREATE_RETRIEVAL_FILTER:
                return GeneratedResult(
                    kind="answer",
                    answer=json.dumps(
                        {
                            "retrieval_path": "topic_hybrid",
                            "topics": ["launch"],
                            "has_equation": False,
                            "has_table": False,
                        }
                    ),
                )
            return self.result

    class CreateRetrieval:
        @staticmethod
        def encode_query(_: str) -> tuple[float, ...]:
            return ()

    class CreateCardContext:
        @staticmethod
        async def build_topic_hybrid_context(*_: object, **__: object) -> object:
            chunk = SimpleNamespace(
                id="attachment-chunk-1",
                text="The launch was approved.",
                section_path=("Decisions",),
                line_start=4,
                line_end=4,
            )
            return SimpleNamespace(
                chunks=[
                    (
                        chunk,
                        None,
                        "attachment-1",
                        "attachment",
                        "attachment-revision-1",
                        "Launch decision summary",
                    )
                ]
            )

    user, workspace = await context(db_session)
    provider = CreateProvider(
        GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="create_note",
                target_id=None,
                name="Launch.md",
                content="# Launch",
                tag_ids=(),
                preview="Create launch note.",
                reason="Requested.",
                source_refs=("chunk-attachment-chunk-1",),
            ),
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        retrieval_service=CreateRetrieval(),  # type: ignore[arg-type]
        card_context_builder=CreateCardContext(),  # type: ignore[arg-type]
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Create a launch note.",
        note_ids=[],
        attachment_ids=["attachment-1"],
        explicit_route="create_note",
    )

    assert result.kind == "proposal"
    create_call = next(
        call for call in provider.calls if call["route"] == AssistantRoute.CREATE_NOTE
    )
    source = create_call["sources"][0]
    assert isinstance(source, GroundingSource)
    assert source.ref == "chunk-attachment-chunk-1"
    assert source.content == (
        "Chunk description: Launch decision summary\n\n"
        "Original text:\nThe launch was approved."
    )
    assert "Relevance card:" not in source.content
    assert "Evidence:" not in source.content


@pytest.mark.anyio
async def test_create_without_instruction_uses_workspace_default(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace.default_create_instruction = "Create concise meeting notes with decisions and owners."
    provider = FakeProvider(
        GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="create_note",
                target_id=None,
                name="Meeting.md",
                content="# Meeting",
                tag_ids=(),
                preview="Create Meeting.md.",
                reason="Default create instruction.",
            ),
        )
    )
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )

    await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="",
        note_ids=[],
        attachment_ids=["attachment-1"],
        explicit_route="create_note",
    )

    assert provider.calls[0]["prompt"] == workspace.default_create_instruction
    assert provider.calls[0]["include_default_create_guidance"] is False


@pytest.mark.anyio
async def test_groq_adapter_uses_chat_completion_json_and_falls_back_to_another_model() -> None:
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.read().decode())
        assert request.url.path == "/openai/v1/chat/completions"
        assert payload["response_format"] == {"type": "json_object"}
        assert payload["max_completion_tokens"] == 2_048
        assert "valid JSON object" in payload["messages"][0]["content"]
        assert '"kind": "answer"' in payload["messages"][0]["content"]
        assert '"proposal": {' not in payload["messages"][0]["content"]
        assert '"operation": "create_note"' not in payload["messages"][0]["content"]
        calls.append(payload["model"])
        if payload["model"] == "first-model":
            return httpx.Response(429, json={"error": {"message": "limited"}})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"kind":"answer","answer":"Grounded answer",'
                                '"citations":[{"source_ref":"source-1"}],"proposal":null}'
                            )
                        }
                    }
                ],
                "usage": {"total_tokens": 12, "prompt_tokens_details": {"cached_tokens": 8}},
            },
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="https://api.groq.com"
    )
    provider = GroqChatProvider(
        api_key="secret",
        models=["first-model", "second-model"],
        base_url="https://api.groq.com/openai/v1",
        client=client,
    )
    result = await provider.generate(
        prompt="Answer",
        route=AssistantRoute.ANSWER_FROM_NOTES,
        sources=[GroundingSource("source-1", "note-1", "drive-1", "One.md", "r1", "Text")],
        instructions=[],
        safety_identifier="opaque",
    )
    await client.aclose()

    assert result.answer == "Grounded answer"
    assert result.metadata == {"total_tokens": 12, "cached_tokens": 8, "model": "second-model"}
    assert calls == ["first-model", "second-model"]


@pytest.mark.parametrize(
    ("route", "expected_prompt", "required_text"),
    [
        (
            AssistantRoute.GENERAL_ANSWER,
            GENERAL_ANSWER_SYSTEM_PROMPT,
            "using general knowledge",
        ),
        (
            AssistantRoute.ANSWER_FROM_NOTES,
            GROUNDED_ANSWER_SYSTEM_PROMPT,
            "Use only the supplied sources",
        ),
        (
            AssistantRoute.CREATE_NOTE,
            CREATE_NOTE_SYSTEM_PROMPT,
            "exactly one create_note operation",
        ),
        (
            AssistantRoute.MERGE_NOTE,
            MERGE_NOTE_SYSTEM_PROMPT,
            "draft-merging assistant",
        ),
        (
            AssistantRoute.UPDATE_NOTE,
            UPDATE_NOTE_SYSTEM_PROMPT,
            "exactly one update_note operation",
        ),
        (
            AssistantRoute.COMBINED_ANSWER,
            COMBINED_ANSWER_SYSTEM_PROMPT,
            "general-information draft",
        ),
    ],
)
def test_assistant_system_prompt_is_route_specific(
    route: AssistantRoute, expected_prompt: str, required_text: str
) -> None:
    prompt = assistant_system_prompt(route=route)

    assert prompt == expected_prompt
    assert required_text in prompt
    assert "Return exactly one valid JSON object with only these keys" in prompt
    if route == AssistantRoute.UPDATE_NOTE:
        assert "Mapping scores are internal retrieval metadata" not in prompt
    if route in {
        AssistantRoute.GENERAL_ANSWER,
        AssistantRoute.ANSWER_FROM_NOTES,
        AssistantRoute.COMBINED_ANSWER,
    }:
        assert '"kind": "answer"' in prompt
        assert '"kind": "proposal"' not in prompt
    else:
        assert '"kind": "proposal"' in prompt
        assert '"kind": "answer"' not in prompt
        assert '"proposal": {' in prompt


@pytest.mark.anyio
async def test_groq_create_prompt_requires_markdown_note_content() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.read().decode())
        assert "exactly one create_note operation" in payload["messages"][0]["content"]
        assert (
            "Use only the supplied sources for factual claims."
            in payload["messages"][0]["content"]
        )
        assert (
            "use one clear # title and meaningful ## headings"
            in payload["messages"][0]["content"]
        )
        assert '"name": "note name"' in payload["messages"][0]["content"]
        assert '"content": "Markdown note content"' in payload["messages"][0]["content"]
        assert '"answer": null' not in payload["messages"][0]["content"]
        assert '"patches"' not in payload["messages"][0]["content"]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"kind":"proposal","answer":null,"citations":[],"proposal":'
                                '{"operation":"create_note","target_id":null,"name":"Plan.md",'
                                '"content":"# Plan","tag_ids":[],"preview":"Create note.",'
                                '"reason":"Requested.","source_refs":[],"patches":[]}}'
                            )
                        }
                    }
                ]
            },
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="https://api.groq.com"
    )
    provider = GroqChatProvider(
        api_key="secret",
        models=["test-model"],
        base_url="https://api.groq.com/openai/v1",
        client=client,
    )
    result = await provider.generate(
        prompt="Create a plan",
        route=AssistantRoute.CREATE_NOTE,
        sources=[],
        instructions=[],
        safety_identifier="opaque",
    )
    await client.aclose()

    assert result.proposal is not None and result.proposal.content == "# Plan"
