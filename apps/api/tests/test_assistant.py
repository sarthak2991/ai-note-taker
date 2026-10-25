import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pytest
from cryptography.fernet import Fernet
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.core.security import TokenCipher
from ai_notes.db.models import (
    AiMessage,
    AiProviderCredential,
    AiRun,
    ApprovalRequest,
    Base,
    User,
    Workspace,
)
from ai_notes.integrations.generative_ai import (
    GeneratedCitation,
    GeneratedProposal,
    GeneratedResult,
    GroqChatProvider,
    GroundingSource,
)
from ai_notes.services.ai_credentials import AiCredentialService
from ai_notes.services.assistant import AssistantConflictError, AssistantService
from ai_notes.services.assistant_router import AssistantQueryRouter, AssistantRoute
from ai_notes.services.embedding_router import EmbeddingRouteDecision, LocalNotesEmbeddingRouter
from ai_notes.services.retrieval import RetrievedChunk
from ai_notes.services.workspace import NoteView


class FakeWorkspaceService:
    def __init__(self) -> None:
        self.revision = "revision-1"
        self.executed: list[tuple[str, object]] = []

    async def get_note(self, *_: object, note_id: str, **__: object) -> NoteView:
        return NoteView(
            id=note_id,
            drive_file_id=f"drive-{note_id}",
            name="Plan.md",
            mime_type="text/markdown",
            parent_ids=("root",),
            trashed=False,
            modified_at=datetime.now(UTC),
            revision_id=self.revision,
            content="# Plan\nShip the assistant.",
        )

    async def resolve_rules(self, *_: object, **__: object) -> list[object]:
        return []

    async def update_note(
        self, *_: object, note_id: str, content: str | None, **__: object
    ) -> None:
        self.executed.append(("update_note", (note_id, content)))

    async def create_note(self, *_: object, name: str, content: str, **__: object) -> None:
        self.executed.append(("create_note", (name, content)))

    async def set_note_trashed(self, *_: object, note_id: str, **__: object) -> None:
        self.executed.append(("trash_note", note_id))

    async def create_topic(self, *_: object, name: str, **__: object) -> None:
        self.executed.append(("create_topic", name))

    async def set_note_tags(
        self, *_: object, note_id: str, tag_ids: list[str], **__: object
    ) -> None:
        self.executed.append(("assign_tags", (note_id, tag_ids)))


class FakeProvider:
    provider_name = "fake"
    model = "fake-model"

    def __init__(self, result: GeneratedResult) -> None:
        self.result = result
        self.sources: list[GroundingSource] = []

    async def generate(self, **values: object) -> GeneratedResult:
        self.sources = values["sources"]  # type: ignore[assignment]
        return self.result


class FakeWorkspaceRetrievalService:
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


def test_router_prefers_explicit_routes_and_conservative_keywords() -> None:
    router = AssistantQueryRouter()

    assert router.route("Anything", "summarize") == AssistantRoute.SUMMARIZE
    assert router.route("Please create a note for this") == AssistantRoute.CREATE_NOTE
    assert router.route("What does this mean?") == AssistantRoute.ANSWER_FROM_NOTES
    assert router.route("Anything", "invalid") == AssistantRoute.UNSUPPORTED


class FakeSemanticRouter:
    def route(self, _: str) -> EmbeddingRouteDecision:
        return EmbeddingRouteDecision(AssistantRoute.UPDATE_NOTE, 0.92, 0.22)


def test_router_uses_semantic_decision_only_without_an_explicit_route() -> None:
    router = AssistantQueryRouter(FakeSemanticRouter())

    assert router.route("Please improve the prose") == AssistantRoute.UPDATE_NOTE
    assert router.route("Please improve the prose", "summarize") == AssistantRoute.SUMMARIZE


class FakeEmbeddingEncoder:
    def encode(self, _: str) -> tuple[float, ...]:
        return (1.0, 0.0)


def test_local_notes_embedding_router_requires_a_clear_match() -> None:
    with TemporaryDirectory() as directory:
        artifact = Path(directory) / "notes-router.json"
        artifact.write_text(
            json.dumps(
                {
                    "records": [
                        {"route": "summarize", "embedding": [1.0, 0.0]},
                        {"route": "update_note", "embedding": [0.1, 0.9]},
                    ]
                }
            ),
            encoding="utf-8",
        )
        router = LocalNotesEmbeddingRouter(
            artifact_path=artifact,
            encoder=FakeEmbeddingEncoder(),
            minimum_score=0.8,
            minimum_margin=0.2,
        )

        decision = router.route("make this brief")

    assert decision is not None
    assert decision.route == AssistantRoute.SUMMARIZE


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
async def test_read_only_answer_persists_audit_and_validated_citation(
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
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Summarize this note",
        note_ids=["note-1"],
        explicit_route="summarize",
    )

    assert result.kind == "answer"
    assert result.citations[0].drive_file_id == "drive-note-1"
    assert provider.sources[0].content.startswith("# Plan")
    run = await db_session.get(AiRun, result.run_id)
    assert run is not None and run.status == "completed"
    messages = list(await db_session.scalars(select(AiMessage).order_by(AiMessage.created_at)))
    assert [message.role for message in messages] == ["user", "assistant"]


@pytest.mark.anyio
async def test_workspace_grounding_searches_ranked_current_chunks_without_selection(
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
        explicit_route="search_notes",
    )

    assert result.answer == "Ship the assistant this week."
    assert provider.sources[0].ref == "chunk-chunk-1"
    assert provider.sources[0].content == "Ship the assistant this week."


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
    assert result.approval_id is not None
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

    assert await service.recover_interrupted_approvals(
        db_session, user=user, workspace=workspace
    ) == 1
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
    service = AssistantService(
        workspace_service=workspace_service,  # type: ignore[arg-type]
        provider=FakeProvider(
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
        ),
    )

    result = await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Create a note",
        note_ids=[],
        explicit_route="create_note",
    )

    assert result.kind == "proposal"
    assert result.approval_id is not None
    assert workspace_service.executed == []


@pytest.mark.anyio
async def test_groq_adapter_uses_chat_completion_json_and_falls_back_to_another_model() -> None:
    calls: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.read().decode())
        assert request.url.path == "/openai/v1/chat/completions"
        assert payload["response_format"] == {"type": "json_object"}
        calls.append(payload["model"])
        if payload["model"] == "first-model":
            return httpx.Response(429, json={"error": {"message": "limited"}})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": (
                    '{"kind":"answer","answer":"Grounded answer",'
                    '"citations":[{"source_ref":"source-1"}],"proposal":null}'
                )}}],
                "usage": {"total_tokens": 12},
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
        sources=[
            GroundingSource("source-1", "note-1", "drive-1", "One.md", "r1", "Text")
        ],
        instructions=[],
        safety_identifier="opaque",
    )
    await client.aclose()

    assert result.answer == "Grounded answer"
    assert result.metadata == {"total_tokens": 12, "model": "second-model"}
    assert calls == ["first-model", "second-model"]
