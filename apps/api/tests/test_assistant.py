import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from cryptography.fernet import Fernet
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.core.security import TokenCipher
from ai_notes.db.models import (
    AiConversation,
    AiMessage,
    AiProviderCredential,
    AiRun,
    ApprovalRequest,
    Base,
    ChunkCard,
    ChunkCluster,
    ChunkClusterMember,
    ContentChunk,
    ContentEmbedding,
    Rule,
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
    GenerativeAiError,
    GroqChatProvider,
    GroundingSource,
    SectionPatch,
    assistant_system_prompt,
)
from ai_notes.services.ai_credentials import AiCredentialService
from ai_notes.services.assistant import (
    AssistantConflictError,
    AssistantError,
    AssistantService,
    AssistantUnavailableError,
    Citation,
)
from ai_notes.services.assistant_routes import AssistantRoute
from ai_notes.services.chunk_cards import CardContextBuilder
from ai_notes.services.provider_quota import (
    ProviderQuotaService,
    ProviderQuotaUnavailableError,
    QuotaReservation,
)
from ai_notes.services.retrieval import RetrievedChunk
from ai_notes.services.workspace import AttachmentView, NoteView


class FakeWorkspaceService:
    def __init__(self) -> None:
        self.revision = "revision-1"
        self.content = "# Plan\nShip the assistant."
        self.note_extraction_status = "indexed"
        self.attachment_mime_type = "application/pdf"
        self.executed: list[tuple[str, object]] = []
        self.rules: list[object] = []
        self.get_note_calls: list[str] = []
        self.update_grounding_calls: list[str] = []

    async def get_note(self, *_: object, note_id: str, **__: object) -> NoteView:
        self.get_note_calls.append(note_id)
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

    async def resolve_rules(self, *_: object, **__: object) -> list[object]:
        return self.rules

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
        self.calls: list[dict[str, object]] = []

    async def generate(self, **values: object) -> GeneratedResult:
        self.sources = values["sources"]  # type: ignore[assignment]
        self.calls.append(values)
        return self.result


class MissingPersonalGroqCredential:
    async def groq_key(self, *_: object, **__: object) -> None:
        return None


class BatchedCreateProvider(FakeProvider):
    async def generate(self, **values: object) -> GeneratedResult:
        self.sources = values["sources"]  # type: ignore[assignment]
        self.calls.append(values)
        call_number = len(self.calls)
        refs = tuple(source.ref for source in self.sources)
        return GeneratedResult(
            kind="proposal",
            proposal=GeneratedProposal(
                operation="create_note",
                target_id=None,
                name="Generated.md",
                content=f"# Draft {call_number}\n\nSOURCE {refs[0]}",
                tag_ids=(),
                preview="Create a note.",
                reason="Requested.",
                source_refs=(refs[0],) if call_number < 3 else ("batch-1", "batch-2"),
            ),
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
        self, *_: object, revisions_by_note_id: dict[str, str], prompt: str, **__: object
    ) -> list[RetrievedChunk]:
        section = "Timeline" if "timeline" in prompt.casefold() else "Plan"
        return [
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
            )
            for note_id, revision_id in revisions_by_note_id.items()
        ]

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
    context = await builder.build(
        None,
        workspace_id="workspace",
        instruction="explain useful detail",
        note_revisions={},
        attachment_revisions={},
    )

    assert context is not None
    assert context.chunks == ()
    assert context.labels == ()


@pytest.mark.anyio
async def test_card_context_strict_selection_matches_all_generated_metadata() -> None:
    chunk = ContentChunk(
        id="equation", workspace_id="workspace", content_extraction_id="extraction", ordinal=1,
        text="E = mc^2", section_path=["Relativity"], page_start=None, page_end=None,
        line_start=None, line_end=None, character_start=0, character_end=8,
        content_checksum="checksum", search_text="Relativity equation",
    )
    builder = CardContextBuilder(provider_name="groq", model="test")

    async def rows(*_: object) -> list[tuple[ContentChunk, ChunkCard, None, str, str, str]]:
        return [(
            chunk,
            ChunkCard(
                description="Mass energy equivalence.", document_title="Physics Primer",
                section_topic="Relativity", has_equation=True, has_table=False,
                description_vector_data=[1.0, 0.0], importance="core", coverage_roles=[],
            ),
            None, "attachment", "attachment", "revision",
        )]

    builder._rows = rows  # type: ignore[method-assign]
    context = await builder.build_strict_selected_context(
        None, workspace_id="workspace", attachment_revisions={"attachment": "revision"},
        document_title="physics   primer", section_topic="relativity",
        has_equation=True, has_table=False, instruction="relativity equation",
        query_vector=(1.0, 0.0),
    )

    assert context is not None
    assert [item[0].id for item in context.chunks] == ["equation"]


@pytest.mark.anyio
async def test_card_context_strict_selection_matches_document_title_candidates() -> None:
    chunk = ContentChunk(
        id="candidate-title", workspace_id="workspace", content_extraction_id="extraction", ordinal=1,
        text="Evidence", section_path=["Plan"], page_start=None, page_end=None, line_start=None,
        line_end=None, character_start=0, character_end=8, content_checksum="checksum-title",
        search_text="Plan evidence",
    )
    builder = CardContextBuilder(provider_name="groq", model="test")

    async def rows(*_: object) -> list[tuple[ContentChunk, ChunkCard, None, str, str, str]]:
        return [(
            chunk,
            ChunkCard(
                description="Plan evidence", document_title="outline — Plan",
                document_title_candidates=["outline", "Plan"], section_topic="Plan",
                has_equation=False, has_table=False, description_vector_data=[1.0, 0.0],
                importance="core", coverage_roles=[],
            ),
            None, "attachment", "attachment", "revision",
        )]

    builder._rows = rows  # type: ignore[method-assign]
    context = await builder.build_strict_selected_context(
        None, workspace_id="workspace", attachment_revisions={"attachment": "revision"},
        document_title="plan", section_topic=None, has_equation=False, has_table=False,
        instruction="plan evidence", query_vector=(1.0, 0.0),
    )

    assert context is not None
    assert [item[0].id for item in context.chunks] == ["candidate-title"]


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
async def test_card_context_strict_fallback_excludes_boilerplate_without_reranking() -> None:
    def chunk(chunk_id: str, ordinal: int) -> ContentChunk:
        return ContentChunk(
            id=chunk_id, workspace_id="workspace", content_extraction_id="extraction",
            ordinal=ordinal, text=f"Evidence {chunk_id}", section_path=[chunk_id],
            page_start=None, page_end=None, line_start=None, line_end=None,
            character_start=0, character_end=10, content_checksum=f"checksum-{chunk_id}",
            search_text=f"{chunk_id} evidence",
        )

    class FailingReranker:
        def score(self, *_: object) -> list[float]:
            raise AssertionError("strict fallback must not rerank")

    builder = CardContextBuilder(
        provider_name="groq", model="test", reranker=FailingReranker(),
        rerank_retention_fraction=0.15,
    )

    async def rows(*_: object) -> list[tuple[ContentChunk, ChunkCard, None, str, str, str]]:
        return [
            (
                chunk("boilerplate", 1),
                ChunkCard(
                    description="Administrative notice", document_title="Paper",
                    section_topic="Notice", has_equation=False, has_table=False,
                    description_vector_data=[0.0, 1.0], importance="boilerplate", coverage_roles=[],
                ),
                None, "attachment", "attachment", "revision",
            ),
            (
                chunk("later", 3),
                ChunkCard(
                    description="Useful later detail", document_title="Paper",
                    section_topic="Later", has_equation=False, has_table=False,
                    description_vector_data=[0.0, 1.0], importance="supporting", coverage_roles=[],
                ),
                None, "attachment", "attachment", "revision",
            ),
            (
                chunk("first", 2),
                ChunkCard(
                    description="Useful first detail", document_title="Paper",
                    section_topic="First", has_equation=False, has_table=False,
                    description_vector_data=[0.0, 1.0], importance="core", coverage_roles=[],
                ),
                None, "attachment", "attachment", "revision",
            ),
        ]

    builder._rows = rows  # type: ignore[method-assign]
    context = await builder.build_strict_selected_context(
        None, workspace_id="workspace", attachment_revisions={"attachment": "revision"},
        document_title="paper", section_topic=None, has_equation=False, has_table=False,
        instruction="interview-ready notes", query_vector=(1.0, 0.0),
    )

    assert context is not None
    assert [item[0].id for item in context.chunks] == ["first", "later"]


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
    assert provider.calls[0]["max_completion_tokens"] == 160
    assert "AVAILABLE DOCUMENT TITLES" not in str(provider.calls[0]["prompt"])


@pytest.mark.anyio
async def test_card_context_returns_no_evidence_when_no_cluster_qualifies() -> None:
    chunk = ContentChunk(
        id="distant",
        workspace_id="workspace",
        content_extraction_id="extraction",
        ordinal=1,
        text="Unrelated evidence",
        section_path=["Other"],
        page_start=None,
        page_end=None,
        line_start=None,
        line_end=None,
        character_start=0,
        character_end=18,
        content_checksum="checksum",
        search_text="Other unrelated evidence",
    )
    builder = CardContextBuilder(
        provider_name="groq", model="test", cluster_similarity_threshold=0.65
    )

    async def rows(*_: object) -> list[tuple[ContentChunk, ChunkCard, str, None, str, str]]:
        return [
            (
                chunk,
                ChunkCard(description="Unrelated", importance="core", coverage_roles=[]),
                "note",
                None,
                "note",
                "revision",
            )
        ]

    class EmptyMembershipSession:
        async def execute(self, *_: object) -> list[tuple[object, object, object]]:
            return []

    builder._rows = rows  # type: ignore[method-assign]
    context = await builder.build(
        EmptyMembershipSession(),  # type: ignore[arg-type]
        workspace_id="workspace",
        instruction="Find equations",
        note_revisions={},
        attachment_revisions={},
        query_vector=(1.0, 0.0),
    )

    assert context is not None
    assert context.chunks == ()


@pytest.mark.anyio
async def test_card_context_uses_matching_cluster_and_nearby_core_supporting_chunks() -> None:
    def chunk(identifier: str, ordinal: int) -> ContentChunk:
        return ContentChunk(
            id=identifier,
            workspace_id="workspace",
            content_extraction_id="extraction",
            ordinal=ordinal,
            text=f"Evidence {ordinal}",
            section_path=["Plan"],
            page_start=None,
            page_end=None,
            line_start=None,
            line_end=None,
            character_start=0,
            character_end=10,
            content_checksum=f"checksum-{ordinal}",
            search_text=f"Plan evidence {ordinal}",
        )

    close, distant = chunk("close", 1), chunk("distant", 2)
    cluster = ChunkCluster(
        id="cluster",
        workspace_id="workspace",
        content_extraction_id="extraction",
        centroid_vector=[1.0, 0.0],
        representative_chunk_id=close.id,
        label="Delivery plan",
        member_count=2,
    )
    memberships = [
        (
            cluster,
            ChunkClusterMember(
                chunk_cluster_id=cluster.id, content_chunk_id=close.id, similarity=1
            ),
            ContentEmbedding(
                workspace_id="workspace",
                content_chunk_id=close.id,
                model_name="test",
                model_revision="test",
                input_checksum="checksum-1",
                status="indexed",
                vector_data=[0.9, 0.1],
            ),
        ),
        (
            cluster,
            ChunkClusterMember(
                chunk_cluster_id=cluster.id, content_chunk_id=distant.id, similarity=1
            ),
            ContentEmbedding(
                workspace_id="workspace",
                content_chunk_id=distant.id,
                model_name="test",
                model_revision="test",
                input_checksum="checksum-2",
                status="indexed",
                vector_data=[0.8, 0.6],
            ),
        ),
    ]

    class FakeClusterSession:
        async def execute(self, *_: object) -> list[tuple[object, object, object]]:
            return memberships

    class FakeReranker:
        def score(self, instruction: str, chunks: list[str]) -> list[float]:
            assert instruction == "delivery plan"
            assert chunks == [
                "Heading: Plan\nTopics: \nDescription: Close\nChunk: Evidence 1",
                "Heading: Plan\nTopics: \nDescription: Distant\nChunk: Evidence 2",
            ]
            return [0.1, 0.9]

    builder = CardContextBuilder(
        provider_name="groq",
        model="test",
        cluster_similarity_threshold=0.8,
        chunk_similarity_threshold=0.5,
        reranker=FakeReranker(),
        rerank_retention_fraction=0.5,
    )

    async def rows(*_: object) -> list[tuple[ContentChunk, ChunkCard, str, None, str, str]]:
        return [
            (
                distant,
                ChunkCard(description="Distant", importance="supporting", coverage_roles=[]),
                "note",
                None,
                "note",
                "r1",
            ),
            (
                close,
                ChunkCard(description="Close", importance="core", coverage_roles=[]),
                "note",
                None,
                "note",
                "r1",
            ),
        ]

    builder._rows = rows  # type: ignore[method-assign]
    context = await builder.build(
        FakeClusterSession(),  # type: ignore[arg-type]
        workspace_id="workspace",
        instruction="delivery plan",
        note_revisions={},
        attachment_revisions={},
        query_vector=(1.0, 0.0),
    )

    assert context is not None
    assert [item[0].id for item in context.chunks] == ["distant"]
    assert context.labels == ("Delivery plan",)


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
    assert await service.llama_parse_key(db_session, user=user) == "personal-llamaparse-key"
    assert await service.groq_key(db_session, user=user) is None


@pytest.mark.anyio
async def test_note_question_persists_audit_and_validated_citation(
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
    messages = list(await db_session.scalars(select(AiMessage).order_by(AiMessage.created_at)))
    assert [message.role for message in messages] == ["user", "assistant"]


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

    assert [source.content for source in provider.sources] == ["# Plan\nShip this week."]
    assert "Timeline" not in provider.sources[0].content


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
async def test_update_drafting_uses_indexed_content_without_a_drive_read(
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
        ),
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    await service.submit(
        db_session,
        user=user,
        workspace=workspace,
        prompt="Update the plan",
        note_ids=["note-1"],
        explicit_route="update_note",
    )

    assert workspace_service.update_grounding_calls == ["note-1", "note-1"]
    assert workspace_service.get_note_calls == []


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
async def test_conversation_context_is_limited_by_route_and_prior_operation(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    conversation = AiConversation(workspace_id=workspace.id, created_by_user_id=user.id)
    db_session.add(conversation)
    await db_session.flush()
    start = datetime(2026, 1, 1, tzinfo=UTC)
    for index in range(5):
        db_session.add_all(
            [
                AiMessage(
                    conversation_id=conversation.id,
                    role="user",
                    content=f"Question {index}",
                    created_at=start + timedelta(minutes=index * 2),
                ),
                AiMessage(
                    conversation_id=conversation.id,
                    role="assistant",
                    content=f"Answer {index}",
                    created_at=start + timedelta(minutes=index * 2 + 1),
                ),
            ]
        )
    await db_session.commit()
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),
        provider=FakeProvider(  # type: ignore[arg-type]
            GeneratedResult(kind="answer", answer="Unused.")
        ),
    )

    answer_context = await service._conversation_context(
        db_session, conversation.id, route=AssistantRoute.GENERAL_ANSWER
    )
    assert len(answer_context) == 8
    assert answer_context[0] == "user: Question 1"
    assert answer_context[-1] == "assistant: Answer 4"

    assert (
        await service._conversation_context(
            db_session, conversation.id, route=AssistantRoute.UPDATE_NOTE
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
        db_session, conversation.id, route=AssistantRoute.UPDATE_NOTE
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
async def test_section_patches_create_independent_approvals_for_one_note(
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
                    operation="update_note",
                    target_id="note-1",
                    name=None,
                    content=None,
                    tag_ids=(),
                    preview="Update the plan and timeline.",
                    reason="Requested update.",
                    source_refs=("source-1",),
                    patches=(
                        SectionPatch("Plan", "replace", "Updated plan."),
                        SectionPatch("Timeline", "replace", "Updated timeline."),
                    ),
                ),
            )
        ),
        retrieval_service=FakeWorkspaceRetrievalService(),  # type: ignore[arg-type]
    )

    await service.submit(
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
    assert workspace_service.executed == [("update_note", ("note-1", "# Plan\nUpdated plan.\n"))]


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
async def test_update_sends_all_resolved_rule_text_to_groq_in_precedence_order(
    db_session: AsyncSession,
) -> None:
    user, workspace = await context(db_session)
    workspace_service = FakeWorkspaceService()
    workspace_service.rules = [
        Rule(
            id="global-rule",
            workspace_id=workspace.id,
            scope_type="global",
            scope_id=None,
            operation="update_note",
            effect="allow",
            instruction="Use US English.",
            priority=0,
            version=1,
            created_by_user_id=user.id,
        ),
        Rule(
            id="note-rule",
            workspace_id=workspace.id,
            scope_type="note",
            scope_id="note-1",
            operation="update_note",
            effect="deny",
            instruction="Use British spelling for this note.",
            priority=0,
            version=1,
            created_by_user_id=user.id,
        ),
    ]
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
        "Use US English.",
        "Use British spelling for this note.",
    ]
    run = await db_session.scalar(select(AiRun).order_by(AiRun.created_at.desc()))
    assert run is not None
    assert {"rule_id": "global-rule", "rule_version": 1} in run.input_references
    assert {
        "rule_resolution": "deterministic",
        "effective_instruction_count": 2,
    } in run.input_references


@pytest.mark.anyio
async def test_update_rejects_images_when_vision_is_not_configured(db_session: AsyncSession) -> None:
    user, workspace = await context(db_session)
    provider = FakeProvider(GeneratedResult(kind="answer", answer="Should not run."))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
    )

    with pytest.raises(AssistantError, match="Image updates are unavailable"):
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
        create_parent_id="folder-1",
        explicit_route="create_note",
    )

    assert result.kind == "proposal"
    assert result.approval_id is not None
    assert provider.sources == []
    approval = await db_session.get(ApprovalRequest, result.approval_id)
    assert approval is not None and approval.proposal["parent_id"] == "folder-1"
    assert workspace_service.executed == []


@pytest.mark.anyio
async def test_create_note_batches_evidence_and_rewrites_merge_citations() -> None:
    provider = BatchedCreateProvider(GeneratedResult(kind="proposal"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        create_target_total_tokens=110,
        create_reserved_completion_tokens=1,
        create_safety_margin_tokens=0,
    )
    sources = [
        GroundingSource(f"chunk-{value}", "note", "drive", "Note", "r1", "x" * 8)
        for value in range(1, 3)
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

    assert len(provider.calls) == 3
    assert result.proposal is not None
    assert result.proposal.source_refs == ("chunk-1", "chunk-2")
    assert result.metadata["create_evidence_batches"] == 2
    merge_call = provider.calls[-1]
    assert "max_completion_tokens" not in merge_call
    assert merge_call["route"] == AssistantRoute.MERGE_NOTE
    assert [source.ref for source in merge_call["sources"]] == ["batch-1", "batch-2"]
    assert all("SOURCE REFS (" not in source.content for source in merge_call["sources"])
    assert [source.content for source in merge_call["sources"]] == [
        "DRAFT:\n# Draft 1\n\nSOURCE chunk-1",
        "DRAFT:\n# Draft 2\n\nSOURCE chunk-2",
    ]


@pytest.mark.anyio
async def test_create_note_batches_accepts_original_chunk_citations_from_merge() -> None:
    class OriginalChunkCitationProvider(BatchedCreateProvider):
        async def generate(self, **values: object) -> GeneratedResult:
            result = await super().generate(**values)
            if len(self.calls) == 3:
                assert result.proposal is not None
                return GeneratedResult(
                    kind="proposal",
                    proposal=GeneratedProposal(
                        operation=result.proposal.operation,
                        target_id=result.proposal.target_id,
                        name=result.proposal.name,
                        content=result.proposal.content,
                        tag_ids=result.proposal.tag_ids,
                        preview=result.proposal.preview,
                        reason=result.proposal.reason,
                        source_refs=("chunk-2",),
                        patches=result.proposal.patches,
                    ),
                )
            return result

    provider = OriginalChunkCitationProvider(GeneratedResult(kind="proposal"))
    service = AssistantService(
        workspace_service=FakeWorkspaceService(),  # type: ignore[arg-type]
        provider=provider,
        create_target_total_tokens=110,
        create_reserved_completion_tokens=1,
        create_safety_margin_tokens=0,
    )
    sources = [
        GroundingSource(f"chunk-{value}", "note", "drive", "Note", "r1", "x" * 8)
        for value in range(1, 3)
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

    assert result.proposal is not None
    assert result.proposal.source_refs == ("chunk-2",)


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
