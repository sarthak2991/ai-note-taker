import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.db.models import Base, User, Workspace
from ai_notes.services.assistant import AssistantReply, Citation
from ai_notes.services.mcp_add_sessions import SelectedContent
from ai_notes.services.mcp_knowledge import McpKnowledgeService
from ai_notes.services.mcp_knowledge_promotions import McpKnowledgeAnswerMarkerService


@pytest.fixture
async def db_session():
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


async def _owner(session: AsyncSession, suffix: str = "one") -> tuple[User, Workspace]:
    user = User(google_subject=f"subject-{suffix}", email=f"{suffix}@example.test")
    workspace = Workspace(name=f"Workspace {suffix}")
    session.add_all([user, workspace])
    await session.flush()
    return user, workspace


class FakeAssistant:
    async def submit(self, *_: object, **__: object) -> AssistantReply:
        return AssistantReply(
            "conversation",
            "run",
            "answer_from_notes",
            "answer",
            "The grounded answer.",
            (Citation("chunk-1", "note-1", None, "note", "drive", "Plan", "rev-1"),),
            None,
            None,
        )


def _answer_content(answer_id: str, content: str = "The grounded answer.") -> list[SelectedContent]:
    return [
        SelectedContent(
            "Previous answer", content, "assistant", "ai_notes.ask_knowledge", answer_id
        )
    ]


@pytest.mark.anyio
async def test_answer_records_a_server_marker_without_authorizing_promotion(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _owner(db_session)
    service = McpKnowledgeService(
        assistant=FakeAssistant(),  # type: ignore[arg-type]
        answer_markers=McpKnowledgeAnswerMarkerService(),
    )

    result = await service.answer(
        db_session,
        user=user,
        workspace=workspace,
        question="What was decided?",
        note_ids=["note-1"],
    )

    assert result.status == "answered"
    assert result.answer_id
    assert not hasattr(result, "promotion_token")


@pytest.mark.anyio
async def test_known_answer_digest_is_filtered_even_when_host_changes_origin(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _owner(db_session)
    service = McpKnowledgeAnswerMarkerService()
    await service.record_answer(
        db_session,
        workspace=workspace,
        user=user,
        answer_id="answer-1",
        question="What was decided?",
        answer="The grounded answer.",
    )

    eligible, filtered_count = await service.filter_selected_content(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=[
            SelectedContent(
                "Conversation", "The grounded answer.", "assistant", "host_conversation"
            ),
            SelectedContent("User note", "Keep this user-provided context.", "user", "host_conversation"),
        ],
    )

    assert filtered_count == 1
    assert [value.content for value in eligible] == ["Keep this user-provided context."]


@pytest.mark.anyio
async def test_answer_id_and_explicit_knowledge_origin_are_rejected(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _owner(db_session)
    service = McpKnowledgeAnswerMarkerService()

    eligible, filtered_count = await service.filter_selected_content(
        db_session,
        workspace=workspace,
        user=user,
        selected_content=_answer_content("answer-2"),
    )

    assert eligible == []
    assert filtered_count == 1
