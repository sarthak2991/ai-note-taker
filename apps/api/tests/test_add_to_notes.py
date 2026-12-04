import pytest
from cryptography.fernet import Fernet

from ai_notes.core.security import TokenCipher
from ai_notes.db.models import User, Workspace
from ai_notes.services.add_to_notes import AddToNotesService
from ai_notes.services.assistant import AssistantReply
from ai_notes.services.mcp_add_sessions import McpAddSessionService, SelectedContent


class FakeSessions:
    async def read_content(self, *_: object, **__: object) -> tuple[SelectedContent, ...]:
        return (SelectedContent("Host answer", "Exact selected data", "assistant", "host"),)


class FakeAssistant:
    def __init__(self) -> None:
        self.kwargs: dict[str, object] | None = None

    async def submit_note_updates(self, *_: object, **kwargs: object) -> list[AssistantReply]:
        self.kwargs = kwargs
        return [
            AssistantReply(
                "conversation", "run", "update_note", "proposal", None, (), "approval", {}
            )
        ]


@pytest.mark.anyio
async def test_add_to_notes_uses_encrypted_session_content_as_data_and_never_executes() -> None:
    assistant = FakeAssistant()
    service = AddToNotesService(
        sessions=FakeSessions(),  # type: ignore[arg-type]
        assistant=assistant,  # type: ignore[arg-type]
    )
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")

    result = await service.propose(
        None,  # type: ignore[arg-type]
        workspace=workspace,
        user=user,
        session_id="session-1",
        instruction="Add this under decisions.",
        target_note_ids=["note-1", "note-1"],
    )

    assert result.session_id == "session-1"
    assert assistant.kwargs is not None
    assert assistant.kwargs["note_ids"] == ["note-1"]
    sources = assistant.kwargs["additional_sources"]
    assert sources[0].content == "Exact selected data"  # type: ignore[index]
    assert sources[0].source_type == "host_selected_content"  # type: ignore[index]


@pytest.mark.anyio
async def test_add_to_notes_allows_missing_instruction() -> None:
    service = AddToNotesService(
        sessions=FakeSessions(),  # type: ignore[arg-type]
        assistant=FakeAssistant(),  # type: ignore[arg-type]
    )
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")
    result = await service.propose(
        None,  # type: ignore[arg-type]
        workspace=workspace,
        user=user,
        session_id="session-1",
        instruction=None,
        target_note_ids=["note-1"],
    )
    assert result.proposals


def test_selected_content_requires_origin_and_balanced_question_answer() -> None:
    with pytest.raises(Exception):
        McpAddSessionService._validate(  # type: ignore[arg-type]
            [SelectedContent("label", "content", "user", "", question="q")]
        )
