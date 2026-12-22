from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet

from ai_notes.core.security import TokenCipher
from ai_notes.db.models import User, Workspace
from ai_notes.integrations.generative_ai import GenerativeAiError
from ai_notes.services.add_to_notes import AddToNotesService
from ai_notes.services.assistant import AssistantIndexingError, AssistantReply, UpdateTargetContext
from ai_notes.services.mcp_add_sessions import (
    McpAddSessionService,
    McpSessionError,
    SelectedContent,
)
from ai_notes.services.retrieval import RetrievedChunk


class FakeSessions:
    def __init__(self, selected: tuple[SelectedContent, ...] | None = None) -> None:
        self.selected = selected or (
            SelectedContent("Host answer", "Exact selected data", "assistant", "host"),
        )

    async def read_content(self, *_: object, **__: object) -> tuple[SelectedContent, ...]:
        return self.selected


class FakeAssistant:
    def __init__(self) -> None:
        self.kwargs: dict[str, object] | None = None
        self.proposal_calls = 0
        self.submit_calls: list[dict[str, object]] = []
        self.named_create_calls: list[dict[str, object]] = []
        self.general_update_calls: list[dict[str, object]] = []
        self.preflight_calls: list[list[str]] = []
        self.stale_note_ids: set[str] = set()

    async def _ensure_update_inputs_current(self, *_: object, note_ids: list[str], **__: object) -> None:
        self.preflight_calls.append(note_ids)
        stale = [note_id for note_id in note_ids if note_id in self.stale_note_ids]
        if stale:
            raise AssistantIndexingError(f"{', '.join(stale)}.md is being refreshed. Wait and retry this request.")

    async def extract_update_context(self, *_: object, **kwargs: object) -> UpdateTargetContext:
        sources = kwargs["additional_sources"]
        return SimpleNamespace(
            item_contents=tuple(
                (source.ref, source.content, ())
                for source in sources  # type: ignore[union-attr]
            )
        )  # type: ignore[return-value]

    async def submit_note_updates(self, *_: object, **kwargs: object) -> list[AssistantReply]:
        self.proposal_calls += 1
        self.kwargs = kwargs
        self.submit_calls.append(kwargs)
        return [
            AssistantReply(
                "conversation", "run", "update_note", "proposal", None, (), "approval", {}
            )
        ]

    async def submit(self, *_: object, **kwargs: object) -> list[AssistantReply]:
        self.submit_calls.append(kwargs)
        return [
            AssistantReply(
                "conversation", "run", "create_note", "proposal", None, (), "approval", {}
            )
        ]

    async def submit_named_create(
        self, *_: object, **kwargs: object
    ) -> AssistantReply:
        self.named_create_calls.append(kwargs)
        return AssistantReply(
            "conversation", "run", "create_note", "proposal", None, (), "approval", {}
        )

    async def submit_general_update(
        self, *_: object, **kwargs: object
    ) -> list[AssistantReply]:
        self.general_update_calls.append(kwargs)
        return await self.submit_note_updates(**kwargs)


class NoteListing:
    def __init__(self, notes: list[SimpleNamespace]) -> None:
        self.notes = notes
        self.calls: list[dict[str, object]] = []

    async def list_notes(self, *_: object, **kwargs: object) -> list[SimpleNamespace]:
        self.calls.append(kwargs)
        return self.notes

    async def get_note(self, *_: object, note_id: str, **__: object) -> SimpleNamespace:
        return next(note for note in self.notes if note.id == note_id)


class WorkspaceRetrieval:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.chunks = chunks
        self.calls: list[dict[str, object]] = []
        self.encoded: list[str] = []

    def encode_query(self, text: str) -> tuple[float, ...]:
        self.encoded.append(text)
        return (1.0, 0.0) if "mapped" in text.casefold() else (0.0, 1.0)

    async def retrieve_workspace(self, *_: object, **kwargs: object) -> list[RetrievedChunk]:
        self.calls.append(kwargs)
        return self.chunks


class ExtractingFakeAssistant(FakeAssistant):
    def __init__(
        self,
        notes: list[SimpleNamespace],
        *,
        destination_note_name: str | None = None,
        item_destinations: dict[str, tuple[str, ...]] | None = None,
        extracted_contents: dict[str, str] | None = None,
        workspace_chunks: list[RetrievedChunk] | None = None,
        routing_assignments: dict[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.workspace_service = NoteListing(notes)
        self.extraction_calls: list[dict[str, object]] = []
        self.destination_note_name = destination_note_name
        self.item_destinations = item_destinations or {}
        self.extracted_contents = extracted_contents or {}
        self.retrieval_service = WorkspaceRetrieval(workspace_chunks or [])
        self.routing_assignments = routing_assignments or {}
        self.routing_calls: list[dict[str, object]] = []

    async def extract_update_context(self, *_: object, **kwargs: object) -> UpdateTargetContext:
        self.extraction_calls.append(kwargs)
        sources = kwargs["additional_sources"]
        return SimpleNamespace(
            item_contents=tuple(
                (
                    source.ref,
                    self.extracted_contents.get(
                        source.ref, f"Extracted update for {source.name}"
                    ),
                    self.item_destinations.get(
                        source.ref,
                        (self.destination_note_name,) if self.destination_note_name else (),
                    ),
                )
                for source in sources  # type: ignore[union-attr]
            ),
        )  # type: ignore[return-value]

    async def route_unmapped_update_chunks(
        self, *_: object, **kwargs: object
    ) -> dict[str, str]:
        self.routing_calls.append(kwargs)
        chunks = kwargs["chunks"]
        return {
            chunk_ref: self.routing_assignments.get(chunk_ref, "General")
            for chunk_ref, _ in chunks  # type: ignore[union-attr]
        }


@pytest.mark.anyio
@pytest.mark.parametrize(
    "item_contents",
    [
        (("unknown-ref", "Cleaned", ()), ("host-session-session-1-2", "Cleaned", ())),
        (("host-session-session-1-1", "Cleaned", ()), ("unknown-ref", "Cleaned", ())),
    ],
)
async def test_add_to_notes_rejects_extraction_with_unknown_or_missing_refs(
    item_contents: tuple[tuple[str, str, tuple[str, ...]], ...],
) -> None:
    class MismatchedExtractionAssistant(FakeAssistant):
        async def extract_update_context(self, *_: object, **__: object) -> UpdateTargetContext:
            return SimpleNamespace(item_contents=item_contents)  # type: ignore[return-value]

    service = AddToNotesService(
        sessions=FakeSessions(
            (
                SelectedContent("First", "First source", "user", "host"),
                SelectedContent("Second", "Second source", "assistant", "host"),
            )
        ),  # type: ignore[arg-type]
        assistant=MismatchedExtractionAssistant(),  # type: ignore[arg-type]
    )

    with pytest.raises(GenerativeAiError, match="mismatched item references"):
        await service.propose(
            None,  # type: ignore[arg-type]
            workspace=Workspace(id="workspace", name="Workspace"),
            user=User(id="user", google_subject="subject", email="owner@example.test"),
            session_id="session-1",
            instruction="Apply the instruction.",
        )


@pytest.mark.anyio
async def test_item_destinations_route_only_assigned_sources_and_extracted_blocks() -> None:
    selected = (
        SelectedContent("Item A", "Source A", "user", "host"),
        SelectedContent("Item B", "Source B", "user", "host"),
        SelectedContent("Item C", "Source C", "user", "host"),
    )
    assistant = ExtractingFakeAssistant(
        [
            SimpleNamespace(id="note-a", name="Note A"),
            SimpleNamespace(id="note-b", name="Note B"),
        ],
        item_destinations={
            "host-session-session-1-1": ("Note A",),
            "host-session-session-1-2": ("Note B",),
            "host-session-session-1-3": ("Note A", "Note B"),
        },
    )
    service = AddToNotesService(
        sessions=FakeSessions(selected),  # type: ignore[arg-type]
        assistant=assistant,  # type: ignore[arg-type]
    )
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")

    result = await service.propose(
        None,  # type: ignore[arg-type]
        workspace=workspace,
        user=user,
        session_id="session-1",
        instruction="Route each item to the named notes.",
    )

    assert result.proposals
    calls = assistant.submit_calls
    assert [call["note_ids"] for call in calls] == [["note-a"], ["note-b"]]
    sources_by_note = {
        tuple(call["note_ids"]): call["additional_sources"] for call in calls
    }
    assert [source.ref for source in sources_by_note[("note-a",)]] == [
        "host-session-session-1-1",
        "host-session-session-1-3",
    ]
    assert [source.ref for source in sources_by_note[("note-b",)]] == [
        "host-session-session-1-2",
        "host-session-session-1-3",
    ]
    prompts = {tuple(call["note_ids"]): call["prompt"] for call in calls}
    assert "EXTRACTED UPDATE CONTENT (host-session-session-1-1):" in prompts[("note-a",)]
    assert "EXTRACTED UPDATE CONTENT (host-session-session-1-3):" in prompts[("note-a",)]
    assert "EXTRACTED UPDATE CONTENT (host-session-session-1-2):" not in prompts[("note-a",)]
    assert "EXTRACTED UPDATE CONTENT (host-session-session-1-2):" in prompts[("note-b",)]
    assert "EXTRACTED UPDATE CONTENT (host-session-session-1-3):" in prompts[("note-b",)]
    assert "EXTRACTED UPDATE CONTENT (host-session-session-1-1):" not in prompts[("note-b",)]


@pytest.mark.anyio
async def test_item_destinations_resolve_existing_create_missing_and_keep_unnamed_in_general() -> None:
    selected = (
        SelectedContent("Existing item", "Existing evidence", "user", "host"),
        SelectedContent("New item", "New evidence", "user", "host"),
        SelectedContent("Unassigned item", "General evidence", "user", "host"),
    )
    assistant = ExtractingFakeAssistant(
        [SimpleNamespace(id="existing-id", name="Existing Note")],
        item_destinations={
            "host-session-session-1-1": ("Existing Note",),
            "host-session-session-1-2": ("New Note",),
        },
    )
    service = AddToNotesService(
        sessions=FakeSessions(selected),  # type: ignore[arg-type]
        assistant=assistant,  # type: ignore[arg-type]
    )
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")

    result = await service.propose(
        None,  # type: ignore[arg-type]
        workspace=workspace,
        user=user,
        session_id="session-1",
        instruction="Update Existing Note and create New Note; put anything else in General.",
    )

    assert result.proposals
    assert assistant.submit_calls[0]["note_ids"] == ["existing-id"]
    assert len(assistant.named_create_calls) == 1
    create_call = assistant.named_create_calls[0]
    assert create_call["name"] == "New Note"
    assert [source.ref for source in create_call["additional_sources"]] == [
        "host-session-session-1-2"
    ]
    assert "EXTRACTED UPDATE CONTENT (host-session-session-1-2):" in create_call["prompt"]
    assert "EXTRACTED UPDATE CONTENT (host-session-session-1-1):" not in create_call["prompt"]
    assert len(assistant.general_update_calls) == 1
    general_call = assistant.general_update_calls[0]
    assert assistant.submit_calls[1] == general_call
    assert [source.ref for source in general_call["additional_sources"]] == [
        "host-session-session-1-3"
    ]
    assert general_call["additional_sources"][0].content == "Extracted update for Unassigned item"


@pytest.mark.anyio
async def test_add_to_notes_preflights_all_named_existing_targets_before_any_proposal() -> None:
    assistant = ExtractingFakeAssistant(
        [SimpleNamespace(id="first", name="First"), SimpleNamespace(id="stale", name="Stale")],
        item_destinations={
            "host-session-session-1-1": ("First",),
            "host-session-session-1-2": ("Stale",),
        },
    )
    assistant.stale_note_ids.add("stale")
    service = AddToNotesService(
        sessions=FakeSessions((
            SelectedContent("First item", "First evidence", "user", "host"),
            SelectedContent("Second item", "Second evidence", "user", "host"),
        )),  # type: ignore[arg-type]
        assistant=assistant,  # type: ignore[arg-type]
    )

    with pytest.raises(AssistantIndexingError, match="stale.md is being refreshed"):
        await service.propose(
            None,  # type: ignore[arg-type]
            workspace=Workspace(id="workspace", name="Workspace"),
            user=User(id="user", google_subject="subject", email="owner@example.test"),
            session_id="session-1",
            instruction="Route items to their notes.",
        )

    assert assistant.preflight_calls == [["first", "stale"]]
    assert assistant.proposal_calls == 0
    assert assistant.submit_calls == []


@pytest.mark.anyio
async def test_add_to_notes_explicit_stale_target_stops_before_extraction_or_proposal() -> None:
    assistant = ExtractingFakeAssistant([SimpleNamespace(id="stale", name="Stale")])
    assistant.stale_note_ids.add("stale")
    service = AddToNotesService(
        sessions=FakeSessions(),  # type: ignore[arg-type]
        assistant=assistant,  # type: ignore[arg-type]
    )

    with pytest.raises(AssistantIndexingError, match="stale.md is being refreshed"):
        await service.propose(
            None,  # type: ignore[arg-type]
            workspace=Workspace(id="workspace", name="Workspace"),
            user=User(id="user", google_subject="subject", email="owner@example.test"),
            session_id="session-1",
            instruction="Update the target.",
            target_note_ids=["stale"],
        )

    assert assistant.preflight_calls == [["stale"]]
    assert assistant.extraction_calls == []
    assert assistant.proposal_calls == 0


@pytest.mark.anyio
async def test_ambiguous_item_destination_fails_before_any_proposal() -> None:
    assistant = ExtractingFakeAssistant(
        [
            SimpleNamespace(id="note-1", name="Duplicate"),
            SimpleNamespace(id="note-2", name="Duplicate"),
        ],
        item_destinations={"host-session-session-1-1": ("Duplicate",)},
    )
    service = AddToNotesService(
        sessions=FakeSessions(),  # type: ignore[arg-type]
        assistant=assistant,  # type: ignore[arg-type]
    )
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")

    with pytest.raises(ValueError, match="add_to_notes_target_ambiguous"):
        await service.propose(
            None,  # type: ignore[arg-type]
            workspace=workspace,
            user=user,
            session_id="session-1",
            instruction="Update Duplicate.",
        )

    assert assistant.submit_calls == []
    assert assistant.named_create_calls == []
    assert assistant.general_update_calls == []


@pytest.mark.anyio
async def test_explicit_target_ids_apply_to_all_items_and_reject_name_assignments() -> None:
    selected = (
        SelectedContent("Item A", "Source A", "user", "host"),
        SelectedContent("Item B", "Source B", "user", "host"),
    )
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")

    explicit_assistant = ExtractingFakeAssistant([])
    explicit_service = AddToNotesService(
        sessions=FakeSessions(selected),  # type: ignore[arg-type]
        assistant=explicit_assistant,  # type: ignore[arg-type]
    )
    await explicit_service.propose(
        None,  # type: ignore[arg-type]
        workspace=workspace,
        user=user,
        session_id="session-1",
        instruction="Update the selected destinations.",
        target_note_ids=["note-a", "note-b"],
    )
    assert len(explicit_assistant.submit_calls) == 1
    assert explicit_assistant.submit_calls[0]["note_ids"] == ["note-a", "note-b"]
    assert [source.ref for source in explicit_assistant.submit_calls[0]["additional_sources"]] == [
        "host-session-session-1-1",
        "host-session-session-1-2",
    ]
    assert explicit_assistant.retrieval_service.calls == []

    conflicting_assistant = ExtractingFakeAssistant(
        [], item_destinations={"host-session-session-1-1": ("Other Note",)}
    )
    conflicting_service = AddToNotesService(
        sessions=FakeSessions(selected),  # type: ignore[arg-type]
        assistant=conflicting_assistant,  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match=r"add_to_notes_.*_conflict"):
        await conflicting_service.propose(
            None,  # type: ignore[arg-type]
            workspace=workspace,
            user=user,
            session_id="session-1",
            instruction="Update the selected destinations.",
            target_note_ids=["note-a"],
        )
    assert conflicting_assistant.submit_calls == []


@pytest.mark.anyio
async def test_add_to_notes_uses_cleaned_content_as_evidence_and_never_executes() -> None:
    assistant = ExtractingFakeAssistant(
        [], extracted_contents={"host-session-session-1-1": "Cleaned update only."}
    )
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
    assert assistant.kwargs["defer_conversation_persistence"] is True
    sources = assistant.kwargs["additional_sources"]
    assert sources[0].content == "Cleaned update only."  # type: ignore[index]
    assert sources[0].source_type == "host_selected_content"  # type: ignore[index]
    assert "Exact selected data" not in sources[0].content  # type: ignore[index]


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


@pytest.mark.anyio
async def test_add_to_notes_preserves_each_selected_item_and_only_proposes_updates() -> None:
    selected = (
        SelectedContent(
            "Architecture Q&A",
            "Stored answer text",
            "assistant",
            "host",
            question="Which database did we choose?",
            answer="PostgreSQL",
        ),
        SelectedContent(
            "Meeting excerpt",
            "Launch is planned for Friday.",
            "user",
            "host",
        ),
    )
    assistant = ExtractingFakeAssistant(
        [],
        extracted_contents={
            "host-session-session-1-1": "Cleaned PostgreSQL decision.",
            "host-session-session-1-2": "Cleaned Friday launch date.",
        },
    )
    service = AddToNotesService(
        sessions=FakeSessions(selected),  # type: ignore[arg-type]
        assistant=assistant,  # type: ignore[arg-type]
    )
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")

    result = await service.propose(
        None,  # type: ignore[arg-type]
        workspace=workspace,
        user=user,
        session_id="session-1",
        instruction="Add these decisions to the architecture note.",
        target_note_ids=["note-1"],
    )

    assert result.proposals
    assert assistant.proposal_calls == 1
    assert assistant.kwargs is not None
    assert assistant.kwargs["prompt"].startswith(
        "Add these decisions to the architecture note."
    )
    sources = assistant.kwargs["additional_sources"]
    assert [source.ref for source in sources] == [  # type: ignore[union-attr]
        "host-session-session-1-1",
        "host-session-session-1-2",
    ]
    assert [source.name for source in sources] == [  # type: ignore[union-attr]
        "Architecture Q&A",
        "Meeting excerpt",
    ]
    assert [source.content for source in sources] == [  # type: ignore[union-attr]
        "Cleaned PostgreSQL decision.",
        "Cleaned Friday launch date.",
    ]
    assert "Stored answer text" not in str(sources)
    assert "Launch is planned for Friday." not in str(sources)
    assert all(source.source_type == "host_selected_content" for source in sources)  # type: ignore[union-attr]


def test_selected_content_requires_origin_and_balanced_question_answer() -> None:
    with pytest.raises(McpSessionError, match="question_answer_must_be_provided_together"):
        McpAddSessionService._validate(  # type: ignore[arg-type]
            [SelectedContent("label", "content", "user", "host", question="q")]
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "instruction",
    [
        'Update the "Architecture Plan" note.',
        "update the architecture plan note.",
    ],
)
async def test_explicit_note_name_matches_permission_filtered_note_exactly_and_case_insensitively(
    instruction: str,
) -> None:
    visible_note = SimpleNamespace(id="visible-note", name="Architecture Plan")
    assistant = ExtractingFakeAssistant(
        [visible_note], destination_note_name="Architecture Plan"
    )
    service = AddToNotesService(
        sessions=FakeSessions(),  # type: ignore[arg-type]
        assistant=assistant,  # type: ignore[arg-type]
    )
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")

    await service.propose(
        None,  # type: ignore[arg-type]
        workspace=workspace,
        user=user,
        session_id="session-1",
        instruction=instruction,
    )

    assert assistant.workspace_service.calls == [{"user": user, "workspace": workspace}]
    assert assistant.kwargs is not None
    assert assistant.kwargs["note_ids"] == ["visible-note"]
    assert assistant.kwargs["prompt"].startswith(instruction)


@pytest.mark.anyio
async def test_existing_destination_name_must_resolve_unambiguously() -> None:
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")
    cases = [
        (
            [
                SimpleNamespace(id="note-1", name="Architecture Plan"),
                SimpleNamespace(id="note-2", name="Architecture Plan"),
            ],
            "Update the requested note.",
            "Architecture Plan",
            "ambiguous",
        ),
    ]

    for notes, instruction, destination_name, error_code in cases:
        assistant = ExtractingFakeAssistant(notes, destination_note_name=destination_name)
        service = AddToNotesService(
            sessions=FakeSessions(),  # type: ignore[arg-type]
            assistant=assistant,  # type: ignore[arg-type]
        )
        with pytest.raises(ValueError, match=f"add_to_notes_target_{error_code}"):
            await service.propose(
                None,  # type: ignore[arg-type]
                workspace=workspace,
                user=user,
                session_id="session-1",
                instruction=instruction,
            )
        assert assistant.proposal_calls == 0


@pytest.mark.anyio
async def test_missing_destination_name_routes_to_named_create_proposal() -> None:
    assistant = ExtractingFakeAssistant([], destination_note_name="Research Notes")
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
        instruction="Create a note named Research Notes and add this information.",
    )

    assert result.proposals
    assert len(assistant.named_create_calls) == 1
    assert assistant.named_create_calls[0]["name"] == "Research Notes"
    assert "Research Notes" in str(assistant.named_create_calls[0]["prompt"])
    assert assistant.proposal_calls == 0


@pytest.mark.anyio
async def test_explicit_target_ids_reject_conflicting_extracted_destination() -> None:
    assistant = ExtractingFakeAssistant(
        [SimpleNamespace(id="existing-id", name="Existing Note")],
        destination_note_name="Other Note",
    )
    service = AddToNotesService(
        sessions=FakeSessions(),  # type: ignore[arg-type]
        assistant=assistant,  # type: ignore[arg-type]
    )
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")

    with pytest.raises(ValueError, match=r"add_to_notes_.*_conflict"):
        await service.propose(
            None,  # type: ignore[arg-type]
            workspace=workspace,
            user=user,
            session_id="session-1",
            instruction="Update the selected note.",
            target_note_ids=["authoritative-id"],
        )

    assert assistant.proposal_calls == 0
    assert assistant.submit_calls == []
    assert assistant.named_create_calls == []


@pytest.mark.anyio
async def test_unnamed_cleaned_content_maps_workspace_note_and_routes_unmapped_to_general() -> None:
    note = SimpleNamespace(id="workspace-note", name="Roadmap")
    candidate = RetrievedChunk(
        chunk_id="indexed-roadmap-section",
        note_id="workspace-note",
        attachment_id=None,
        source_type="note",
        drive_file_id="drive-roadmap",
        name="Roadmap.md",
        revision_id="revision-1",
        text="clean mapped product milestone",
        section_path=("Milestones",),
        line_start=1,
        line_end=1,
        embedding=(1.0, 0.0),
    )
    selected = (SelectedContent("Host item", "RAW SELECTED TEXT", "user", "host"),)
    assistant = ExtractingFakeAssistant(
        [note],
        extracted_contents={
            "host-session-session-1-1": (
                "clean mapped product milestone\n\n"
                "cleaned unmatched budget detail"
            )
        },
        workspace_chunks=[candidate],
    )
    service = AddToNotesService(
        sessions=FakeSessions(selected),  # type: ignore[arg-type]
        assistant=assistant,  # type: ignore[arg-type]
    )
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")

    await service.propose(
        None,  # type: ignore[arg-type]
        workspace=workspace,
        user=user,
        session_id="session-1",
        instruction="Add this to the most relevant place.",
    )

    retrieval = assistant.retrieval_service
    assert len(retrieval.calls) == 2
    assert all(call["workspace_id"] == workspace.id for call in retrieval.calls)
    assert all(call["viewer_user_id"] == user.id for call in retrieval.calls)
    assert all(call["note_only"] is True for call in retrieval.calls)
    assert [call["prompt"] for call in retrieval.calls] == [
        "clean mapped product milestone",
        "cleaned unmatched budget detail",
    ]
    assert retrieval.encoded == [
        "clean mapped product milestone",
        "cleaned unmatched budget detail",
    ]
    mapped_calls = [call for call in assistant.submit_calls if "note_ids" in call]
    assert [call["note_ids"] for call in mapped_calls] == [["workspace-note"]]
    assert assistant.routing_calls[0]["allowed_notes"] == [("workspace-note", "Roadmap")]
    assert assistant.routing_calls[0]["chunks"] == [
        ("host-session-session-1-1-clean-part-2", "cleaned unmatched budget detail")
    ]
    assert len(assistant.general_update_calls) == 1
    assert assistant.general_update_calls[0]["additional_sources"][0].content == (
        "cleaned unmatched budget detail"
    )
    assert mapped_calls[0]["additional_sources"][0].content == (
        "clean mapped product milestone"
    )
    assert "RAW SELECTED TEXT" not in str(assistant.submit_calls)


@pytest.mark.anyio
async def test_extracted_content_is_added_as_distinct_item_scoped_blocks() -> None:
    selected = (
        SelectedContent("First item", "First source", "user", "host"),
        SelectedContent("Second item", "Second source", "assistant", "host"),
    )
    assistant = ExtractingFakeAssistant([SimpleNamespace(id="note-1", name="Roadmap")])
    service = AddToNotesService(
        sessions=FakeSessions(selected),  # type: ignore[arg-type]
        assistant=assistant,  # type: ignore[arg-type]
    )
    user = User(id="user", google_subject="subject", email="owner@example.test")
    workspace = Workspace(id="workspace", name="Workspace")
    instruction = "Apply the roadmap instruction to each selected item."

    await service.propose(
        None,  # type: ignore[arg-type]
        workspace=workspace,
        user=user,
        session_id="session-1",
        instruction=instruction,
        target_note_ids=["note-1"],
    )

    assert len(assistant.extraction_calls) == 1
    assert assistant.extraction_calls[0]["prompt"] == instruction
    assert assistant.kwargs is not None
    proposal_prompt = assistant.kwargs["prompt"]
    assert proposal_prompt.startswith(instruction)
    assert (
        "EXTRACTED UPDATE CONTENT (host-session-session-1-1):\n"
        "Extracted update for First item"
    ) in proposal_prompt
    assert (
        "EXTRACTED UPDATE CONTENT (host-session-session-1-2):\n"
        "Extracted update for Second item"
    ) in proposal_prompt
