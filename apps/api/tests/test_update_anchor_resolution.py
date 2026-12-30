"""Regression coverage for deterministic update patch binding."""

from datetime import datetime
from types import SimpleNamespace

import pytest

from ai_notes.integrations.generative_ai import GeneratedProposal, GroundingSource, SectionPatch
from ai_notes.services.assistant_routes import AssistantRoute
from ai_notes.services.assistant import (
    AssistantConflictError,
    AssistantService,
    NoWorkspaceEvidenceError,
)
from ai_notes.services.retrieval import RetrievedChunk
from ai_notes.services.workspace import NoteView


def apply(content: str, *patches: SectionPatch) -> str:
    return AssistantService._apply_section_patches(content, tuple(patches))


def test_heading_path_patch_targets_the_unique_nested_heading() -> None:
    source = (
        "# Project\n## Status\nDraft.\n## Timeline\nFriday.\n"
        "\n# Archive\n## Status\nOld.\n"
    )

    updated = apply(
        source,
        SectionPatch("Project > Status", "replace", "Approved."),
    )

    assert updated == (
        "# Project\n## Status\nApproved.\n## Timeline\nFriday.\n"
        "\n# Archive\n## Status\nOld.\n"
    )


def test_backend_resolves_full_raw_canonical_section_for_provider_context() -> None:
    source = (
        "# Project\n## Status\nOwner: Dev\nStatus: Pending\nNext: review\n"
        "## Timeline\nFriday.\n"
    )

    section = AssistantService._canonical_update_section(source, ("Project", "Status"))

    assert section == "## Status\nOwner: Dev\nStatus: Pending\nNext: review\n"


def test_actual_neetcode_heading_path_resolves_in_multiline_markdown() -> None:
    section_path = (
        "NeetCode 150 — Practice Sheet(testing)",
        "Arrays & Hashing",
        "1. [Contains Duplicate](https://leetcode.com/problems/contains-duplicate/)",
    )
    raw_markdown = (
        "# NeetCode 150 — Practice Sheet(testing)\n\n"
        "## Arrays & Hashing\n\n"
        "### 1. [Contains Duplicate](https://leetcode.com/problems/contains-duplicate/)\n"
        "Status: Complete\n\n"
        "### 2. [Valid Anagram](https://leetcode.com/problems/valid-anagram/)\n"
        "Status: In progress\n"
    )

    matches = AssistantService._markdown_section_matches(raw_markdown, section_path)
    section = AssistantService._canonical_update_section(raw_markdown, section_path)

    assert len(matches) == 1
    assert section == (
        "### 1. [Contains Duplicate](https://leetcode.com/problems/contains-duplicate/)\n"
        "Status: Complete\n\n"
    )
    assert "Status: Complete" in section


def test_invalid_or_ambiguous_heading_path_is_not_an_editable_section() -> None:
    assert AssistantService._canonical_update_section(
        "# Project\n## Status\nPending.\n", ("Project", "Missing")
    ) is None
    assert AssistantService._canonical_update_section(
        "# Project\n## Status\nOne.\n## Status\nTwo.\n", ("Project", "Status")
    ) is None


def test_generated_patch_must_target_a_provider_visible_canonical_section() -> None:
    proposal = GeneratedProposal(
        operation="update_note",
        target_id="note-1",
        name=None,
        content=None,
        tag_ids=(),
        preview="Update the timeline.",
        reason="The document provides a new date.",
        source_refs=("source-1",),
        patches=(SectionPatch("Project > Timeline", "replace", "Monday."),),
    )
    sources = [
        GroundingSource(
            ref="source-1",
            note_id="note-1",
            drive_file_id="drive-note-1",
            name="Plan.md",
            revision_id="revision-1",
            content="## Status\nPending.\n",
            section_path=("Project", "Status"),
        )
    ]

    with pytest.raises(AssistantConflictError):
        AssistantService._validate_update_patch_targets(
            proposal=proposal,
            sources=sources,
            raw_content="# Project\n## Status\nPending.\n## Timeline\nFriday.\n",
        )


def test_flat_anchor_must_be_unique_and_cited_in_a_flat_target_source() -> None:
    proposal = GeneratedProposal(
        operation="update_note",
        target_id="note-1",
        name=None,
        content=None,
        tag_ids=(),
        preview="Update the status.",
        reason="The flat note contains the current status.",
        source_refs=("source-1",),
        patches=(
            SectionPatch(
                "Status",
                "replace",
                "Status: Approved",
                source_refs=("source-1",),
                text_anchor="Owner: Dev\nStatus: Pending",
            ),
        ),
    )
    source = GroundingSource(
        ref="source-1",
        note_id="note-1",
        drive_file_id="drive-note-1",
        name="Flat.txt",
        revision_id="revision-1",
        content="SOURCE NOTE CHUNK\nsection content:\nStatus: Pending",
    )

    with pytest.raises(AssistantConflictError, match="cited flat note source"):
        AssistantService._validate_update_patch_targets(
            proposal=proposal,
            sources=[source],
            raw_content="Owner: Dev\nStatus: Pending\n",
        )


@pytest.mark.parametrize(
    ("operation", "patch_content", "expected"),
    [
        ("add", "Next step.", "# Status\nDraft.\nNext step.\n"),
        ("replace", "Approved.", "# Status\nApproved.\n"),
        ("remove", "", ""),
    ],
)
def test_unique_heading_supports_add_replace_and_remove(
    operation: str, patch_content: str, expected: str
) -> None:
    assert apply("# Status\nDraft.\n", SectionPatch("Status", operation, patch_content)) == expected


def test_replace_does_not_duplicate_matching_heading_in_patch_content() -> None:
    assert apply(
        "# Plan\n## Status\nDraft.\n",
        SectionPatch("Plan > Status", "replace", "## Status\nApproved."),
    ) == "# Plan\n## Status\nApproved.\n"


def test_add_to_duplicated_heading_path_is_rejected_as_ambiguous() -> None:
    source = "# Project\n## Status\nFirst.\n\n# Archive\n## Status\nSecond.\n"

    with pytest.raises(AssistantConflictError):
        apply(source, SectionPatch("Status", "add", "More detail."))


@pytest.mark.parametrize(
    ("operation", "replacement", "expected"),
    [
        ("add", "\nNext: review", "Before\nStatus: Pending\nNext: review\nAfter\n"),
        ("remove", "", "Before\n\nAfter\n"),
    ],
)
def test_flat_text_anchor_add_and_remove_preserve_unselected_bytes(
    operation: str, replacement: str, expected: str
) -> None:
    source = "Before\nStatus: Pending\nAfter\n"

    assert (
        apply(
            source,
            SectionPatch("", operation, replacement, text_anchor="Status: Pending"),
        )
        == expected
    )


def test_flat_text_anchor_selects_one_repeated_status_line_by_neighbor_context() -> None:
    source = (
        "Project Alpha\nOwner: Asha\nStatus: Pending\nNext: review budget\n\n"
        "Project Beta\nOwner: Dev\nStatus: Pending\nNext: request access\n"
    )
    target = "Owner: Dev\nStatus: Pending\nNext: request access"

    updated = apply(
        source,
        SectionPatch(
            "",
            "replace",
            "Owner: Dev\nStatus: Approved\nNext: request access",
            text_anchor=target,
        ),
    )

    assert updated == (
        "Project Alpha\nOwner: Asha\nStatus: Pending\nNext: review budget\n\n"
        "Project Beta\nOwner: Dev\nStatus: Approved\nNext: request access\n"
    )


@pytest.mark.parametrize(
    "source, patch",
    [
        ("# Status\nPending.\n", SectionPatch("Missing", "replace", "Done.")),
        (
            "# Status\nFirst.\n\n# Status\nSecond.\n",
            SectionPatch("Status", "replace", "Done."),
        ),
        (
            "Status: Pending\nStatus: Pending\n",
            SectionPatch("", "replace", "Status: Done", text_anchor="Status: Pending"),
        ),
    ],
)
def test_missing_or_nonunique_patch_target_is_rejected(
    source: str, patch: SectionPatch
) -> None:
    with pytest.raises(AssistantConflictError):
        apply(source, patch)


def test_two_patches_that_overlap_are_rejected_atomically() -> None:
    source = "Project Alpha\nOwner: Dev\nStatus: Pending\nNext: review\n"
    patches = (
        SectionPatch("", "replace", "Approved.", text_anchor="Status: Pending"),
        SectionPatch("", "remove", "", text_anchor="Owner: Dev\nStatus: Pending"),
    )

    with pytest.raises(AssistantConflictError):
        apply(source, *patches)


def test_removing_parent_and_adding_its_child_is_rejected() -> None:
    source = "# Parent\nExisting.\n"
    patches = (
        SectionPatch("Parent", "remove", ""),
        SectionPatch("Parent > Child", "add", "Added."),
    )

    with pytest.raises(AssistantConflictError):
        apply(source, *patches)


def test_stale_approval_revalidation_rejects_changed_text_anchor() -> None:
    proposal = GeneratedProposal(
        operation="update_note",
        target_id="note-1",
        name=None,
        content=None,
        tag_ids=(),
        preview="Update the status.",
        reason="The source says the status changed.",
        source_refs=("source-1",),
        patches=(
            SectionPatch("", "replace", "Status: Approved", text_anchor="Status: Pending"),
        ),
    )

    with pytest.raises(AssistantConflictError):
        AssistantService._validate_stale_section_patch_proposal(
            proposal=proposal,
            stored_proposal={"before": {"content": "Status: Pending\n"}},
            current_content="Status: In review\n",
        )


@pytest.mark.anyio
async def test_update_sources_keep_raw_section_and_distinct_flat_chunks() -> None:
    raw_content = (
        "# Project\n## Status\nOwner: Dev\nStatus: Pending\nNext: review\n"
        "## Timeline\nFriday.\n"
    )
    chunks = [
        RetrievedChunk(
            chunk_id="valid-status",
            note_id="note-1",
            attachment_id=None,
            source_type="note",
            drive_file_id="drive-note-1",
            name="Plan.md",
            revision_id="revision-1",
            text="Status: Pending",
            section_path=("Project", "Status"),
            line_start=2,
            line_end=5,
        ),
        RetrievedChunk(
            chunk_id="invalid-heading",
            note_id="note-1",
            attachment_id=None,
            source_type="note",
            drive_file_id="drive-note-1",
            name="Plan.md",
            revision_id="revision-1",
            text="This excerpt is not an editable section.",
            section_path=("Project", "Missing"),
            line_start=8,
            line_end=9,
        ),
        *(
            RetrievedChunk(
                chunk_id=chunk_id,
                note_id="note-1",
                attachment_id=None,
                source_type="note",
                drive_file_id="drive-note-1",
                name="Flat.txt",
                revision_id="revision-1",
                text=text,
                section_path=(),
                line_start=line_start,
                line_end=line_end,
            )
            for chunk_id, text, line_start, line_end in (
                ("flat-a", "Owner: Asha\nStatus: Pending", 1, 2),
                ("flat-b", "Owner: Dev\nStatus: Pending", 4, 5),
            )
        ),
    ]

    class WorkspaceStub:
        async def get_note_update_grounding(self, *_: object, **__: object) -> NoteView:
            return NoteView(
                id="note-1",
                drive_file_id="drive-note-1",
                name="Plan.md",
                mime_type="text/markdown",
                parent_ids=(),
                trashed=False,
                modified_at=datetime(2026, 1, 1),
                revision_id="revision-1",
                content=raw_content,
                extraction_status="indexed",
            )

    class RetrievalStub:
        async def retrieve(
            self,
            *_: object,
            revisions_by_note_id: dict[str, str],
            **__: object,
        ) -> list[RetrievedChunk]:
            return chunks if revisions_by_note_id else []

    service = AssistantService(
        workspace_service=WorkspaceStub(),  # type: ignore[arg-type]
        provider=SimpleNamespace(provider_name="test"),  # type: ignore[arg-type]
        retrieval_service=RetrievalStub(),  # type: ignore[arg-type]
    )
    sources = await service._sources(
        SimpleNamespace(),  # type: ignore[arg-type]
        user=SimpleNamespace(id="user-1", email="person@example.com"),  # type: ignore[arg-type]
        workspace=SimpleNamespace(id="workspace-1"),  # type: ignore[arg-type]
        note_ids=["note-1"],
        attachment_ids=[],
        prompt="update these sections",
        grounding_scope="selected",
        route=AssistantRoute.UPDATE_NOTE,
        target_note_ids={"note-1"},
    )

    assert len(sources) == 4
    structural = next(source for source in sources if source.section_path)
    assert structural.section_path == ("Project", "Status")
    assert "Owner: Dev\nStatus: Pending\nNext: review" in structural.content
    stale_source = next(
        source for source in sources if "This excerpt is not an editable section." in source.content
    )
    assert stale_source.section_path == ()
    flat_sources = [source for source in sources if not source.section_path]
    assert len(flat_sources) == 3
    flat_content = {
        source.content.split("section content:\n", 1)[-1].split("\n\n", 1)[0]
        for source in flat_sources
    }
    assert flat_content == {
        "Owner: Asha\nStatus: Pending",
        "Owner: Dev\nStatus: Pending",
        "This excerpt is not an editable section.",
    }


@pytest.mark.anyio
async def test_nested_heading_sources_deduplicate_overlap_and_keep_child_document_evidence() -> None:
    shared_text = "Shared note text for the child section."
    raw_content = (
        "# Project\n## Parent\nParent context.\n"
        f"### Child\n{shared_text}\nChild detail.\n"
    )
    vector = (1.0, 0.0)
    chunks = [
        RetrievedChunk(
            chunk_id="parent-section",
            note_id="note-1",
            attachment_id=None,
            source_type="note",
            drive_file_id="drive-note-1",
            name="Plan.md",
            revision_id="revision-1",
            text=f"Parent context.\n{shared_text}\nChild detail.",
            section_path=("Project", "Parent"),
            line_start=2,
            line_end=5,
            embedding=vector,
        ),
        RetrievedChunk(
            chunk_id="child-section",
            note_id="note-1",
            attachment_id=None,
            source_type="note",
            drive_file_id="drive-note-1",
            name="Plan.md",
            revision_id="revision-1",
            text=f"{shared_text}\nChild detail.",
            section_path=("Project", "Parent", "Child"),
            line_start=4,
            line_end=5,
            embedding=vector,
        ),
    ]

    class WorkspaceStub:
        async def get_note_update_grounding(self, *_: object, **__: object) -> NoteView:
            return NoteView(
                id="note-1",
                drive_file_id="drive-note-1",
                name="Plan.md",
                mime_type="text/markdown",
                parent_ids=(),
                trashed=False,
                modified_at=datetime(2026, 1, 1),
                revision_id="revision-1",
                content=raw_content,
                extraction_status="indexed",
            )

    class RetrievalStub:
        def encode_query(self, _: str) -> tuple[float, float]:
            return vector

        async def retrieve(
            self,
            *_: object,
            revisions_by_note_id: dict[str, str],
            **__: object,
        ) -> list[RetrievedChunk]:
            return chunks if revisions_by_note_id else []

    mapped_document = GroundingSource(
        ref="document-evidence-1",
        note_id=None,
        drive_file_id="drive-source-1",
        name="Evidence.md",
        revision_id="document-revision-1",
        content=shared_text,
        section_path=("Evidence",),
    )
    service = AssistantService(
        workspace_service=WorkspaceStub(),  # type: ignore[arg-type]
        provider=SimpleNamespace(provider_name="test"),  # type: ignore[arg-type]
        retrieval_service=RetrievalStub(),  # type: ignore[arg-type]
    )

    sources = await service._sources(
        SimpleNamespace(),  # type: ignore[arg-type]
        user=SimpleNamespace(id="user-1", email="person@example.com"),  # type: ignore[arg-type]
        workspace=SimpleNamespace(id="workspace-1"),  # type: ignore[arg-type]
        note_ids=["note-1"],
        attachment_ids=[],
        prompt="Update the child section",
        grounding_scope="selected",
        route=AssistantRoute.UPDATE_NOTE,
        target_note_ids={"note-1"},
        additional_sources=[mapped_document],
    )

    parent = next(source for source in sources if source.section_path == ("Project", "Parent"))
    child = next(
        source
        for source in sources
        if source.section_path == ("Project", "Parent", "Child")
    )
    heading_sources = [parent, child]
    note_text = "\n".join(
        source.content.split("\nMAPPED DOCUMENT CHUNKS:", 1)[0]
        for source in heading_sources
    )
    assert note_text.count(shared_text) == 1
    assert child.section_path == ("Project", "Parent", "Child")
    assert "DOCUMENT SOURCE document-evidence-1" in child.content
    assert f"Original text:\n{shared_text}" in child.content
    assert any(source.ref == "document-evidence-1" for source in sources)


@pytest.mark.anyio
async def test_update_proposal_rejects_registry_only_sources_without_provider_call() -> None:
    class Provider:
        calls = 0

        async def generate(self, **_: object) -> object:
            self.calls += 1
            raise AssertionError("provider must not be called without usable update sources")

    provider = Provider()
    service = AssistantService(
        workspace_service=SimpleNamespace(),  # type: ignore[arg-type]
        provider=provider,  # type: ignore[arg-type]
        retrieval_service=SimpleNamespace(),  # type: ignore[arg-type]
    )
    registry = GroundingSource(
        ref="source-registry",
        note_id="note-1",
        drive_file_id="drive-note-1",
        name="Plan.md",
        revision_id="revision-1",
        content="Citation registry only.",
        source_type="update_evidence_registry",
    )

    with pytest.raises(NoWorkspaceEvidenceError):
        await service._generate_update_proposal(
            provider=provider,  # type: ignore[arg-type]
            prompt="Update the plan.",
            sources=[registry],
            instructions=[],
            safety_identifier="test",
            api_key=None,
            api_keys={},
            conversation_context=[],
        )

    assert provider.calls == 0
