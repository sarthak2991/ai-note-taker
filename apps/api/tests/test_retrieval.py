from collections.abc import AsyncIterator
from dataclasses import replace
from types import SimpleNamespace

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.db.models import Base, ChunkCard, Note, NoteVersion, User, Workspace
from ai_notes.services.ingestion import IngestionService
from ai_notes.services.retrieval import (
    ChunkEmbeddingService,
    RetrievalService,
    RetrievedChunk,
    _rerank_qa_candidates,
    map_update_chunks,
)


@pytest.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session
    await engine.dispose()


class _EmbeddingEncoder:
    def encode(self, _text: str) -> tuple[float, float]:
        return (1.0, 0.0)

    def encode_many(
        self, texts: list[str], *, batch_size: int = 8
    ) -> tuple[tuple[float, float], ...]:
        del batch_size
        return tuple(self.encode(text) for text in texts)


def _chunk(chunk_id: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        note_id=None,
        attachment_id="attachment-1",
        source_type="attachment",
        drive_file_id="drive-1",
        name="notes.pdf",
        revision_id="revision-1",
        text=text,
        section_path=("Normalization",),
        line_start=1,
        line_end=2,
    )


def test_qa_reranker_uses_enriched_card_text_and_knee_gap() -> None:
    candidates = [
        _chunk("one", "first evidence"),
        _chunk("two", "second evidence"),
        _chunk("three", "third evidence"),
    ]
    card = SimpleNamespace(
        section_topic="Layer normalization",
        topics=["statistics", "activations"],
        description="Computes statistics over activations.",
    )

    class Reranker:
        def score(self, prompt: str, texts: list[str]) -> list[float]:
            assert prompt == "What statistics are used?"
            assert texts[0] == (
                "Heading: Layer normalization\n"
                "Topics: statistics, activations\n"
                "Description: Computes statistics over activations.\n"
                "Chunk: first evidence"
            )
            return [0.95, 0.90, 0.20]

    selected = _rerank_qa_candidates(
        candidates,
        {candidate.chunk_id: card for candidate in candidates},  # type: ignore[dict-item]
        "What statistics are used?",
        Reranker(),
    )

    assert [candidate.chunk_id for candidate in selected] == ["one", "two"]


def test_qa_reranker_keeps_tied_scores() -> None:
    candidates = [_chunk("one", "first evidence"), _chunk("two", "second evidence")]

    class Reranker:
        def score(self, _prompt: str, _texts: list[str]) -> list[float]:
            return [0.5, 0.5]

    selected = _rerank_qa_candidates(candidates, {}, "question", Reranker())

    assert [candidate.chunk_id for candidate in selected] == ["one", "two"]


def test_update_mapper_uses_equal_semantic_and_lexical_similarity() -> None:
    document = RetrievedChunk(
        chunk_id="document-1",
        note_id=None,
        attachment_id="attachment-1",
        source_type="attachment",
        drive_file_id="drive-1",
        name="source.pdf",
        revision_id="revision-1",
        text="launch decision",
        section_path=("Source",),
        line_start=1,
        line_end=2,
        embedding=(1.0, 0.0),
        card_description="Decision summary",
        card_topics=("launch",),
    )
    semantic_match = RetrievedChunk(
        chunk_id="note-semantic",
        note_id="note-1",
        attachment_id=None,
        source_type="note",
        drive_file_id="drive-note-1",
        name="Plan.md",
        revision_id="revision-1",
        text="biology research",
        section_path=("Research",),
        line_start=1,
        line_end=2,
        embedding=(1.0, 0.0),
    )
    lexical_match = RetrievedChunk(
        chunk_id="note-lexical",
        note_id="note-1",
        attachment_id=None,
        source_type="note",
        drive_file_id="drive-note-1",
        name="Plan.md",
        revision_id="revision-1",
        text="launch decision",
        section_path=("Decisions",),
        line_start=1,
        line_end=2,
        embedding=(0.0, 1.0),
    )

    mappings = map_update_chunks([document], [semantic_match, lexical_match], minimum_score=0.4)

    assert {mapping.note_chunk.chunk_id for mapping in mappings} == {
        "note-semantic",
        "note-lexical",
    }
    assert all(mapping.score == pytest.approx(0.5) for mapping in mappings)


def test_update_mapper_requires_combined_score_of_seven_tenths() -> None:
    document = replace(_chunk("document", "launch"), embedding=(1.0, 0.0))
    target = replace(
        _chunk("target", "launch"),
        note_id="note-1",
        attachment_id=None,
        source_type="note",
        embedding=(0.5, 0.8660254),
    )
    mappings = map_update_chunks([document], [target], minimum_score=0.7)
    assert len(mappings) == 1
    assert mappings[0].score == pytest.approx(0.75, abs=0.001)


def test_update_mapper_accepts_combined_score_at_exactly_seven_tenths() -> None:
    document = replace(
        _chunk("document", "launch decision"),
        embedding=(1.0, 0.0),
    )
    target = replace(
        _chunk("target", "launch decision"),
        note_id="note-1",
        attachment_id=None,
        source_type="note",
        embedding=(0.4, (1 - 0.4**2) ** 0.5),
    )

    mappings = map_update_chunks([document], [target])

    assert len(mappings) == 1
    assert mappings[0].semantic_score == pytest.approx(0.4)
    assert mappings[0].lexical_score == pytest.approx(1.0)
    assert mappings[0].score == pytest.approx(0.7)


def test_update_mapper_rejects_combined_score_below_seven_tenths() -> None:
    document = replace(
        _chunk("document", "launch decision"),
        embedding=(1.0, 0.0),
    )
    target = replace(
        _chunk("target", "launch decision"),
        note_id="note-1",
        attachment_id=None,
        source_type="note",
        embedding=(0.39, (1 - 0.39**2) ** 0.5),
    )

    assert map_update_chunks([document], [target]) == []


def test_update_mapper_keeps_every_target_section_above_the_threshold() -> None:
    document = replace(_chunk("document", "source evidence"), embedding=(1.0, 0.0))
    first_match = replace(
        _chunk("first", "first target"),
        note_id="note-1",
        attachment_id=None,
        source_type="note",
        embedding=(1.0, 0.0),
        section_path=("First",),
    )
    second_match = replace(
        _chunk("second", "second target"),
        note_id="note-1",
        attachment_id=None,
        source_type="note",
        embedding=(1.0, 0.0),
        section_path=("Second",),
    )

    mappings = map_update_chunks([document], [first_match, second_match], minimum_score=0.4)

    assert [mapping.note_chunk.section_path for mapping in mappings] == [("Second",), ("First",)]


@pytest.mark.anyio
async def test_update_mapping_excludes_embeddings_from_trashed_notes(
    db_session: AsyncSession,
) -> None:
    user = User(google_subject="retrieval-user", email="retrieval@example.com")
    workspace = Workspace(name="Retrieval")
    db_session.add_all((user, workspace))
    await db_session.flush()
    note = Note(
        workspace_id=workspace.id,
        drive_file_id="drive-retrieval",
        created_by_user_id=user.id,
    )
    db_session.add(note)
    await db_session.flush()
    version = NoteVersion(note_id=note.id, drive_revision_id="revision-current")
    db_session.add(version)
    await db_session.flush()

    encoder = _EmbeddingEncoder()
    ingestion = IngestionService(
        embeddings=ChunkEmbeddingService(
            encoder=encoder, model_name="test-model", model_revision="test-v1"
        )
    )
    job = await ingestion.enqueue(
        db_session,
        workspace_id=workspace.id,
        note_version_id=version.id,
        attachment_id=None,
        source_revision_id=version.drive_revision_id,
        mime_type="text/markdown",
    )
    await ingestion.index_native_job(
        db_session, job=job, raw=b"# Deployment\n\nRotate the production API token."
    )
    await db_session.flush()

    retrieval = RetrievalService(
        encoder=encoder, model_name="test-model", model_revision="test-v1"
    )
    document = replace(
        _chunk("document", "Rotate the production API token."), embedding=(1.0, 0.0)
    )
    current_note_chunks = await retrieval.retrieve(
        db_session,
        workspace_id=workspace.id,
        prompt="Rotate the production API token.",
        revisions_by_note_id={note.id: version.drive_revision_id},
    )
    assert map_update_chunks([document], current_note_chunks)

    note.drive_trashed = True
    trashed_note_chunks = await retrieval.retrieve(
        db_session,
        workspace_id=workspace.id,
        prompt="Rotate the production API token.",
        revisions_by_note_id={note.id: version.drive_revision_id},
    )

    assert trashed_note_chunks == []
    assert map_update_chunks([document], trashed_note_chunks) == []


@pytest.mark.anyio
async def test_hybrid_min_score_filters_chunks_and_records_score_before_limit() -> None:
    class Encoder:
        def encode(self, _text: str) -> tuple[float, float]:
            return (1.0, 0.0)

    class RetrievalWithoutCards(RetrievalService):
        async def _cards_for_chunks(
            self, _session: object, _chunk_ids: list[str]
        ) -> dict[str, ChunkCard]:
            return {}

    class Session:
        async def execute(self, *_: object, **__: object) -> object:
            raise AssertionError("card lookup is overridden")

    retrieval = RetrievalWithoutCards(
        encoder=Encoder(), model_name="test-model", model_revision="test-v1"
    )
    rows = []
    for chunk_id, text in (
        ("exact", "needle appears here"),
        ("related", "needle appears there"),
        ("unrelated", "background information"),
    ):
        chunk = SimpleNamespace(
            id=chunk_id,
            text=text,
            search_text=text,
            section_path=(),
            line_start=1,
            line_end=1,
        )
        embedding = SimpleNamespace(
            vector_data=(
                [0.5, 3**0.5 / 2]
                if chunk_id == "exact"
                else [1.0, 0.0]
            )
        )
        source = SimpleNamespace(id="note-1", drive_file_id="drive-note-1")
        revision = SimpleNamespace(drive_revision_id="revision-1")
        rows.append(("note", chunk, embedding, source, revision))

    selected = await retrieval._rank(  # type: ignore[arg-type]
        Session(),  # type: ignore[arg-type]
        rows,
        prompt="needle appears here",
        limit=10,
        min_score=0.75,
    )

    assert [chunk.chunk_id for chunk in selected] == ["exact"]
    assert selected[0].score == pytest.approx(0.75)
    assert all(chunk.score >= 0.75 for chunk in selected)


def test_card_description_embedding_reencodes_when_models_do_not_match() -> None:
    class Encoder:
        def encode(self, text: str) -> tuple[float, float]:
            assert "Decision" in text
            return (1.0, 0.0)

    card = ChunkCard(
        description="Decision details",
        importance="core",
        coverage_roles=[],
        description_vector_data=[0.0, 1.0],
        description_embedding_model_name="other-model",
        description_embedding_model_revision="other-revision",
    )
    retrieval = RetrievalService(
        encoder=Encoder(),  # type: ignore[arg-type]
        model_name="active-model",
        model_revision="active-revision",
    )

    assert retrieval._card_description_embedding(card) == (1.0, 0.0)


@pytest.mark.anyio
async def test_document_title_metadata_filter_removes_unrelated_rows_before_ranking() -> None:
    class Session:
        async def scalars(self, *_: object, **__: object) -> list[object]:
            return [
                SimpleNamespace(
                    content_chunk_id="named", document_title="NeetCode 150",
                    document_title_candidates=["neetcode_150"], section_topic="Problems",
                    topics=["problems"],
                )
            ]

    rows = [
        (
            "note",
            SimpleNamespace(id=chunk_id, section_path=()),
            None,
            SimpleNamespace(drive_name=name),
            SimpleNamespace(),
        )
        for chunk_id, name in (("named", "neetcode_150.md"), ("unrelated", "Cooking.md"))
    ]
    retrieval = RetrievalService(
        encoder=_EmbeddingEncoder(), model_name="test-model", model_revision="test-revision"
    )

    filtered = await retrieval._filter_rows_by_metadata(  # type: ignore[arg-type]
        Session(),  # type: ignore[arg-type]
        rows,
        document_title="neetcode_150",
        section_topic=None,
        has_equation=False,
        has_table=False,
        topics=(),
    )

    assert [row[1].id for row in filtered] == ["named"]
