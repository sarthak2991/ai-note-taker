from dataclasses import replace
from types import SimpleNamespace

import pytest

from ai_notes.db.models import ChunkCard
from ai_notes.services.retrieval import (
    RetrievalService,
    RetrievedChunk,
    _rerank_qa_candidates,
    map_update_chunks,
)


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
