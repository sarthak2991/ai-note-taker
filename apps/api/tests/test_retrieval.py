from types import SimpleNamespace

from ai_notes.services.retrieval import RetrievedChunk, _rerank_qa_candidates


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
