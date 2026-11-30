import json
from pathlib import Path

import pytest

from ai_notes.local_lab import LocalChunk, LocalKnowledgeLab
from evaluation.retrieval_evaluation import (
    QA_HYBRID_MODE,
    TOPIC_HYBRID_MODE,
    _rank_topic_hybrid,
    _topic_aware_create_candidates,
    build_debug_cases,
    evaluate_dataset,
    evaluate_rows,
    retrieve_for_intent,
    write_debug_report,
)


class FakeEmbeddingEncoder:
    def encode(self, text: str) -> tuple[float, ...]:
        return (1.0, 0.0) if "alpha" in text.casefold() else (0.0, 1.0)


def _chunk(chunk_id: str, text: str, vector: list[float]) -> LocalChunk:
    return LocalChunk(
        id=chunk_id,
        source_path="source.md",
        source_name="source.md",
        source_revision="revision-1",
        ordinal=0,
        text=text,
        section_path=("Topic",),
        line_start=1,
        line_end=1,
        page_start=None,
        page_end=None,
        vector=vector,
        description=text,
        importance="core",
        coverage_roles=(),
        topics=(text.split()[0],),
    )


def _lab() -> LocalKnowledgeLab:
    return LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=None,  # type: ignore[arg-type]
        chunks=[
            _chunk("chunk-alpha", "alpha evidence", [1.0, 0.0]),
            _chunk("chunk-beta", "beta evidence", [0.0, 1.0]),
        ],
    )


def test_retrieval_paths_use_current_names_and_rank_chunks() -> None:
    lab = _lab()
    algorithm, chunks = retrieve_for_intent(
        lab,
        prompt="Create an alpha note",
        prompt_intent="create_note",
        retrieval_limit=2,
        create_mode=TOPIC_HYBRID_MODE,
    )
    assert algorithm == TOPIC_HYBRID_MODE
    assert chunks[0].id == "chunk-alpha"

    algorithm, chunks = retrieve_for_intent(
        lab,
        prompt="What is alpha?",
        prompt_intent="q/a",
        retrieval_limit=1,
    )
    assert algorithm == QA_HYBRID_MODE
    assert [chunk.id for chunk in chunks] == ["chunk-alpha"]


def test_topic_metadata_changes_hybrid_order() -> None:
    lab = _lab()
    ranked = _topic_aware_create_candidates(
        lab,
        prompt="Create a note",
        topics=("beta",),
    )
    assert ranked[0].id == "chunk-beta"


def test_rank_topic_hybrid_keeps_semantic_query_separate_from_topic_terms() -> None:
    class RecordingEncoder(FakeEmbeddingEncoder):
        def __init__(self) -> None:
            self.inputs: list[str] = []

        def encode(self, text: str) -> tuple[float, ...]:
            self.inputs.append(text)
            return super().encode(text)

    encoder = RecordingEncoder()
    _rank_topic_hybrid(
        _lab().chunks,
        query="Create an alpha note",
        topics=("unrelated topic",),
        encoder=encoder,
    )
    assert encoder.inputs == ["Create an alpha note"]


def test_evaluate_rows_records_coverage_metrics() -> None:
    results = evaluate_rows(
        _lab(),
        [
            {
                "task_id": "create",
                "prompt": "Create an alpha note",
                "prompt_intent": "create_note",
                "expected_chunks": '["chunk-alpha"]',
            }
        ],
        retrieval_limit=1,
    )
    assert json.loads(results[0]["retrieved_chunks"]) == ["chunk-alpha"]
    assert results[0]["recall"] == "1.000000"
    assert results[0]["precision"] == "1.000000"


def test_debug_report_marks_missing_expected_chunks(tmp_path: Path) -> None:
    cases = build_debug_cases(
        _lab(),
        [
            {
                "task_id": "missing",
                "prompt": "What is alpha?",
                "prompt_intent": "q/a",
                "expected_chunks": '["chunk-missing"]',
            }
        ],
        retrieved_overrides={"missing": []},
    )
    report = tmp_path / "debugger.html"
    write_debug_report(report, cases)
    contents = report.read_text(encoding="utf-8")
    assert "Expected chunk is not present in the loaded corpus." in contents
    assert "chunk-missing" in contents


@pytest.mark.anyio
async def test_evaluate_dataset_writes_results(tmp_path: Path) -> None:
    dataset = tmp_path / "gold.csv"
    knowledge_base = tmp_path / "knowledge-base.json"
    output = tmp_path / "results.csv"
    dataset.write_text(
        "task_id,prompt,prompt_intent,expected_chunks\n"
        'create,Create an alpha note,create_note,"[""chunk-alpha""]"\n',
        encoding="utf-8",
    )
    _lab().write_knowledge_base(knowledge_base)

    results = evaluate_dataset(
        dataset_path=dataset,
        knowledge_base_path=knowledge_base,
        output_path=output,
        encoder=FakeEmbeddingEncoder(),
        retrieval_limit=1,
    )

    assert results[0]["retrieval_algorithm"] == TOPIC_HYBRID_MODE
    assert output.exists()
