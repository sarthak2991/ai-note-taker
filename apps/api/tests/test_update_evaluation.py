import csv
import json
from pathlib import Path

import pytest

from ai_notes.local_lab import _parser
from ai_notes.services.assistant_outputs import (
    EvaluationUpdateBatchOutput,
    parse_route_output,
)
from ai_notes.services.assistant_routes import AssistantRoute
from evaluation.update_evaluation import (
    evaluate_dataset,
)


class FakeEmbeddingEncoder:
    def encode(self, text: str) -> tuple[float, ...]:
        return (1.0, 0.0) if "alpha" in text.casefold() else (0.0, 1.0)

    def encode_many(
        self, texts: list[str], *, batch_size: int = 8
    ) -> tuple[tuple[float, ...], ...]:
        del batch_size
        return tuple(self.encode(text) for text in texts)


@pytest.mark.anyio
async def test_evaluate_dataset_writes_mapping_metrics_without_provider_calls(tmp_path: Path) -> None:
    dataset = tmp_path / "update.json"
    documents = tmp_path / "chunks.csv"
    notes = tmp_path / "notes.csv"
    knowledge_base = tmp_path / "knowledge-base.json"
    output = tmp_path / "results.json"
    rows = [
        {
            "task_id": 1,
            "scenario": "mapping",
            "query": "Expand alpha",
            "selected_documents": ["doc-source"],
            "selected_target_note": "note-1",
            "additional_info": None,
            "expected_document_chunks": ["doc-1"],
            "expected_note_chunks": ["note-1"],
            "expected_mappings": [
                {"note_chunk_id": "note-1", "document_chunk_ids": ["doc-1"]}
            ],
            "expected_unmapped_chunks": [],
            "expected_new_note_creation": False,
            "expected_unmapped_actions": [],
            "evaluation_type": "chunk_mapping",
        },
        {
            "task_id": 41,
            "scenario": "unmapped",
            "query": "Add alpha as a new section",
            "selected_documents": ["doc-source"],
            "selected_target_note": "note-1",
            "additional_info": None,
            "expected_document_chunks": ["doc-2"],
            "candidate_document_chunks": ["doc-2"],
            "expected_note_chunks": [],
            "expected_mappings": [],
            "expected_unmapped_chunks": ["doc-2"],
            "expected_new_note_creation": False,
            "expected_unmapped_actions": [
                {"document_chunk_ids": ["doc-2"], "action": "new_section"}
            ],
            "evaluation_type": "unmapped_chunk_handling",
        },
    ]
    dataset.write_text(json.dumps(rows), encoding="utf-8")
    fields = [
        "chunk_id",
        "source_path",
        "section_path",
        "line_start",
        "line_end",
        "page_start",
        "page_end",
        "description",
        "importance",
        "coverage_roles",
        "topics",
        "text",
    ]
    with documents.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for chunk_id in ("doc-1", "doc-2"):
            writer.writerow(
                {
                    "chunk_id": chunk_id,
                    "source_path": "doc-source",
                    "section_path": "Alpha",
                    "line_start": "1",
                    "line_end": "1",
                    "description": "alpha",
                    "importance": "core",
                    "coverage_roles": "[]",
                    "topics": '["alpha"]',
                    "text": "alpha evidence",
                }
            )
    with notes.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["chunk_id", "text", "vector_data"])
        writer.writeheader()
        writer.writerow(
            {"chunk_id": "note-1", "text": "alpha note", "vector_data": "[1.0, 0.0]"}
        )
    knowledge_base.write_text(
        json.dumps(
            {
                "chunks": [
                    {"id": "doc-1", "vector": [1.0, 0.0]},
                    {"id": "doc-2", "vector": [0.0, 1.0]},
                ]
            }
        ),
        encoding="utf-8",
    )
    results = await evaluate_dataset(
        dataset_path=dataset,
        document_catalog_path=documents,
        note_catalog_path=notes,
        knowledge_base_path=knowledge_base,
        output_path=output,
        encoder=FakeEmbeddingEncoder(),
    )

    assert results[0]["mapping_match"] is True
    assert results[1]["unmapped_match"] is True
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["case_count"] == 2
    assert report["deterministic_case_count"] == 2
    assert "llm_case_count" not in report
    assert "new_note_creation_matches" not in report


def test_local_lab_parser_exposes_update_evaluation_action() -> None:
    args = _parser().parse_args(
        [
            "evaluate-update",
            "--knowledge-base",
            "knowledge-base.json",
            "--dataset",
            "update.json",
            "--chunk-catalog",
            "chunks.csv",
            "--note-chunk-catalog",
            "notes.csv",
            "--evaluation-output",
            "results.json",
            "--router-batch-size",
            "12",
        ]
    )
    assert args.action == "evaluate-update"
    assert args.note_chunk_catalog == Path("notes.csv")
    assert args.router_batch_size == 12


def test_update_evaluation_route_parses_typed_batch_output() -> None:
    output = parse_route_output(
        route=AssistantRoute.EVALUATION_UPDATE,
        raw_text=(
            '{"kind":"answer","answer":null,"citations":[],"proposal":null,'
            '"decisions":[{"task_id":"41","new_note_creation":false,'
            '"unmapped_actions":[{"document_chunk_ids":["doc-1"],'
            '"action":"new_section"}]}]}'
        ),
    )

    assert isinstance(output, EvaluationUpdateBatchOutput)
    assert output.decisions[0].unmapped_actions[0].action == "new_section"
