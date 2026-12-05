import csv
import json
from pathlib import Path

import pytest

from ai_notes.integrations.generative_ai import GeneratedResult
from ai_notes.local_lab import _parser
from ai_notes.services.assistant_outputs import (
    EvaluationUpdateBatchOutput,
    EvaluationUpdateDecisionOutput,
    parse_route_output,
)
from ai_notes.services.assistant_routes import AssistantRoute
from evaluation.update_evaluation import (
    UpdateEvaluationContext,
    classify_rows,
    evaluate_dataset,
    load_replay_provider,
)
from ai_notes.services.retrieval import RetrievedChunk


class FakeEmbeddingEncoder:
    def encode(self, text: str) -> tuple[float, ...]:
        return (1.0, 0.0) if "alpha" in text.casefold() else (0.0, 1.0)

    def encode_many(
        self, texts: list[str], *, batch_size: int = 8
    ) -> tuple[tuple[float, ...], ...]:
        del batch_size
        return tuple(self.encode(text) for text in texts)


def _context(task_id: str) -> UpdateEvaluationContext:
    chunk = RetrievedChunk(
        chunk_id=f"doc-{task_id}",
        note_id=None,
        attachment_id="source",
        source_type="attachment",
        drive_file_id="source",
        name="source",
        revision_id="revision",
        text="alpha evidence",
        section_path=("Alpha",),
        line_start=1,
        line_end=1,
        embedding=(1.0, 0.0),
    )
    return UpdateEvaluationContext(
        row={
            "task_id": task_id,
            "evaluation_type": "unmapped_chunk_handling",
            "query": "Add alpha",
            "additional_info": None,
            "selected_target_note": "note-1",
        },
        document_chunks=(chunk,),
        note_chunks=(),
        mappings=(),
        unmapped_chunk_ids=(chunk.chunk_id,),
    )


class FakeUpdateProvider:
    provider_name = "fake"
    model = "fake-update"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def generate(self, **kwargs: object) -> GeneratedResult:
        self.calls.append(kwargs)
        assert kwargs["route"] == AssistantRoute.EVALUATION_UPDATE
        cases = json.loads(str(kwargs["prompt"]))["cases"]
        decisions = [
            {
                "task_id": case["task_id"],
                "new_note_creation": False,
                "unmapped_actions": [
                    {
                        "document_chunk_ids": case["unmapped_chunks"][0]["chunk_id"]
                        and [case["unmapped_chunks"][0]["chunk_id"]],
                        "action": "new_section",
                    }
                ],
            }
            for case in cases
        ]
        return GeneratedResult(
            kind="answer",
            answer=json.dumps(
                {
                    "kind": "answer",
                    "answer": None,
                    "citations": [],
                    "proposal": None,
                    "decisions": decisions,
                }
            ),
        )


@pytest.mark.anyio
async def test_classify_rows_batches_update_cases_in_groups_of_twelve() -> None:
    contexts = [_context(str(index)) for index in range(13)]
    provider = FakeUpdateProvider()

    decisions = await classify_rows(provider, contexts, batch_size=12)

    assert len(provider.calls) == 2
    assert set(decisions) == {str(index) for index in range(13)}


@pytest.mark.anyio
async def test_replay_update_provider_uses_saved_response(tmp_path: Path) -> None:
    decision = EvaluationUpdateDecisionOutput(
        task_id="31",
        new_note_creation=True,
        unmapped_actions=[],
    )
    response_file = tmp_path / "llm_api_response.json"
    response_file.write_text(
        json.dumps(
            {
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "kind": "answer",
                                        "answer": None,
                                        "citations": [],
                                        "proposal": None,
                                        "decisions": [decision.model_dump()],
                                    }
                                )
                            }
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    provider = load_replay_provider(response_file)
    result = await provider.generate(
        prompt=json.dumps({"cases": [{"task_id": "31"}]}),
        route=AssistantRoute.EVALUATION_UPDATE,
        sources=[],
        instructions=[],
        safety_identifier="test",
    )

    assert json.loads(result.answer or "")['decisions'][0]['new_note_creation'] is True


@pytest.mark.anyio
async def test_evaluate_dataset_writes_mapping_and_llm_metrics(tmp_path: Path) -> None:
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
    provider = FakeUpdateProvider()

    results = await evaluate_dataset(
        dataset_path=dataset,
        document_catalog_path=documents,
        note_catalog_path=notes,
        knowledge_base_path=knowledge_base,
        output_path=output,
        encoder=FakeEmbeddingEncoder(),
        provider=provider,
    )

    assert results[0]["mapping_match"] is True
    assert results[1]["unmapped_match"] is True
    assert results[1]["llm_decision_valid"] is True
    assert results[1]["unmapped_actions_match"] is True
    assert len(provider.calls) == 1
    assert json.loads(output.read_text(encoding="utf-8"))["case_count"] == 2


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
