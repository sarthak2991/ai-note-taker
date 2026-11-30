import csv
import json
from pathlib import Path

import pytest

from ai_notes.integrations.generative_ai import GeneratedResult
from ai_notes.local_lab import LocalChunk, LocalCluster, LocalKnowledgeLab, _parser
from ai_notes.services.assistant_outputs import EvaluationRouterDecisionOutput
from ai_notes.services.assistant_routes import AssistantRoute
from evaluation import router_retrieval_evaluation as runner
from evaluation.retrieval_evaluation import build_debug_cases, write_debug_report
from evaluation.router_retrieval_evaluation import (
    CREATE_NOTE_ROUTER,
    DATASET_FIELDS,
    QA_HYBRID_PIPELINE,
    BROAD_DOCUMENT_PIPELINE,
    TOPIC_HYBRID_PIPELINE,
    SEMANTIC_CLUSTER_PIPELINE,
    STRICT_METADATA_PIPELINE,
    classify_rows,
    evaluate_dataset,
    evaluate_rows,
    load_replay_router_provider,
    validate_rows,
)


class FakeEmbeddingEncoder:
    def encode(self, text: str) -> tuple[float, ...]:
        return (1.0, 0.0) if "alpha" in text.casefold() else (0.0, 1.0)

    def encode_many(
        self, texts: list[str], *, batch_size: int = 8
    ) -> tuple[tuple[float, ...], ...]:
        del batch_size
        return tuple(self.encode(text) for text in texts)


class FakeRouterProvider:
    provider_name = "fake"
    model = "fake-router"

    def __init__(self, decisions: list[EvaluationRouterDecisionOutput]) -> None:
        self.decisions = decisions
        self.calls: list[dict[str, object]] = []

    async def generate(self, **kwargs: object) -> GeneratedResult:
        self.calls.append(kwargs)
        assert kwargs["route"] == AssistantRoute.EVALUATION_RETRIEVAL_ROUTER
        prompt_payload = json.loads(str(kwargs["prompt"]))
        assert set(prompt_payload) == {"cases"}
        case_ids = {case["task_id"] for case in prompt_payload["cases"]}
        decisions = [decision for decision in self.decisions if decision.task_id in case_ids]
        return GeneratedResult(
            kind="answer",
            answer=json.dumps(
                {
                    "kind": "answer",
                    "answer": None,
                    "citations": [],
                    "proposal": None,
                    "decisions": [decision.model_dump() for decision in decisions],
                }
            ),
        )


def _chunk(chunk_id: str, text: str, vector: list[float]) -> LocalChunk:
    return LocalChunk(
        id=chunk_id,
        source_path="source.md",
        source_name="source",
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
    alpha = _chunk("chunk-alpha", "alpha evidence", [1.0, 0.0])
    beta = _chunk("chunk-beta", "beta evidence", [0.0, 1.0])
    return LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=None,  # type: ignore[arg-type]
        chunks=[alpha, beta],
        clusters=[
            LocalCluster("alpha-cluster", "revision-1", "alpha", (1.0, 0.0), (alpha.id,)),
            LocalCluster("beta-cluster", "revision-1", "beta", (0.0, 1.0), (beta.id,)),
        ],
    )


def _row(pipeline: str, *, router_name: str = "answer_from_notes") -> dict[str, str]:
    return {
        "task_id": f"{pipeline}-task",
        "query": "What is alpha?" if router_name == "answer_from_notes" else "Create an alpha note",
        "retrieval_pipeline_to_be_used": pipeline,
        "query_router_used": router_name,
        "expected_chunks": '["chunk-alpha"]',
        "expected_chunk_count": "1",
        "retrieved_chunks": "[]",
        "retrieved_chunk_count": "0",
        "missing_chunks": "[]",
        "missing_chunk_count": "0",
        "precision": "",
        "recall": "",
        "query_router_taken": "",
        "query_router_accuracy": "",
    }


def _decision(
    task_id: str,
    *,
    route: str = "answer_from_notes",
    pipeline: str = QA_HYBRID_PIPELINE,
) -> EvaluationRouterDecisionOutput:
    return EvaluationRouterDecisionOutput(
        task_id=task_id,
        query_router_taken=route,
        retrieval_pipeline_taken=pipeline,
        document_title="source" if pipeline == STRICT_METADATA_PIPELINE else None,
        section_topic=None,
        has_equation=False,
        has_table=False,
    )


def test_local_lab_parser_exposes_dataset_evaluation_action() -> None:
    args = _parser().parse_args(
        [
            "evaluate",
            "--knowledge-base",
            "frozen.json",
            "--dataset",
            "gold.csv",
            "--chunk-catalog",
            "chunks.csv",
            "--evaluation-output",
            "results.csv",
            "--router-batch-size",
            "4",
        ]
    )
    assert args.action == "evaluate"
    assert args.dataset == Path("gold.csv")
    assert args.router_batch_size == 4


@pytest.mark.anyio
async def test_replay_router_provider_uses_saved_response_without_calling_provider(
    tmp_path: Path,
) -> None:
    decision = _decision("case-1")
    response_file = tmp_path / "llm_api_response.json"
    response_file.write_text(
        json.dumps(
            {
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {"decisions": [decision.model_dump()]}
                                )
                            }
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    provider = load_replay_router_provider(response_file)
    result = await provider.generate(
        prompt=json.dumps({"cases": [{"task_id": "case-1", "query": "query"}]}),
    )

    assert result.answer is not None
    assert json.loads(result.answer)["decisions"][0]["task_id"] == "case-1"


def test_replay_router_provider_reads_all_transcript_responses(tmp_path: Path) -> None:
    transcript = tmp_path / "llm_api_transcript.jsonl"
    records = []
    for task_id in ("case-1", "case-2"):
        decision = _decision(task_id)
        records.append(
            json.dumps(
                {
                    "event": "response",
                    "response": {
                        "answer": json.dumps({"decisions": [decision.model_dump()]})
                    },
                }
            )
        )
    transcript.write_text("\n".join(records) + "\n", encoding="utf-8")

    provider = load_replay_router_provider(transcript)

    assert set(provider.decisions) == {"case-1", "case-2"}


def test_evaluate_rows_runs_legacy_pipelines_and_records_accuracy() -> None:
    rows = [
        _row(QA_HYBRID_PIPELINE),
        _row(STRICT_METADATA_PIPELINE, router_name=CREATE_NOTE_ROUTER),
        _row(SEMANTIC_CLUSTER_PIPELINE, router_name=CREATE_NOTE_ROUTER),
    ]
    decisions = {
        row["task_id"]: _decision(
            row["task_id"],
            route=row["query_router_used"],
            pipeline=row["retrieval_pipeline_to_be_used"],
        )
        for row in rows
    }
    results = evaluate_rows(_lab(), rows, decisions=decisions, retrieval_limit=2)

    assert all("chunk-alpha" in json.loads(row["retrieved_chunks"]) for row in results)
    assert all(row["recall"] == "1.000000" for row in results)
    assert all(row["query_router_accuracy"] == "1.000000" for row in results)
    assert [row["retrieval_pipeline_taken"] for row in results] == [
        QA_HYBRID_PIPELINE,
        STRICT_METADATA_PIPELINE,
        SEMANTIC_CLUSTER_PIPELINE,
    ]


def test_evaluate_rows_runs_broad_and_topic_hybrid_pipelines() -> None:
    rows = [
        _row(BROAD_DOCUMENT_PIPELINE, router_name=CREATE_NOTE_ROUTER),
        _row(TOPIC_HYBRID_PIPELINE, router_name=CREATE_NOTE_ROUTER),
    ]
    rows[0]["topics"] = '["alpha"]'
    rows[1]["topics"] = '["alpha"]'
    decisions = {
        row["task_id"]: _decision(
            row["task_id"], route=CREATE_NOTE_ROUTER, pipeline=row["retrieval_pipeline_to_be_used"]
        ).model_copy(update={"topics": ["alpha"]})
        for row in rows
    }
    results = evaluate_rows(_lab(), rows, decisions=decisions, retrieval_limit=2)

    assert [row["retrieval_pipeline_taken"] for row in results] == [
        BROAD_DOCUMENT_PIPELINE,
        TOPIC_HYBRID_PIPELINE,
    ]
    assert all("chunk-alpha" in json.loads(row["retrieved_chunks"]) for row in results)


def test_evaluate_rows_uses_and_records_actual_pipeline_when_it_differs_from_gold() -> None:
    row = _row(STRICT_METADATA_PIPELINE, router_name=CREATE_NOTE_ROUTER)
    decision = _decision(
        row["task_id"],
        route=CREATE_NOTE_ROUTER,
        pipeline=SEMANTIC_CLUSTER_PIPELINE,
    )

    result = evaluate_rows(_lab(), [row], decisions={row["task_id"]: decision})[0]

    assert result["retrieval_pipeline_to_be_used"] == STRICT_METADATA_PIPELINE
    assert result["retrieval_pipeline_taken"] == SEMANTIC_CLUSTER_PIPELINE


def test_evaluate_rows_passes_production_reranker_and_retention_to_create_pipelines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[str, object, float]] = []

    def retrieve(*args: object, **kwargs: object) -> list[LocalChunk]:
        observed.append(
            (
                str(kwargs["pipeline"]),
                kwargs["reranker"],
                float(kwargs["rerank_retention_fraction"]),
            )
        )
        return []

    rows = [
        _row(STRICT_METADATA_PIPELINE, router_name=CREATE_NOTE_ROUTER),
        _row(SEMANTIC_CLUSTER_PIPELINE, router_name=CREATE_NOTE_ROUTER),
    ]
    decisions = {
        row["task_id"]: _decision(
            row["task_id"], route=CREATE_NOTE_ROUTER, pipeline=row["retrieval_pipeline_to_be_used"]
        )
        for row in rows
    }
    reranker = object()
    monkeypatch.setattr(runner, "retrieve_for_pipeline", retrieve)

    evaluate_rows(
        _lab(),
        rows,
        decisions=decisions,
        reranker=reranker,  # type: ignore[arg-type]
        rerank_retention_fraction=0.15,
    )

    assert observed == [
        (STRICT_METADATA_PIPELINE, reranker, 0.15),
        (SEMANTIC_CLUSTER_PIPELINE, reranker, 0.15),
    ]


def test_broad_document_candidates_do_not_apply_retention_fraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        _chunk(f"chunk-{index}", f"Attention evidence {index}", [1.0, 0.0])
        for index in range(10)
    ]
    lab = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=None,  # type: ignore[arg-type]
        chunks=chunks,
        clusters=[],
    )
    monkeypatch.setattr(
        runner,
        "_rerank_local",
        lambda candidates, **_: list(reversed(candidates)),
    )

    selected = runner._broad_document_candidates(
        lab,
        query="create an attention note",
        topics=(),
        retrieval_limit=10,
        reranker=object(),  # type: ignore[arg-type]
        rerank_retention_fraction=0.15,
    )

    assert len(selected) == 10
    assert selected[0].id == "chunk-9"


def test_topic_hybrid_candidates_apply_relative_max_filter_without_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [_chunk(f"chunk-{index}", f"alpha evidence {index}", [1.0, 0.0]) for index in range(12)]
    lab = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=None,  # type: ignore[arg-type]
        chunks=chunks,
        clusters=[],
    )
    monkeypatch.setattr(
        runner,
        "_cosine",
        lambda _left, _right: 1.0,
    )

    selected = runner._topic_hybrid_candidates(
        lab,
        query="alpha query",
        topics=("alpha",),
        retrieval_limit=10,
        reranker=None,
        reranker_max_ratio=0.7,
    )

    assert len(selected) == 12


def test_omitted_limit_expands_for_all_expected_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    row = _row(QA_HYBRID_PIPELINE)
    expected = [f"chunk-{index}" for index in range(38)]
    row.update(expected_chunks=json.dumps(expected), expected_chunk_count=str(len(expected)))
    observed_limits: list[int] = []

    def retrieve(*args: object, **kwargs: object) -> list[LocalChunk]:
        observed_limits.append(int(kwargs["retrieval_limit"]))
        return []

    monkeypatch.setattr(runner, "retrieve_for_pipeline", retrieve)
    evaluate_rows(
        _lab(),
        [row],
        decisions={row["task_id"]: _decision(row["task_id"])},
    )
    assert observed_limits == [38]


@pytest.mark.anyio
async def test_classify_rows_batches_without_available_metadata() -> None:
    rows = [
        _row(QA_HYBRID_PIPELINE),
        _row(STRICT_METADATA_PIPELINE, router_name=CREATE_NOTE_ROUTER),
    ]
    provider = FakeRouterProvider(
        [
            _decision(rows[0]["task_id"]),
            _decision(
                rows[1]["task_id"],
                route=CREATE_NOTE_ROUTER,
                pipeline=STRICT_METADATA_PIPELINE,
            ),
        ]
    )
    decisions = await classify_rows(provider, rows, batch_size=1)

    assert set(decisions) == {row["task_id"] for row in rows}
    assert len(provider.calls) == 2


@pytest.mark.anyio
async def test_classify_rows_allows_filters_on_semantic_routes() -> None:
    row = _row(SEMANTIC_CLUSTER_PIPELINE, router_name=CREATE_NOTE_ROUTER)
    decision = _decision(
        row["task_id"], route=CREATE_NOTE_ROUTER, pipeline=SEMANTIC_CLUSTER_PIPELINE
    ).model_copy(update={"has_equation": True})

    decisions = await classify_rows(
        FakeRouterProvider([decision]), [row], batch_size=1
    )

    assert decisions[row["task_id"]].has_equation is True


@pytest.mark.anyio
async def test_classify_rows_falls_back_after_provider_error() -> None:
    class FailingProvider:
        async def generate(self, **_: object) -> GeneratedResult:
            raise RuntimeError("provider unavailable")

    rows = [
        _row(QA_HYBRID_PIPELINE),
        _row(SEMANTIC_CLUSTER_PIPELINE, router_name=CREATE_NOTE_ROUTER),
    ]
    decisions = await classify_rows(FailingProvider(), rows, batch_size=1)

    assert set(decisions) == {row["task_id"] for row in rows}
    assert all(
        decisions[row["task_id"]].query_router_taken != row["query_router_used"]
        for row in rows
    )


def test_validate_rows_rejects_unknown_chunks_and_nonempty_observed_fields() -> None:
    row = _row(QA_HYBRID_PIPELINE)
    with pytest.raises(ValueError, match="unknown_expected_chunk"):
        validate_rows(
            [{**row, "expected_chunks": '["chunk-unknown"]', "expected_chunk_count": "1"}],
            known_chunk_ids={"chunk-alpha"},
        )
    with pytest.raises(ValueError, match="gold_dataset_observed_field_not_empty"):
        validate_rows(
            [{**row, "retrieved_chunks": '["chunk-alpha"]'}],
            known_chunk_ids={"chunk-alpha"},
        )


def test_debugger_marks_missing_expected_chunks_red_and_keeps_them_visible(
    tmp_path: Path,
) -> None:
    cases = build_debug_cases(
        _lab(),
        [
            {
                "task_id": "missing",
                "prompt": "What is alpha?",
                "expected_chunks": '["chunk-missing"]',
            }
        ],
        retrieved_overrides={"missing": []},
    )
    report = tmp_path / "debugger.html"
    write_debug_report(report, cases)
    contents = report.read_text(encoding="utf-8")
    assert ".chunk.missing{border:2px solid #f85149}" in contents
    assert "Missing expected chunks" in contents


@pytest.mark.anyio
async def test_evaluate_dataset_writes_ordered_separate_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "gold.csv"
    catalog = tmp_path / "chunks.csv"
    output = tmp_path / "results.csv"
    rows = [
        _row(QA_HYBRID_PIPELINE),
        _row(SEMANTIC_CLUSTER_PIPELINE, router_name=CREATE_NOTE_ROUTER),
    ]
    for index, row in enumerate(rows, start=1):
        row["task_id"] = f"case-{index}"
    with dataset.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DATASET_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with catalog.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["chunk_id"])
        writer.writeheader()
        writer.writerow({"chunk_id": "chunk-alpha"})
    monkeypatch.setattr(
        runner.LocalKnowledgeLab,
        "load_knowledge_base",
        lambda *args, **kwargs: _lab(),
    )
    provider = FakeRouterProvider(
        [
            _decision("case-1"),
            _decision(
                "case-2",
                route=CREATE_NOTE_ROUTER,
                pipeline=SEMANTIC_CLUSTER_PIPELINE,
            ),
        ]
    )

    await evaluate_dataset(
        dataset_path=dataset,
        knowledge_base_path=tmp_path / "frozen.json",
        chunk_catalog_path=catalog,
        output_path=output,
        encoder=FakeEmbeddingEncoder(),
        provider=provider,
    )
    with output.open(encoding="utf-8", newline="") as handle:
        result_reader = csv.DictReader(handle)
        result_rows = list(result_reader)
    assert "retrieval_pipeline_taken" in (result_reader.fieldnames or [])
    assert result_rows[1]["retrieval_pipeline_taken"] == SEMANTIC_CLUSTER_PIPELINE

    with output.open(encoding="utf-8", newline="") as handle:
        assert [row["task_id"] for row in csv.DictReader(handle)] == ["case-1", "case-2"]
