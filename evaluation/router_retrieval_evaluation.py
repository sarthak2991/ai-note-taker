"""Evaluate the frozen retrieval/router dataset against a local knowledge base."""

from __future__ import annotations

import csv
import json
import logging
import math
import re
import sys
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for source_root in (
    PROJECT_ROOT / "apps/api/src",
    PROJECT_ROOT / "packages/ai_kit/src",
):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from ai_kit.embeddings import EmbeddingEncoder
from ai_notes.integrations.generative_ai import GeneratedResult, GenerativeAiProvider
from ai_notes.local_lab import ChunkReranker, LocalChunk, LocalKnowledgeLab
from ai_notes.services.assistant_outputs import (
    EvaluationRouterBatchOutput,
    EvaluationRouterDecisionOutput,
)
from ai_notes.services.assistant_routes import AssistantRoute

from evaluation.retrieval_evaluation import (
    _hybrid_candidates,
    build_debug_cases,
    write_debug_report,
)

logger = logging.getLogger(__name__)

QA_HYBRID_PIPELINE = "qa_hybrid"
STRICT_METADATA_PIPELINE = "strict_metadata"
SEMANTIC_CLUSTER_PIPELINE = "semantic_cluster"
BROAD_DOCUMENT_PIPELINE = "broad_document"
TOPIC_HYBRID_PIPELINE = "topic_hybrid"
RETRIEVAL_PIPELINES = frozenset(
    {
        QA_HYBRID_PIPELINE,
        STRICT_METADATA_PIPELINE,
        SEMANTIC_CLUSTER_PIPELINE,
        BROAD_DOCUMENT_PIPELINE,
        TOPIC_HYBRID_PIPELINE,
    }
)
ANSWER_FROM_NOTES_ROUTER = "answer_from_notes"
CREATE_NOTE_ROUTER = "create_note"
QUERY_ROUTERS = frozenset({ANSWER_FROM_NOTES_ROUTER, CREATE_NOTE_ROUTER})
DEFAULT_RETRIEVAL_LIMIT = 8

DATASET_FIELDS = (
    "task_id",
    "query",
    "topics",
    "retrieval_pipeline_to_be_used",
    "query_router_used",
    "expected_chunks",
    "expected_chunk_count",
    "retrieved_chunks",
    "retrieved_chunk_count",
    "missing_chunks",
    "missing_chunk_count",
    "precision",
    "recall",
    "query_router_taken",
    "query_router_accuracy",
)
OBSERVED_FIELDS = (
    "retrieved_chunks",
    "retrieved_chunk_count",
    "missing_chunks",
    "missing_chunk_count",
    "precision",
    "recall",
    "query_router_taken",
    "retrieval_pipeline_taken",
    "query_router_accuracy",
)


def retrieve_for_pipeline(
    lab: LocalKnowledgeLab,
    *,
    query: str,
    pipeline: str,
    retrieval_limit: int,
    strict_filters: EvaluationRouterDecisionOutput | None = None,
    reranker: ChunkReranker | None = None,
    rerank_retention_fraction: float = 0.15,
    topic_reranker_max_ratio: float = 0.7,
) -> list[LocalChunk]:
    """Run exactly one named local retrieval pipeline against the frozen index."""
    if retrieval_limit < 1:
        raise ValueError("retrieval_limit_must_be_positive")
    if pipeline == QA_HYBRID_PIPELINE:
        return _hybrid_candidates(lab, prompt=query, limit=retrieval_limit)
    if pipeline == SEMANTIC_CLUSTER_PIPELINE:
        return lab.context(
            query,
            cluster_similarity_threshold=0.65,
            chunk_similarity_threshold=0.70,
            reranker=reranker,
            rerank_retention_fraction=rerank_retention_fraction,
        )[:retrieval_limit]
    if pipeline == BROAD_DOCUMENT_PIPELINE:
        return _broad_document_candidates(
            lab,
            query=query,
            topics=tuple(strict_filters.topics) if strict_filters else (),
            retrieval_limit=retrieval_limit,
            reranker=reranker,
            rerank_retention_fraction=rerank_retention_fraction,
        )
    if pipeline == TOPIC_HYBRID_PIPELINE:
        return _topic_hybrid_candidates(
            lab,
            query=query,
            topics=tuple(strict_filters.topics) if strict_filters else (),
            retrieval_limit=10,
            reranker=reranker,
            reranker_max_ratio=topic_reranker_max_ratio,
        )
    if pipeline == STRICT_METADATA_PIPELINE:
        if strict_filters is None:
            raise ValueError("strict_metadata_requires_llm_filters")
        return lab.strict_metadata_context(
            query,
            source_paths=None,
            document_title=strict_filters.document_title,
            section_topic=strict_filters.section_topic,
            has_equation=strict_filters.has_equation,
            has_table=strict_filters.has_table,
            reranker=reranker,
            rerank_retention_fraction=rerank_retention_fraction,
        )[:retrieval_limit]
    raise ValueError(f"unsupported_retrieval_pipeline:{pipeline}")


def validate_rows(
    rows: Iterable[dict[str, str]],
    *,
    known_chunk_ids: set[str],
) -> list[dict[str, str]]:
    """Validate immutable gold rows before loading or evaluating any case."""
    validated: list[dict[str, str]] = []
    task_ids: set[str] = set()
    for row in rows:
        task_id = _required(row, "task_id")
        if task_id in task_ids:
            raise ValueError(f"duplicate_task_id:{task_id}")
        task_ids.add(task_id)
        _required(row, "query")
        pipeline = _required(row, "retrieval_pipeline_to_be_used")
        if pipeline not in RETRIEVAL_PIPELINES:
            raise ValueError(f"unsupported_retrieval_pipeline:{task_id}:{pipeline}")
        router = _required(row, "query_router_used")
        if router not in QUERY_ROUTERS:
            raise ValueError(f"unsupported_query_router:{task_id}:{router}")
        expected = _json_chunk_ids(row, "expected_chunks")
        if len(expected) != len(set(expected)):
            raise ValueError(f"duplicate_expected_chunk:{task_id}")
        unknown = set(expected) - known_chunk_ids
        if unknown:
            raise ValueError(f"unknown_expected_chunk:{task_id}:{','.join(sorted(unknown))}")
        try:
            expected_count = int(_required(row, "expected_chunk_count"))
        except ValueError as error:
            raise ValueError(f"invalid_expected_chunk_count:{task_id}") from error
        if expected_count != len(expected):
            raise ValueError(f"expected_chunk_count_mismatch:{task_id}")
        empty_placeholders = {
            "retrieved_chunks": "[]",
            "retrieved_chunk_count": "0",
            "missing_chunks": "[]",
            "missing_chunk_count": "0",
        }
        for field in OBSERVED_FIELDS:
            value = row.get(field, "").strip()
            if field in empty_placeholders:
                if value and value != empty_placeholders[field]:
                    raise ValueError(f"gold_dataset_observed_field_not_empty:{task_id}:{field}")
            elif value:
                raise ValueError(f"gold_dataset_observed_field_not_empty:{task_id}:{field}")
        validated.append(dict(row))
    if not validated:
        raise ValueError("dataset_must_contain_rows")
    return validated


def evaluate_rows(
    lab: LocalKnowledgeLab,
    rows: Iterable[dict[str, str]],
    *,
    decisions: Mapping[str, EvaluationRouterDecisionOutput],
    retrieval_limit: int | None = None,
    reranker: ChunkReranker | None = None,
    rerank_retention_fraction: float = 0.15,
    topic_reranker_max_ratio: float = 0.7,
) -> list[dict[str, str]]:
    """Evaluate provider-routed queries with each decision's actual pipeline."""
    if retrieval_limit is not None and retrieval_limit < 1:
        raise ValueError("retrieval_limit_must_be_positive")
    if not 0 < rerank_retention_fraction <= 1:
        raise ValueError("rerank_retention_fraction_must_be_between_zero_and_one")
    results: list[dict[str, str]] = []
    for row in rows:
        task_id = _required(row, "task_id")
        query = _required(row, "query")
        expected = _json_chunk_ids(row, "expected_chunks")
        expected_router = _required(row, "query_router_used")
        decision = decisions.get(task_id)
        if decision is None:
            decision = _fallback_decision(row, reason="missing_decision")
        dataset_topics = _row_topics(row)
        if dataset_topics and not decision.topics:
            decision = decision.model_copy(update={"topics": dataset_topics})
        pipeline = decision.retrieval_pipeline_taken
        case_limit = retrieval_limit or max(DEFAULT_RETRIEVAL_LIMIT, len(expected))
        try:
            retrieved = retrieve_for_pipeline(
                lab,
                query=query,
                pipeline=pipeline,
                retrieval_limit=case_limit,
                strict_filters=decision,
                reranker=reranker,
                rerank_retention_fraction=rerank_retention_fraction,
                topic_reranker_max_ratio=topic_reranker_max_ratio,
            )
        except Exception as error:
            logger.warning(
                "Router row retrieval failed scope=system operation_id=router_retrieval_evaluation "
                "task_id=%s error_type=%s",
                task_id,
                type(error).__name__,
            )
            retrieved = []
        retrieved_ids = [chunk.id for chunk in retrieved]
        expected_set = set(expected)
        retrieved_set = set(retrieved_ids)
        matched_count = len(expected_set & retrieved_set)
        missing = [chunk_id for chunk_id in expected if chunk_id not in retrieved_set]
        precision = (
            matched_count / len(retrieved_ids)
            if retrieved_ids
            else (1.0 if not expected else 0.0)
        )
        recall = matched_count / len(expected) if expected else 1.0
        result = dict(row)
        result.update(
            {
                "retrieved_chunks": json.dumps(retrieved_ids),
                "retrieved_chunk_count": str(len(retrieved_ids)),
                "missing_chunks": json.dumps(missing),
                "missing_chunk_count": str(len(missing)),
                "precision": f"{precision:.6f}",
                "recall": f"{recall:.6f}",
                "query_router_taken": decision.query_router_taken,
                "retrieval_pipeline_taken": pipeline,
                "query_router_accuracy": "1.000000"
                if decision.query_router_taken == expected_router
                else "0.000000",
            }
        )
        results.append(result)
    logger.info(
        "Router retrieval dataset evaluated scope=system operation_id=router_retrieval_evaluation "
        "case_count=%s",
        len(results),
    )
    return results


async def classify_rows(
    provider: GenerativeAiProvider,
    rows: list[dict[str, str]],
    *,
    batch_size: int,
) -> dict[str, EvaluationRouterDecisionOutput]:
    """Classify cases while isolating provider and validation failures per row."""
    if batch_size < 1:
        raise ValueError("router_batch_size_must_be_positive")
    decisions: dict[str, EvaluationRouterDecisionOutput] = {}
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        try:
            result = await provider.generate(
                prompt=json.dumps(
                    {
                        "cases": [
                            {"task_id": row["task_id"], "query": row["query"]}
                            for row in batch
                        ],
                    },
                    ensure_ascii=False,
                ),
                route=AssistantRoute.EVALUATION_RETRIEVAL_ROUTER,
                sources=[],
                instructions=[],
                safety_identifier="local-router-evaluation",
                allow_general_knowledge=False,
                max_completion_tokens=max(512, len(batch) * 180),
            )
            output = EvaluationRouterBatchOutput.model_validate_json(result.answer or "")
        except Exception as error:
            for row in batch:
                decisions[row["task_id"]] = _fallback_decision(
                    row, reason=type(error).__name__
                )
            logger.warning(
                "Router batch fallback used scope=system operation_id=router_retrieval_evaluation "
                "batch_start=%s batch_size=%s error_type=%s",
                start,
                len(batch),
                type(error).__name__,
            )
            continue
        expected_ids = {row["task_id"] for row in batch}
        seen_ids: set[str] = set()
        for decision in output.decisions:
            if decision.task_id not in expected_ids or decision.task_id in seen_ids:
                logger.warning(
                    "Router decision ignored scope=system operation_id=router_retrieval_evaluation "
                    "task_id=%s reason=unexpected_or_duplicate_task",
                    decision.task_id,
                )
                continue
            seen_ids.add(decision.task_id)
            try:
                _validate_llm_decision(decision)
            except Exception as error:
                decisions[decision.task_id] = _fallback_decision(
                    next(row for row in batch if row["task_id"] == decision.task_id),
                    reason=type(error).__name__,
                )
                continue
            decisions[decision.task_id] = decision
        for row in batch:
            if row["task_id"] not in decisions:
                decisions[row["task_id"]] = _fallback_decision(
                    row, reason="missing_or_invalid_decision"
                )
    logger.info(
        "Router batches classified scope=system operation_id=router_retrieval_evaluation "
        "case_count=%s batch_size=%s",
        len(rows),
        batch_size,
    )
    return decisions


class ReplayRouterProvider:
    """Replay router decisions captured in a local response artifact."""

    provider_name = "replay"
    model = "saved-response"

    def __init__(self, decisions: Mapping[str, EvaluationRouterDecisionOutput]) -> None:
        self.decisions = dict(decisions)

    async def generate(self, **kwargs: Any) -> GeneratedResult:
        try:
            request = json.loads(str(kwargs["prompt"]))
            task_ids = [str(case["task_id"]) for case in request["cases"]]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid_router_replay_request") from error
        missing = [task_id for task_id in task_ids if task_id not in self.decisions]
        if missing:
            raise ValueError(f"router_replay_missing_task_ids:{','.join(missing)}")
        output = EvaluationRouterBatchOutput(
            kind="answer",
            answer=None,
            citations=[],
            proposal=None,
            decisions=[self.decisions[task_id] for task_id in task_ids],
        )
        return GeneratedResult(kind="answer", answer=output.model_dump_json())


def load_replay_router_provider(path: Path) -> ReplayRouterProvider:
    """Load router decisions from a response JSON or transcript JSONL artifact."""
    if path.suffix == ".jsonl":
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload if isinstance(payload, list) else [payload]

    decisions: dict[str, EvaluationRouterDecisionOutput] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("invalid_router_replay_artifact")
        response = record.get("response", record)
        answer = _replay_response_answer(response)
        if answer is None:
            continue
        try:
                payload = json.loads(answer)
                if isinstance(payload, dict) and "kind" not in payload:
                    payload = {
                        "kind": "answer",
                        "answer": None,
                        "citations": [],
                        "proposal": None,
                        **payload,
                    }
                output = EvaluationRouterBatchOutput.model_validate(payload)
        except ValueError as error:
            raise ValueError("invalid_router_replay_response") from error
        for decision in output.decisions:
            if decision.task_id in decisions:
                raise ValueError(f"duplicate_router_replay_task_id:{decision.task_id}")
            decisions[decision.task_id] = decision
    if not decisions:
        raise ValueError("router_replay_artifact_has_no_decisions")
    return ReplayRouterProvider(decisions)


def _replay_response_answer(response: Any) -> str | None:
    """Extract structured answer text from raw OpenAI-compatible response data."""
    if not isinstance(response, dict):
        return None
    answer = response.get("answer")
    if isinstance(answer, str):
        return answer
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    return content if isinstance(content, str) else None


async def evaluate_dataset(
    *,
    dataset_path: Path,
    knowledge_base_path: Path,
    chunk_catalog_path: Path,
    output_path: Path,
    encoder: EmbeddingEncoder,
    provider: GenerativeAiProvider,
    retrieval_limit: int | None = None,
    router_batch_size: int = 12,
    debug_output_path: Path | None = None,
    reranker: ChunkReranker | None = None,
    rerank_retention_fraction: float = 0.15,
    topic_reranker_max_ratio: float = 0.7,
) -> list[dict[str, str]]:
    """Load, validate, evaluate, and atomically write the router dataset."""
    if dataset_path.resolve() == output_path.resolve():
        raise ValueError("evaluation_output_must_be_separate_from_gold_dataset")
    with dataset_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _validate_headers(reader.fieldnames)
        rows = validate_rows(list(reader), known_chunk_ids=_catalog_chunk_ids(chunk_catalog_path))
        fieldnames = list(reader.fieldnames or DATASET_FIELDS)
        fieldnames.extend(field for field in OBSERVED_FIELDS if field not in fieldnames)
    lab = LocalKnowledgeLab.load_knowledge_base(
        knowledge_base_path,
        encoder=encoder,
        card_provider=None,  # type: ignore[arg-type]  # Evaluation never generates cards.
    )
    knowledge_base_ids = {chunk.id for chunk in lab.chunks}
    for row in rows:
        unknown = set(_json_chunk_ids(row, "expected_chunks")) - knowledge_base_ids
        if unknown:
            raise ValueError(
                "expected_chunks_missing_from_knowledge_base:"
                f"{row['task_id']}:{','.join(sorted(unknown))}"
            )
    decisions = await classify_rows(
        provider,
        rows,
        batch_size=router_batch_size,
    )
    results = evaluate_rows(
        lab,
        rows,
        decisions=decisions,
        retrieval_limit=retrieval_limit,
        reranker=reranker,
        rerank_retention_fraction=rerank_retention_fraction,
        topic_reranker_max_ratio=topic_reranker_max_ratio,
    )
    _write_results(output_path, results, fieldnames)
    if debug_output_path is not None:
        chunks_by_id = {chunk.id: chunk for chunk in lab.chunks}
        debug_rows = [
            {
                "task_id": row["task_id"],
                "prompt": row["query"],
                "prompt_intent": row["query_router_taken"],
                "expected_chunks": row["expected_chunks"],
            }
            for row in results
        ]
        retrieved_overrides = {
            row["task_id"]: [
                chunks_by_id[chunk_id]
                for chunk_id in _json_chunk_ids(row, "retrieved_chunks")
                if chunk_id in chunks_by_id
            ]
            for row in results
        }
        pipeline_overrides = {
            row["task_id"]: row["retrieval_pipeline_taken"] for row in results
        }
        write_debug_report(
            debug_output_path,
            build_debug_cases(
                lab,
                debug_rows,
                retrieved_overrides=retrieved_overrides,
                algorithm_overrides=pipeline_overrides,
            ),
        )
    return results


def _broad_document_candidates(
    lab: LocalKnowledgeLab,
    *,
    query: str,
    topics: tuple[str, ...],
    retrieval_limit: int,
    reranker: ChunkReranker | None,
    rerank_retention_fraction: float,
) -> list[LocalChunk]:
    candidates = [chunk for chunk in lab.chunks if chunk.importance != "boilerplate"]
    query_text = " ".join(topic for topic in topics if topic.strip())
    if query_text:
        metadata = [
            " ".join((*chunk.topics, chunk.section_topic, chunk.document_title, chunk.source_name))
            for chunk in candidates
        ]
        scores = _bm25_scores(query_text, metadata)
        matched = [chunk for chunk, score in zip(candidates, scores, strict=True) if score > 0]
        if matched:
            candidates = matched
    selected = _rerank_local(
        candidates,
        query=query,
        reranker=reranker,
        retention_fraction=1.0,
    )
    return selected[:retrieval_limit]


def _topic_hybrid_candidates(
    lab: LocalKnowledgeLab,
    *,
    query: str,
    topics: tuple[str, ...],
    retrieval_limit: int,
    reranker: ChunkReranker | None,
    reranker_max_ratio: float,
) -> list[LocalChunk]:
    candidates = [chunk for chunk in lab.chunks if chunk.importance != "boilerplate"]
    topic_query = " ".join(topic for topic in topics if topic.strip()) or query
    lexical_scores = _bm25_scores(
        topic_query,
        [" ".join(chunk.topics or chunk.section_path) for chunk in candidates],
    )
    lexical = sorted(
        ((score, index) for index, score in enumerate(lexical_scores) if score > 0),
        reverse=True,
    )[:20]
    query_vector = tuple(lab.encoder.encode(query))
    semantic = sorted(
        ((
            _cosine(query_vector, tuple(chunk.vector)),
            index,
        ) for index, chunk in enumerate(candidates)),
        reverse=True,
    )[:20]
    ranks: dict[int, float] = {}
    for ranked in (lexical, semantic):
        for rank, (_, index) in enumerate(ranked, start=1):
            ranks[index] = ranks.get(index, 0.0) + 1 / (60 + rank)
    fused = [candidates[index] for index in sorted(ranks, key=ranks.__getitem__, reverse=True)]
    if reranker is not None and fused:
        scored = list(
            zip(reranker.score(query, [_reranker_text(chunk) for chunk in fused]), fused, strict=True)
        )
        fused = _filter_topic_reranked(
            [score for score, _ in scored],
            [chunk for _, chunk in scored],
            max_ratio=reranker_max_ratio,
        )
    return fused


def _rerank_local(
    candidates: list[LocalChunk],
    *,
    query: str,
    reranker: ChunkReranker | None,
    retention_fraction: float,
) -> list[LocalChunk]:
    if reranker is None or not candidates:
        return candidates
    scores = reranker.score(query, [_reranker_text(chunk) for chunk in candidates])
    ordered = [
        chunk
        for _, chunk in sorted(zip(scores, candidates, strict=True), key=lambda pair: pair[0], reverse=True)
    ]
    return ordered[: math.ceil(len(ordered) * retention_fraction)]


def _reranker_text(chunk: LocalChunk) -> str:
    """Give the cross-encoder local card metadata plus chunk evidence."""
    heading = chunk.section_topic or " > ".join(chunk.section_path)
    topics = ", ".join(chunk.topics)
    return (
        f"Heading: {heading}\n"
        f"Topics: {topics}\n"
        f"Description: {chunk.description}\n"
        f"Chunk: {chunk.text}"
    )


def _filter_topic_reranked(
    scores: list[float],
    candidates: list[LocalChunk],
    *,
    max_ratio: float,
) -> list[LocalChunk]:
    scored = sorted(zip(scores, candidates, strict=True), key=lambda value: value[0], reverse=True)
    if not scored:
        return []
    cutoff = scored[0][0] * max_ratio
    return [candidate for score, candidate in scored if score >= cutoff]


def _bm25_scores(query: str, texts: list[str]) -> list[float]:
    terms = re.findall(r"[\w]+", query.casefold())
    documents = [re.findall(r"[\w]+", text.casefold()) for text in texts]
    if not terms or not documents:
        return [0.0] * len(texts)
    average_length = sum(len(document) for document in documents) / len(documents) or 1.0
    scores: list[float] = []
    for document in documents:
        score = 0.0
        for term in set(terms):
            frequency = document.count(term)
            document_frequency = sum(term in candidate for candidate in documents)
            inverse_frequency = math.log(1 + (len(documents) - document_frequency + 0.5) / (document_frequency + 0.5))
            denominator = frequency + 1.2 * (1 - 0.75 + 0.75 * len(document) / average_length)
            score += inverse_frequency * frequency * 2.2 / denominator if denominator else 0.0
        scores.append(score)
    return scores


def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if not left or len(left) != len(right):
        return -1.0
    denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(
        sum(value * value for value in right)
    )
    return sum(a * b for a, b in zip(left, right, strict=True)) / denominator if denominator else -1.0


def _validate_llm_decision(decision: EvaluationRouterDecisionOutput) -> None:
    """Validate route/filter combinations without exposing index metadata."""
    if decision.query_router_taken == ANSWER_FROM_NOTES_ROUTER:
        if decision.retrieval_pipeline_taken != QA_HYBRID_PIPELINE:
            raise ValueError("llm_answer_route_requires_qa_hybrid")
    elif decision.retrieval_pipeline_taken == QA_HYBRID_PIPELINE:
        raise ValueError("llm_create_route_requires_create_pipeline")


def _fallback_decision(row: Mapping[str, str], *, reason: str) -> EvaluationRouterDecisionOutput:
    """Return a visibly incorrect but usable decision after an isolated failure."""
    expected_router = _required(row, "query_router_used")
    fallback_router = (
        CREATE_NOTE_ROUTER
        if expected_router == ANSWER_FROM_NOTES_ROUTER
        else ANSWER_FROM_NOTES_ROUTER
    )
    task_id = _required(row, "task_id")
    logger.warning(
        "Router decision fallback used scope=system operation_id=router_retrieval_evaluation "
        "task_id=%s reason=%s",
        task_id,
        reason,
    )
    return EvaluationRouterDecisionOutput(
        task_id=task_id,
        query_router_taken=fallback_router,
        retrieval_pipeline_taken=_required(row, "retrieval_pipeline_to_be_used"),
        document_title=None,
        section_topic=None,
        has_equation=False,
        has_table=False,
        topics=_row_topics(row),
    )


def _row_topics(row: Mapping[str, str]) -> list[str]:
    raw = row.get("topics", "").strip()
    if not raw:
        return []
    try:
        values = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid_topics:{row.get('task_id', '')}") from error
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"invalid_topics:{row.get('task_id', '')}")
    return [value.strip() for value in values if value.strip()][:5]


def _catalog_chunk_ids(path: Path) -> set[str]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if "chunk_id" not in (reader.fieldnames or ()):
            raise ValueError("chunk_catalog_missing_chunk_id")
        ids = {row["chunk_id"].strip() for row in reader if row.get("chunk_id", "").strip()}
    if not ids:
        raise ValueError("chunk_catalog_empty")
    return ids


def _json_chunk_ids(row: dict[str, str], field: str) -> list[str]:
    raw = _required(row, field)
    try:
        values: Any = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid_{field}:{row.get('task_id', '')}") from error
    if not isinstance(values, list) or not all(
        isinstance(value, str) and value for value in values
    ):
        raise ValueError(f"invalid_{field}:{row.get('task_id', '')}")
    return values


def _required(row: dict[str, str], field: str) -> str:
    value = row.get(field, "").strip()
    if not value:
        raise ValueError(f"missing_{field}:{row.get('task_id', '')}")
    return value


def _validate_headers(fieldnames: list[str] | None) -> None:
    missing = set(DATASET_FIELDS) - set(fieldnames or ())
    if missing:
        raise ValueError(f"dataset_missing_columns:{','.join(sorted(missing))}")


def _write_results(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        temporary_path = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def main() -> None:
    raise SystemExit(
        "Use `python -m ai_notes.local_lab evaluate` so evaluation router calls remain "
        "approval-gated and use configured provider credentials."
    )


if __name__ == "__main__":
    main()
