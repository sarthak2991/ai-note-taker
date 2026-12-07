"""Evaluate update source-to-note mapping without provider calls."""

from __future__ import annotations

import csv
import json
import logging
import sys
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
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
from ai_notes.services.retrieval import RetrievedChunk, map_update_chunks

logger = logging.getLogger(__name__)

SUPPORTED_EVALUATION_TYPES = frozenset(
    {"chunk_mapping", "new_note_creation", "unmapped_chunk_handling"}
)


@dataclass(frozen=True)
class UpdateEvaluationContext:
    row: dict[str, Any]
    document_chunks: tuple[RetrievedChunk, ...]
    note_chunks: tuple[RetrievedChunk, ...]
    mappings: tuple[tuple[str, str], ...]
    unmapped_chunk_ids: tuple[str, ...]


def load_cases(path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Load and validate the frozen update dataset without mutating the gold file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not payload:
        raise ValueError("update_dataset_must_contain_cases")
    if limit is not None and limit < 1:
        raise ValueError("update_case_limit_must_be_positive")
    rows = payload[:limit] if limit is not None else payload
    seen: set[str] = set()
    required = {
        "task_id",
        "scenario",
        "query",
        "selected_documents",
        "selected_target_note",
        "additional_info",
        "expected_document_chunks",
        "expected_note_chunks",
        "expected_mappings",
        "expected_unmapped_chunks",
        "evaluation_type",
    }
    for row in rows:
        if not isinstance(row, dict) or not required <= set(row):
            raise ValueError("update_dataset_case_schema_invalid")
        task_id = str(row["task_id"])
        if task_id in seen:
            raise ValueError(f"duplicate_update_task_id:{task_id}")
        seen.add(task_id)
        if row["evaluation_type"] not in SUPPORTED_EVALUATION_TYPES:
            raise ValueError(f"unsupported_update_evaluation_type:{task_id}")
        for field in (
            "selected_documents",
            "expected_document_chunks",
            "expected_note_chunks",
            "expected_mappings",
            "expected_unmapped_chunks",
        ):
            if not isinstance(row[field], list):
                raise ValueError(f"update_dataset_field_must_be_list:{task_id}:{field}")
    return rows


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"csv_missing_header:{path}")
        return list(reader)


def _parse_json_list(raw: str, *, field: str) -> list[Any]:
    try:
        value = json.loads(raw or "[]")
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid_json_field:{field}") from error
    if not isinstance(value, list):
        raise ValueError(f"json_field_must_be_list:{field}")
    return value


def _int_or_none(value: str) -> int | None:
    return int(value) if value.strip() else None


def _section_path(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(" > ") if part.strip())


def _vector(value: str) -> tuple[float, ...]:
    parsed = _parse_json_list(value, field="vector_data")
    if not parsed or not all(isinstance(item, int | float) for item in parsed):
        raise ValueError("chunk_vector_missing_or_invalid")
    return tuple(float(item) for item in parsed)


def _catalog_chunk(
    row: Mapping[str, str],
    *,
    vector: tuple[float, ...],
    note: bool,
) -> RetrievedChunk:
    source_path = row.get("source_path", "target-note" if note else "unknown-source")
    chunk_id = row["chunk_id"]
    topics = tuple(str(item) for item in _parse_json_list(row.get("topics", "[]"), field="topics"))
    return RetrievedChunk(
        chunk_id=chunk_id,
        note_id="gold-target-note" if note else None,
        attachment_id=None if note else source_path,
        source_type="note" if note else "attachment",
        drive_file_id=source_path,
        name=Path(source_path).name or source_path,
        revision_id=row.get("model_revision") or "gold-evaluation",
        text=row.get("text", ""),
        section_path=_section_path(row.get("section_path", "")),
        line_start=_int_or_none(row.get("line_start", "")),
        line_end=_int_or_none(row.get("line_end", "")),
        embedding=vector,
        card_description=row.get("description", ""),
        card_topics=topics,
        card_section_topic=row.get("section_path", ""),
    )


def _knowledge_base_vectors(path: Path | None) -> dict[str, tuple[float, ...]]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    chunks = payload.get("chunks") if isinstance(payload, dict) else None
    if not isinstance(chunks, list):
        raise ValueError("knowledge_base_chunks_missing")
    vectors: dict[str, tuple[float, ...]] = {}
    for chunk in chunks:
        if isinstance(chunk, dict) and isinstance(chunk.get("id"), str):
            vector = chunk.get("vector")
            if isinstance(vector, list) and vector:
                vectors[chunk["id"]] = tuple(float(item) for item in vector)
    return vectors


def _encode_many(encoder: EmbeddingEncoder, texts: list[str]) -> tuple[tuple[float, ...], ...]:
    if not texts:
        return ()
    encode_many = getattr(encoder, "encode_many", None)
    if callable(encode_many):
        try:
            return tuple(
                tuple(float(item) for item in vector)
                for vector in encode_many(texts, batch_size=8)
            )
        except TypeError:
            return tuple(tuple(float(item) for item in vector) for vector in encode_many(texts))
    return tuple(tuple(float(item) for item in encoder.encode(text)) for text in texts)


def build_contexts(
    rows: Iterable[dict[str, Any]],
    *,
    document_catalog_path: Path,
    note_catalog_path: Path,
    knowledge_base_path: Path | None,
    encoder: EmbeddingEncoder,
) -> list[UpdateEvaluationContext]:
    """Build deterministic mapping contexts from frozen catalog rows."""
    document_rows = {row["chunk_id"]: row for row in _read_csv(document_catalog_path)}
    note_rows = {row["chunk_id"]: row for row in _read_csv(note_catalog_path)}
    kb_vectors = _knowledge_base_vectors(knowledge_base_path)
    needed_document_ids = {
        chunk_id
        for row in rows
        for chunk_id in (row.get("candidate_document_chunks") or row["expected_document_chunks"])
    }
    missing = sorted(needed_document_ids - document_rows.keys())
    if missing:
        raise ValueError(f"unknown_update_document_chunk:{','.join(missing)}")
    missing_note_ids = sorted(
        {
            chunk_id
            for row in rows
            for chunk_id in row["expected_note_chunks"]
        }
        - note_rows.keys()
    )
    if missing_note_ids:
        raise ValueError(f"unknown_update_note_chunk:{','.join(missing_note_ids)}")

    documents_needing_embeddings = [
        chunk_id
        for chunk_id in sorted(needed_document_ids)
        if chunk_id not in kb_vectors
    ]
    encoded = _encode_many(
        encoder,
        [document_rows[chunk_id].get("text", "") for chunk_id in documents_needing_embeddings],
    )
    document_vectors = dict(zip(documents_needing_embeddings, encoded, strict=True))
    document_vectors.update(
        {
            chunk_id: kb_vectors[chunk_id]
            for chunk_id in needed_document_ids
            if chunk_id in kb_vectors
        }
    )

    document_chunks = {
        chunk_id: _catalog_chunk(
            document_rows[chunk_id], vector=document_vectors[chunk_id], note=False
        )
        for chunk_id in needed_document_ids
    }
    note_chunks = {
        chunk_id: _catalog_chunk(
            note_rows[chunk_id], vector=_vector(note_rows[chunk_id]["vector_data"]), note=True
        )
        for chunk_id in note_rows
    }
    contexts: list[UpdateEvaluationContext] = []
    for row in rows:
        candidate_ids = list(
            row.get("candidate_document_chunks") or row["expected_document_chunks"]
        )
        note_ids = list(row["expected_note_chunks"])
        actual_chunks = tuple(document_chunks[chunk_id] for chunk_id in candidate_ids)
        target_chunks = tuple(note_chunks[chunk_id] for chunk_id in note_ids)
        mappings = tuple(
            (mapping.document_chunk.chunk_id, mapping.note_chunk.chunk_id)
            for mapping in map_update_chunks(list(actual_chunks), list(target_chunks))
        )
        mapped_ids = {document_id for document_id, _ in mappings}
        unmapped = tuple(chunk_id for chunk_id in candidate_ids if chunk_id not in mapped_ids)
        contexts.append(
            UpdateEvaluationContext(
                row=row,
                document_chunks=actual_chunks,
                note_chunks=target_chunks,
                mappings=mappings,
                unmapped_chunk_ids=unmapped,
            )
        )
    logger.info(
        "Update contexts built scope=system operation_id=update_evaluation case_count=%s",
        len(contexts),
    )
    return contexts


def _expected_mappings(row: Mapping[str, Any]) -> set[tuple[str, str]]:
    return {
        (document_id, mapping["note_chunk_id"])
        for mapping in row["expected_mappings"]
        for document_id in mapping.get("document_chunk_ids", [])
    }


def _write_results(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary_path = Path(handle.name)
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary_path.replace(path)


async def evaluate_dataset(
    *,
    dataset_path: Path,
    document_catalog_path: Path,
    note_catalog_path: Path,
    knowledge_base_path: Path | None,
    output_path: Path,
    encoder: EmbeddingEncoder,
    case_limit: int | None = None,
) -> list[dict[str, Any]]:
    """Evaluate source-to-note mappings using deterministic retrieval only."""
    if dataset_path.resolve() == output_path.resolve():
        raise ValueError("evaluation_output_must_be_separate_from_gold_dataset")
    rows = load_cases(dataset_path, limit=case_limit)
    contexts = build_contexts(
        rows,
        document_catalog_path=document_catalog_path,
        note_catalog_path=note_catalog_path,
        knowledge_base_path=knowledge_base_path,
        encoder=encoder,
    )
    results: list[dict[str, Any]] = []
    for context in contexts:
        row = context.row
        expected_pairs = _expected_mappings(row)
        expected_unmapped = set(row["expected_unmapped_chunks"])
        actual_pairs = set(context.mappings)
        result: dict[str, Any] = {
            "task_id": row["task_id"],
            "evaluation_type": row["evaluation_type"],
            "scenario": row["scenario"],
            "actual_mappings": [
                {"document_chunk_id": document_id, "note_chunk_id": note_id}
                for document_id, note_id in context.mappings
            ],
            "expected_mappings": row["expected_mappings"],
            "actual_unmapped_chunks": list(context.unmapped_chunk_ids),
            "expected_unmapped_chunks": row["expected_unmapped_chunks"],
            "mapping_match": actual_pairs == expected_pairs,
            "unmapped_match": set(context.unmapped_chunk_ids) == expected_unmapped,
        }
        results.append(result)
    payload = {
        "format_version": 1,
        "dataset": str(dataset_path),
        "case_count": len(results),
        "deterministic_case_count": len(results),
        "mapping_matches": sum(bool(row["mapping_match"]) for row in results),
        "unmapped_matches": sum(bool(row["unmapped_match"]) for row in results),
        "results": results,
    }
    _write_results(output_path, payload)
    logger.info(
        "Update evaluation completed scope=system operation_id=update_evaluation case_count=%s",
        len(results),
    )
    return results
