"""Evaluate the current broad-document and topic-hybrid retrieval paths."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for source_root in (PROJECT_ROOT / "apps/api/src", PROJECT_ROOT / "packages/ai_kit/src"):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from ai_kit.embeddings import EmbeddingEncoder, SentenceTransformerEmbeddingEncoder
from ai_notes.local_lab import LocalChunk, LocalKnowledgeLab
from ai_notes.services.retrieval import rank_local_hybrid_candidates

logger = logging.getLogger(__name__)

CREATE_NOTE_INTENTS = frozenset({"create_note"})
HYBRID_INTENTS = frozenset({"q/a", "qa", "retrieval"})
TOPIC_HYBRID_MODE = "topic_hybrid"
QA_HYBRID_MODE = "qa_hybrid"
HYBRID_COSINE_THRESHOLD_DISABLED: float | None = None
SEMANTIC_RRF_WEIGHT = 0.75
TOPIC_LEXICAL_RRF_WEIGHT = 0.25
RRF_K = 60
RESULT_COLUMNS = (
    "retrieval_algorithm",
    "retrieved_chunks",
    "expected_chunk_count",
    "expected_retrieved_chunks",
    "expected_retrieved_count",
    "missing_expected_chunks",
    "missing_expected_count",
    "extra_retrieved_chunks",
    "extra_retrieved_count",
    "recall",
    "precision",
)


def retrieve_for_intent(
    lab: LocalKnowledgeLab,
    *,
    prompt: str,
    prompt_intent: str,
    retrieval_limit: int,
    topics: tuple[str, ...] = (),
    create_mode: str = TOPIC_HYBRID_MODE,
    hybrid_cosine_threshold: float | None = HYBRID_COSINE_THRESHOLD_DISABLED,
    hybrid_post_rerank_cosine_threshold: float | None = HYBRID_COSINE_THRESHOLD_DISABLED,
) -> tuple[str, list[LocalChunk]]:
    """Route a golden-set prompt through the current retrieval strategy."""
    if create_mode != TOPIC_HYBRID_MODE:
        raise ValueError(f"unsupported_create_mode:{create_mode}")
    intent = prompt_intent.strip().casefold()
    if intent in CREATE_NOTE_INTENTS:
        return TOPIC_HYBRID_MODE, _topic_aware_create_candidates(
            lab, prompt=prompt, topics=topics, limit=retrieval_limit
        )
    if intent in HYBRID_INTENTS:
        query_vector = tuple(lab.encoder.encode(prompt))
        candidates = [
            chunk
            for chunk in lab.chunks
            if hybrid_cosine_threshold is None
            or _cosine(query_vector, tuple(chunk.vector)) >= hybrid_cosine_threshold
        ]
        ranked = rank_local_hybrid_candidates(
            [(chunk.id, chunk.text, tuple(chunk.vector), chunk) for chunk in candidates],
            prompt=prompt,
            encoder=lab.encoder,
            limit=retrieval_limit,
        )
        if hybrid_post_rerank_cosine_threshold is not None:
            ranked = [
                chunk
                for chunk in ranked
                if _cosine(query_vector, tuple(chunk.vector)) >= hybrid_post_rerank_cosine_threshold
            ]
        return QA_HYBRID_MODE, ranked
    raise ValueError(f"unsupported_prompt_intent:{prompt_intent}")


def _topic_aware_create_candidates(
    lab: LocalKnowledgeLab,
    *,
    prompt: str,
    topics: tuple[str, ...],
    limit: int | None = None,
) -> list[LocalChunk]:
    """Rank non-boilerplate chunks with semantic and topic/card evidence."""
    candidates = [chunk for chunk in lab.chunks if chunk.importance != "boilerplate"]
    ranked = _rank_topic_hybrid(candidates, query=prompt, topics=topics, encoder=lab.encoder)
    return ranked if limit is None else ranked[:limit]


def _rank_topic_hybrid(
    chunks: list[LocalChunk],
    *,
    query: str,
    topics: tuple[str, ...],
    encoder: EmbeddingEncoder,
) -> list[LocalChunk]:
    if not chunks:
        return []
    query_vector = tuple(encoder.encode(query))
    semantic = sorted(chunks, key=lambda chunk: _cosine(query_vector, tuple(chunk.vector)), reverse=True)
    ranks = {chunk.id: SEMANTIC_RRF_WEIGHT / (RRF_K + rank) for rank, chunk in enumerate(semantic, start=1)}
    topic_terms = _topic_terms(topics)
    lexical = sorted(
        (chunk for chunk in chunks if _topic_overlap(topic_terms, chunk) > 0),
        key=lambda chunk: _topic_overlap(topic_terms, chunk),
        reverse=True,
    )
    for rank, chunk in enumerate(lexical, start=1):
        ranks[chunk.id] += TOPIC_LEXICAL_RRF_WEIGHT / (RRF_K + rank)
    return sorted(chunks, key=lambda chunk: ranks[chunk.id], reverse=True)


def _topic_terms(topics: tuple[str, ...]) -> set[str]:
    return {term for topic in topics for term in topic.casefold().replace("-", " ").split() if len(term) > 2}


def _topic_overlap(topic_terms: set[str], chunk: LocalChunk) -> int:
    if not topic_terms:
        return 0
    card_terms = set(
        (chunk.description + " " + " ".join(chunk.section_path) + " " + " ".join(chunk.topics))
        .casefold()
        .replace("-", " ")
        .split()
    )
    return len(topic_terms & card_terms)


def evaluate_rows(
    lab: LocalKnowledgeLab,
    rows: Iterable[dict[str, str]],
    *,
    retrieval_limit: int = 8,
    create_mode: str = TOPIC_HYBRID_MODE,
    hybrid_cosine_threshold: float | None = HYBRID_COSINE_THRESHOLD_DISABLED,
    hybrid_post_rerank_cosine_threshold: float | None = HYBRID_COSINE_THRESHOLD_DISABLED,
) -> list[dict[str, str]]:
    if retrieval_limit < 1:
        raise ValueError("retrieval_limit_must_be_positive")
    results: list[dict[str, str]] = []
    for row in rows:
        expected = _expected_chunk_ids(row)
        algorithm, retrieved = retrieve_for_intent(
            lab,
            prompt=_required(row, "prompt"),
            prompt_intent=_required(row, "prompt_intent"),
            retrieval_limit=retrieval_limit,
            topics=_topics(row),
            create_mode=create_mode,
            hybrid_cosine_threshold=hybrid_cosine_threshold,
            hybrid_post_rerank_cosine_threshold=hybrid_post_rerank_cosine_threshold,
        )
        retrieved_ids = [chunk.id for chunk in retrieved]
        expected_set, retrieved_set = set(expected), set(retrieved_ids)
        matched = [chunk_id for chunk_id in expected if chunk_id in retrieved_set]
        missing = [chunk_id for chunk_id in expected if chunk_id not in retrieved_set]
        extras = [chunk_id for chunk_id in retrieved_ids if chunk_id not in expected_set]
        precision = len(matched) / len(retrieved_ids) if retrieved_ids else (1.0 if not expected else 0.0)
        result = dict(row)
        result.update(
            {
                "retrieval_algorithm": algorithm,
                "retrieved_chunks": json.dumps(retrieved_ids),
                "expected_chunk_count": str(len(expected)),
                "expected_retrieved_chunks": json.dumps(matched),
                "expected_retrieved_count": str(len(matched)),
                "missing_expected_chunks": json.dumps(missing),
                "missing_expected_count": str(len(missing)),
                "extra_retrieved_chunks": json.dumps(extras),
                "extra_retrieved_count": str(len(extras)),
                "recall": f"{len(matched) / len(expected):.6f}" if expected else "1.000000",
                "precision": f"{precision:.6f}",
            }
        )
        results.append(result)
    logger.info(
        "Golden retrieval evaluated scope=system operation_id=retrieval_evaluation case_count=%s",
        len(results),
    )
    return results


def evaluate_dataset(
    *,
    dataset_path: Path,
    knowledge_base_path: Path,
    output_path: Path,
    encoder: EmbeddingEncoder,
    retrieval_limit: int = 8,
    debug_output_path: Path | None = None,
    rebuilt_knowledge_base_output_path: Path | None = None,
    create_mode: str = TOPIC_HYBRID_MODE,
    hybrid_cosine_threshold: float | None = HYBRID_COSINE_THRESHOLD_DISABLED,
    hybrid_post_rerank_cosine_threshold: float | None = HYBRID_COSINE_THRESHOLD_DISABLED,
) -> list[dict[str, str]]:
    """Load a local index, evaluate the dataset, and write results atomically."""
    with dataset_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _validate_headers(reader.fieldnames)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or ())
    lab = LocalKnowledgeLab.load_knowledge_base(
        knowledge_base_path,
        encoder=encoder,
        card_provider=None,  # type: ignore[arg-type]
    )
    if rebuilt_knowledge_base_output_path is not None:
        lab.write_knowledge_base(rebuilt_knowledge_base_output_path)
    results = evaluate_rows(
        lab,
        rows,
        retrieval_limit=retrieval_limit,
        create_mode=create_mode,
        hybrid_cosine_threshold=hybrid_cosine_threshold,
        hybrid_post_rerank_cosine_threshold=hybrid_post_rerank_cosine_threshold,
    )
    result_fields = fieldnames + [column for column in RESULT_COLUMNS if column not in fieldnames]
    _write_results(output_path, results, result_fields)
    if debug_output_path is not None:
        write_debug_report(debug_output_path, build_debug_cases(lab, rows, retrieval_limit=retrieval_limit))
    return results


def build_debug_cases(
    lab: LocalKnowledgeLab,
    rows: Iterable[dict[str, str]],
    *,
    retrieval_limit: int = 8,
    retrieved_overrides: Mapping[str, list[LocalChunk]] | None = None,
    algorithm_overrides: Mapping[str, str] | None = None,
) -> list[dict[str, object]]:
    """Build candidate-level diagnostics for the static retrieval debugger."""
    chunks_by_id = {chunk.id: chunk for chunk in lab.chunks}
    cases: list[dict[str, object]] = []
    for row in rows:
        prompt = row.get("prompt", row.get("query", "")).strip()
        if not prompt:
            raise ValueError(f"missing_prompt:{row.get('task_id', '')}")
        expected = _expected_chunk_ids(row)
        task_id = row.get("task_id", "Untitled")
        if retrieved_overrides is not None and task_id in retrieved_overrides:
            retrieved = retrieved_overrides[task_id]
            algorithm = (algorithm_overrides or {}).get(task_id, "dataset_pipeline")
        else:
            algorithm, retrieved = retrieve_for_intent(
                lab,
                prompt=prompt,
                prompt_intent=_required(row, "prompt_intent"),
                retrieval_limit=retrieval_limit,
                topics=_topics(row),
            )
        retrieved_ids = {chunk.id for chunk in retrieved}
        expected_ids = set(expected)
        try:
            query_vector = tuple(lab.encoder.encode(prompt))
        except Exception:  # noqa: BLE001
            query_vector = ()
        candidates = []
        for chunk in lab.chunks:
            candidates.append(
                {
                    "id": chunk.id,
                    "section": " > ".join(chunk.section_path) or "Untitled",
                    "description": chunk.description,
                    "importance": chunk.importance,
                    "similarity": round(_cosine(query_vector, tuple(chunk.vector)), 4),
                    "selected": chunk.id in retrieved_ids,
                    "expected": chunk.id in expected_ids,
                    "retrieved": chunk.id in retrieved_ids,
                    "missing": chunk.id in expected_ids and chunk.id not in retrieved_ids,
                    "extra": chunk.id in retrieved_ids and chunk.id not in expected_ids,
                }
            )
        for chunk_id in expected_ids - set(chunks_by_id):
            candidates.append(
                {
                    "id": chunk_id,
                    "section": "Missing from knowledge base",
                    "description": "Expected chunk is not present in the loaded corpus.",
                    "importance": "unknown",
                    "similarity": -1.0,
                    "selected": False,
                    "expected": True,
                    "retrieved": False,
                    "missing": True,
                    "extra": False,
                }
            )
        cases.append(
            {
                "task_id": task_id,
                "prompt": prompt,
                "intent": row.get("prompt_intent", row.get("query_router_used", "unknown")),
                "algorithm": algorithm,
                "expected_count": len(expected),
                "retrieved_count": len(retrieved),
                "expected_retrieved_count": len(expected_ids & retrieved_ids),
                "extra_count": len(retrieved_ids - expected_ids),
                "candidates": candidates,
            }
        )
    return cases


def write_debug_report(path: Path, cases: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(cases).replace("</", "<\\/")
    path.write_text(_debug_html(payload), encoding="utf-8")


def _debug_html(payload: str) -> str:
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Retrieval debugger</title><style>body{{margin:0;background:#101725;color:#e9eef8;font:16px system-ui,sans-serif}}main{{max-width:1200px;margin:auto;padding:1.25rem}}select{{width:100%;padding:.7rem;background:#0c1320;color:#fff;border:1px solid #52627f;border-radius:.4rem;font:inherit}}.summary{{display:flex;gap:.7rem;flex-wrap:wrap;margin:1rem 0}}.pill,.tag{{background:#263956;border-radius:.3rem;padding:.25rem .45rem}}.chunk{{border:1px solid #31405e;border-radius:.45rem;padding:.8rem;margin:.6rem 0;background:#172238}}.expected{{border:2px solid #3fb950}}.missing{{border:2px solid #f85149}}.extra{{border:2px solid #b77b23}}.meta{{display:flex;gap:.5rem;flex-wrap:wrap;font-size:.82rem;color:#b6c2d9;margin:.4rem 0}}</style></head><body><main><h1>Retrieval debugger</h1><select id="prompt"></select><section id="summary" class="summary"></section><div id="chunks"></div></main><script>
const cases={payload},select=document.querySelector('#prompt'),summary=document.querySelector('#summary'),chunks=document.querySelector('#chunks');
const text=(tag,value,klass='')=>{{const node=document.createElement(tag);node.textContent=value;if(klass)node.className=klass;return node}};
for(const item of cases){{const option=text('option',`${{item.task_id}} · ${{item.prompt}}`);option.value=item.task_id;select.append(option)}}
function render(){{const current=cases.find(item=>item.task_id===select.value)||cases[0];summary.replaceChildren();for(const value of [`${{current.intent}} · ${{current.algorithm}}`,`expected ${{current.expected_retrieved_count}}/${{current.expected_count}}`,`retrieved ${{current.retrieved_count}}`,`extras ${{current.extra_count}}`])summary.append(text('span',value,'pill'));chunks.replaceChildren();for(const chunk of current.candidates){{const card=text('article','','chunk');if(chunk.missing)card.classList.add('missing');else if(chunk.expected&&chunk.retrieved)card.classList.add('expected');else if(chunk.extra)card.classList.add('extra');card.append(text('strong',chunk.id));const meta=text('div','','meta');for(const value of [`similarity ${{chunk.similarity.toFixed(4)}}`,chunk.importance,chunk.section,chunk.retrieved?'retrieved':'not retrieved'])meta.append(text('span',value,'tag'));card.append(meta,text('div',chunk.description||'No description'));chunks.append(card)}}}}
select.onchange=render;render();</script></body></html>'''


def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if not left or len(left) != len(right):
        return -1.0
    denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(sum(value * value for value in right))
    return sum(a * b for a, b in zip(left, right, strict=True)) / denominator if denominator else -1.0


def _expected_chunk_ids(row: dict[str, str]) -> list[str]:
    try:
        values: Any = json.loads(_required(row, "expected_chunks"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid_expected_chunks:{row.get('task_id', '')}") from error
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"invalid_expected_chunks:{row.get('task_id', '')}")
    return values


def _topics(row: dict[str, str]) -> tuple[str, ...]:
    raw = row.get("topics", "").strip()
    if not raw:
        return ()
    try:
        values: Any = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid_topics:{row.get('task_id', '')}") from error
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"invalid_topics:{row.get('task_id', '')}")
    return tuple(value.strip() for value in values if value.strip())


def _required(row: dict[str, str], field: str) -> str:
    value = row.get(field, "").strip()
    if not value:
        raise ValueError(f"missing_{field}:{row.get('task_id', '')}")
    return value


def _validate_headers(fieldnames: list[str] | None) -> None:
    missing = {"prompt", "prompt_intent", "expected_chunks"} - set(fieldnames or ())
    if missing:
        raise ValueError(f"dataset_missing_columns:{','.join(sorted(missing))}")


def _write_results(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as handle:
        temporary_path = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate broad-document and topic-hybrid retrieval.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--knowledge-base", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--embedding-model", type=Path, default=Path(".local/models/huggingface/BAAI-bge-small-en-v1.5"))
    parser.add_argument("--retrieval-limit", type=int, default=8)
    parser.add_argument("--hybrid-cosine-threshold", type=float)
    parser.add_argument("--hybrid-post-rerank-cosine-threshold", type=float)
    parser.add_argument("--create-mode", choices=(TOPIC_HYBRID_MODE,), default=TOPIC_HYBRID_MODE)
    parser.add_argument("--debug-output", type=Path)
    parser.add_argument("--rebuilt-knowledge-base-output", type=Path)
    return parser


def main() -> None:
    args = _parser().parse_args()
    results = evaluate_dataset(
        dataset_path=args.dataset,
        knowledge_base_path=args.knowledge_base,
        output_path=args.output or args.dataset,
        encoder=SentenceTransformerEmbeddingEncoder(args.embedding_model),
        retrieval_limit=args.retrieval_limit,
        debug_output_path=args.debug_output,
        rebuilt_knowledge_base_output_path=args.rebuilt_knowledge_base_output,
        create_mode=args.create_mode,
        hybrid_cosine_threshold=args.hybrid_cosine_threshold,
        hybrid_post_rerank_cosine_threshold=args.hybrid_post_rerank_cosine_threshold,
    )
    matched = sum(int(row["expected_retrieved_count"]) for row in results)
    expected = sum(int(row["expected_chunk_count"]) for row in results)
    print(f"Evaluated {len(results)} prompts: retrieved {matched}/{expected} expected chunks.")


if __name__ == "__main__":
    main()
