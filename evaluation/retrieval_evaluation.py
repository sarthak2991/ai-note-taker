"""Evaluate local retrieval against a golden CSV without provider or LLM calls."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for source_root in (
    PROJECT_ROOT / "apps/api/src",
    PROJECT_ROOT / "packages/ai_kit/src",
):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from ai_kit.documents import retrieval_text
from ai_kit.embeddings import EmbeddingEncoder, SentenceTransformerEmbeddingEncoder
from ai_notes.local_lab import LocalChunk, LocalKnowledgeLab
from ai_notes.services.retrieval import rank_local_hybrid_candidates

logger = logging.getLogger(__name__)

CREATE_NOTE_INTENTS = frozenset({"create_note"})
HYBRID_INTENTS = frozenset({"q/a", "qa", "retrieval"})
HYBRID_COSINE_THRESHOLD_DISABLED: float | None = None
EXPERIMENT_CLUSTER_SIMILARITY_THRESHOLD = 0.65
EXPERIMENT_CHUNK_SIMILARITY_THRESHOLD = 0.70
EXPERIMENT_TOPIC_SEMANTIC_RERANK_THRESHOLD = 0.70
SEMANTIC_RRF_WEIGHT = 0.75
TOPIC_LEXICAL_RRF_WEIGHT = 0.25
RRF_K = 60
PRODUCTION_CLUSTER_SEMANTIC_MODE = "production_cluster_semantic"
PRODUCTION_CLUSTER_SEMANTIC_LEXICAL_RERANK_MODE = (
    "production_cluster_semantic_lexical_rerank"
)
PRODUCTION_CLUSTER_SEMANTIC_TOPIC_LEXICAL_RERANK_MODE = (
    "production_cluster_semantic_topic_lexical_rerank"
)
PRODUCTION_CLUSTER_SEMANTIC_TOPIC_SEMANTIC_RERANK_MODE = (
    "production_cluster_semantic_topic_semantic_rerank"
)
PRODUCTION_CLUSTER_SEMANTIC_BM25_HYBRID_RERANK_MODE = (
    "production_cluster_semantic_bm25_hybrid_rerank"
)
PRODUCTION_CLUSTER_SEMANTIC_JACCARD_HYBRID_RERANK_MODE = (
    "production_cluster_semantic_jaccard_hybrid_rerank"
)
PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_LEXICAL_RERANK_MODE = (
    "production_cluster_semantic_raw_cosine_lexical_rerank"
)
PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_80_LEXICAL_20_RERANK_MODE = (
    "production_cluster_semantic_raw_cosine_80_lexical_20_rerank"
)
PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_RERANK_MODE = (
    "production_cluster_semantic_raw_cosine_rerank"
)
TOPIC_EXPERIMENT_MODE = "topic_experiment"
CREATE_LEXICAL_RERANK_WEIGHT = 0.60
CREATE_SEMANTIC_RERANK_WEIGHT = 0.40
CREATE_HYBRID_LEXICAL_WEIGHT = 0.20
CREATE_HYBRID_SEMANTIC_WEIGHT = 0.80
CREATE_HYBRID_RERANK_THRESHOLD = 0.55
BM25_K1 = 1.2
BM25_B = 0.75
LEXICAL_STOP_TERMS = frozenset(
    {"a", "an", "and", "create", "for", "in", "of", "on", "the", "to", "with"}
)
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
    create_mode: str = TOPIC_EXPERIMENT_MODE,
    cluster_similarity_threshold: float = EXPERIMENT_CLUSTER_SIMILARITY_THRESHOLD,
    chunk_similarity_threshold: float = EXPERIMENT_CHUNK_SIMILARITY_THRESHOLD,
    hybrid_cosine_threshold: float | None = HYBRID_COSINE_THRESHOLD_DISABLED,
    hybrid_post_rerank_cosine_threshold: float
    | None = HYBRID_COSINE_THRESHOLD_DISABLED,
    topic_semantic_rerank_threshold: float = EXPERIMENT_TOPIC_SEMANTIC_RERANK_THRESHOLD,
) -> tuple[str, list[LocalChunk]]:
    """Route a golden-set prompt through its matching retrieval experiment."""
    intent = prompt_intent.strip().casefold()
    if intent in CREATE_NOTE_INTENTS:
        if create_mode in {
            PRODUCTION_CLUSTER_SEMANTIC_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_LEXICAL_RERANK_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_TOPIC_LEXICAL_RERANK_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_TOPIC_SEMANTIC_RERANK_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_BM25_HYBRID_RERANK_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_JACCARD_HYBRID_RERANK_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_LEXICAL_RERANK_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_80_LEXICAL_20_RERANK_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_RERANK_MODE,
        }:
            selected = lab.context(
                prompt,
                cluster_similarity_threshold=cluster_similarity_threshold,
                chunk_similarity_threshold=chunk_similarity_threshold,
            )
            topic_labels = _selected_cluster_labels(
                lab,
                prompt=prompt,
                selected_chunks=selected,
                cluster_similarity_threshold=cluster_similarity_threshold,
            )
            if create_mode in {
                PRODUCTION_CLUSTER_SEMANTIC_LEXICAL_RERANK_MODE,
                PRODUCTION_CLUSTER_SEMANTIC_TOPIC_LEXICAL_RERANK_MODE,
            }:
                selected = _rerank_create_candidates(
                    selected,
                    prompt=prompt,
                    encoder=lab.encoder,
                    chunk_similarity_threshold=chunk_similarity_threshold,
                    lexical_query=" ".join((prompt, *topic_labels))
                    if create_mode
                    == PRODUCTION_CLUSTER_SEMANTIC_TOPIC_LEXICAL_RERANK_MODE
                    else prompt,
                )
            if create_mode in {
                PRODUCTION_CLUSTER_SEMANTIC_BM25_HYBRID_RERANK_MODE,
                PRODUCTION_CLUSTER_SEMANTIC_JACCARD_HYBRID_RERANK_MODE,
            }:
                selected = _rerank_create_candidates(
                    selected,
                    prompt=prompt,
                    encoder=lab.encoder,
                    chunk_similarity_threshold=chunk_similarity_threshold,
                    lexical_query=prompt,
                    lexical_strategy=(
                        "bm25"
                        if create_mode
                        == PRODUCTION_CLUSTER_SEMANTIC_BM25_HYBRID_RERANK_MODE
                        else "jaccard"
                    ),
                    lexical_weight=CREATE_HYBRID_LEXICAL_WEIGHT,
                    semantic_weight=CREATE_HYBRID_SEMANTIC_WEIGHT,
                    semantic_score_mode="raw_cosine",
                    hybrid_score_threshold=CREATE_HYBRID_RERANK_THRESHOLD,
                )
            if create_mode == PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_LEXICAL_RERANK_MODE:
                selected = _rerank_create_candidates(
                    selected,
                    prompt=prompt,
                    encoder=lab.encoder,
                    chunk_similarity_threshold=chunk_similarity_threshold,
                    lexical_query=prompt,
                    lexical_weight=0.40,
                    semantic_weight=0.60,
                    semantic_score_mode="raw_cosine",
                )
            if create_mode == PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_80_LEXICAL_20_RERANK_MODE:
                selected = _rerank_create_candidates(
                    selected,
                    prompt=prompt,
                    encoder=lab.encoder,
                    chunk_similarity_threshold=chunk_similarity_threshold,
                    lexical_query=prompt,
                    lexical_weight=0.20,
                    semantic_weight=0.80,
                    semantic_score_mode="raw_cosine",
                )
            if create_mode == PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_RERANK_MODE:
                selected = _rerank_create_candidates(
                    selected,
                    prompt=prompt,
                    encoder=lab.encoder,
                    chunk_similarity_threshold=chunk_similarity_threshold,
                    lexical_query=prompt,
                    lexical_weight=0.0,
                    semantic_weight=1.0,
                    semantic_score_mode="raw_cosine",
                )
            if create_mode == PRODUCTION_CLUSTER_SEMANTIC_TOPIC_SEMANTIC_RERANK_MODE:
                selected = _rerank_create_by_topic_similarity(
                    selected,
                    topic_labels=topic_labels,
                    encoder=lab.encoder,
                    threshold=topic_semantic_rerank_threshold,
                )
            return (
                _production_algorithm_name(
                    cluster_similarity_threshold,
                    chunk_similarity_threshold,
                    lexical_rerank=create_mode
                    in {
                        PRODUCTION_CLUSTER_SEMANTIC_LEXICAL_RERANK_MODE,
                        PRODUCTION_CLUSTER_SEMANTIC_TOPIC_LEXICAL_RERANK_MODE,
                    },
                    topic_augmented=create_mode
                    == PRODUCTION_CLUSTER_SEMANTIC_TOPIC_LEXICAL_RERANK_MODE,
                    topic_semantic_rerank=create_mode
                    == PRODUCTION_CLUSTER_SEMANTIC_TOPIC_SEMANTIC_RERANK_MODE,
                    lexical_strategy=(
                        "bm25"
                        if create_mode
                        == PRODUCTION_CLUSTER_SEMANTIC_BM25_HYBRID_RERANK_MODE
                        else "jaccard"
                        if create_mode
                        == PRODUCTION_CLUSTER_SEMANTIC_JACCARD_HYBRID_RERANK_MODE
                        else None
                    ),
                    raw_cosine_prompt_rerank=create_mode
                    == PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_LEXICAL_RERANK_MODE,
                    raw_cosine_80_lexical_20_rerank=create_mode
                    == PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_80_LEXICAL_20_RERANK_MODE,
                    raw_cosine_rerank=create_mode == PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_RERANK_MODE,
                    topic_semantic_rerank_threshold=topic_semantic_rerank_threshold,
                ),
                selected,
            )
        if create_mode != TOPIC_EXPERIMENT_MODE:
            raise ValueError(f"unsupported_create_mode:{create_mode}")
        return "topic_semantic_cluster_hybrid", _topic_aware_create_candidates(
            lab, prompt=prompt, topics=topics
        )
    if intent in HYBRID_INTENTS:
        chunks = _hybrid_candidates(
            lab,
            prompt=prompt,
            limit=retrieval_limit,
            cosine_threshold=hybrid_cosine_threshold,
            post_rerank_cosine_threshold=hybrid_post_rerank_cosine_threshold,
        )
        return _hybrid_algorithm_name(
            hybrid_cosine_threshold, hybrid_post_rerank_cosine_threshold
        ), chunks
    raise ValueError(f"unsupported_prompt_intent:{prompt_intent}")


def _production_algorithm_name(
    cluster_threshold: float,
    chunk_threshold: float,
    *,
    lexical_rerank: bool = False,
    topic_augmented: bool = False,
    topic_semantic_rerank: bool = False,
    lexical_strategy: str | None = None,
    raw_cosine_prompt_rerank: bool = False,
    raw_cosine_80_lexical_20_rerank: bool = False,
    raw_cosine_rerank: bool = False,
    topic_semantic_rerank_threshold: float = EXPERIMENT_TOPIC_SEMANTIC_RERANK_THRESHOLD,
) -> str:
    algorithm = "production_cluster_semantic_" + "_".join(
        f"{round(value * 100):03d}" for value in (cluster_threshold, chunk_threshold)
    )
    if topic_semantic_rerank:
        return f"{algorithm}_topic_semantic{round(topic_semantic_rerank_threshold * 100):03d}_rerank"
    if lexical_strategy:
        return (
            f"{algorithm}_{lexical_strategy}020_semantic080_"
            f"rawcosine_hybrid{round(CREATE_HYBRID_RERANK_THRESHOLD * 100):03d}_filter"
        )
    if raw_cosine_prompt_rerank:
        return f"{algorithm}_lexical040_semantic060_rawcosine_rerank"
    if raw_cosine_80_lexical_20_rerank:
        return f"{algorithm}_lexical020_semantic080_rawcosine_rerank"
    if raw_cosine_rerank:
        return f"{algorithm}_rawcosine_rerank"
    if not lexical_rerank:
        return algorithm
    suffix = "_topic_query" if topic_augmented else ""
    return f"{algorithm}_lexical060_semantic040{suffix}_rerank"


def _selected_cluster_labels(
    lab: LocalKnowledgeLab,
    *,
    prompt: str,
    selected_chunks: list[LocalChunk],
    cluster_similarity_threshold: float,
) -> tuple[str, ...]:
    """Return labels from prompt-relevant clusters that supplied selected evidence."""
    try:
        query_vector = tuple(lab.encoder.encode(prompt))
    except Exception:
        return ()
    selected_ids = {chunk.id for chunk in selected_chunks}
    return tuple(
        cluster.label
        for cluster in lab.clusters
        if cluster.label
        and _cosine(query_vector, cluster.centroid) >= cluster_similarity_threshold
        and selected_ids.intersection(cluster.chunk_ids)
    )


def _rerank_create_candidates(
    chunks: list[LocalChunk],
    *,
    prompt: str,
    encoder: EmbeddingEncoder,
    chunk_similarity_threshold: float,
    lexical_query: str,
    lexical_strategy: str = "coverage",
    lexical_weight: float = CREATE_LEXICAL_RERANK_WEIGHT,
    semantic_weight: float = CREATE_SEMANTIC_RERANK_WEIGHT,
    semantic_score_mode: str = "threshold_normalized",
    hybrid_score_threshold: float | None = None,
) -> list[LocalChunk]:
    """Rerank semantic-qualified evidence and optionally filter by hybrid score."""
    try:
        query_vector = tuple(encoder.encode(prompt))
    except Exception:
        return chunks
    if not query_vector:
        return chunks
    prompt_terms = _lexical_terms(lexical_query)
    lexical_scores = _lexical_scores(
        prompt_terms,
        [retrieval_text(chunk.section_path, chunk.text) for chunk in chunks],
        strategy=lexical_strategy,
    )
    denominator = max(1e-9, 1 - chunk_similarity_threshold)
    if semantic_score_mode not in {"raw_cosine", "threshold_normalized"}:
        raise ValueError(f"unsupported_semantic_score_mode:{semantic_score_mode}")
    scored = []
    for index, chunk in enumerate(chunks):
        cosine = _cosine(query_vector, tuple(chunk.vector))
        semantic_score = (
            cosine
            if semantic_score_mode == "raw_cosine"
            else max(0.0, min(1.0, (cosine - chunk_similarity_threshold) / denominator))
        )
        scored.append(
            (
                lexical_weight * lexical_scores[index]
                + semantic_weight * semantic_score,
                index,
                chunk,
            )
        )
    return [
        chunk
        for score, _, chunk in sorted(scored, key=lambda value: (-value[0], value[1]))
        if hybrid_score_threshold is None or score >= hybrid_score_threshold
    ]


def _rerank_create_by_topic_similarity(
    chunks: list[LocalChunk],
    *,
    topic_labels: tuple[str, ...],
    encoder: EmbeddingEncoder,
    threshold: float,
) -> list[LocalChunk]:
    """Filter semantic-qualified evidence by similarity to its selected-topic query."""
    if not topic_labels:
        return chunks
    try:
        topic_vector = tuple(encoder.encode(" ".join(topic_labels)))
    except Exception:
        return chunks
    if not topic_vector:
        return chunks
    scored = [
        (_cosine(topic_vector, tuple(chunk.vector)), index, chunk)
        for index, chunk in enumerate(chunks)
    ]
    return [
        chunk
        for score, _, chunk in sorted(scored, key=lambda value: (-value[0], value[1]))
        if score >= threshold
    ]


def _lexical_tokens(text: str) -> list[str]:
    return [
        term
        for term in re.findall(r"[\w]+", text.casefold())
        if len(term) > 2 and term not in LEXICAL_STOP_TERMS
    ]


def _lexical_terms(text: str) -> set[str]:
    return set(_lexical_tokens(text))


def _lexical_overlap(prompt_terms: set[str], chunk_text: str) -> float:
    if not prompt_terms:
        return 0.0
    return len(prompt_terms & _lexical_terms(chunk_text)) / len(prompt_terms)


def _lexical_scores(
    prompt_terms: set[str], chunk_texts: list[str], *, strategy: str
) -> list[float]:
    """Return zero-to-one lexical scores over the semantic-qualified candidates."""
    if strategy == "coverage":
        return [_lexical_overlap(prompt_terms, text) for text in chunk_texts]
    tokenized_chunks = [_lexical_tokens(text) for text in chunk_texts]
    if strategy == "jaccard":
        return [
            len(prompt_terms & set(tokens)) / len(prompt_terms | set(tokens))
            if prompt_terms or tokens
            else 0.0
            for tokens in tokenized_chunks
        ]
    if strategy != "bm25":
        raise ValueError(f"unsupported_lexical_strategy:{strategy}")
    if not prompt_terms or not tokenized_chunks:
        return [0.0] * len(tokenized_chunks)
    document_frequency = Counter(
        term
        for tokens in tokenized_chunks
        for term in set(tokens)
        if term in prompt_terms
    )
    average_length = sum(len(tokens) for tokens in tokenized_chunks) / len(
        tokenized_chunks
    )
    raw_scores: list[float] = []
    for tokens in tokenized_chunks:
        frequencies = Counter(tokens)
        score = 0.0
        for term in prompt_terms:
            frequency = frequencies[term]
            if not frequency:
                continue
            inverse_frequency = math.log(
                1
                + (len(tokenized_chunks) - document_frequency[term] + 0.5)
                / (document_frequency[term] + 0.5)
            )
            score += inverse_frequency * (
                frequency
                * (BM25_K1 + 1)
                / (
                    frequency
                    + BM25_K1
                    * (1 - BM25_B + BM25_B * len(tokens) / max(1.0, average_length))
                )
            )
        raw_scores.append(score)
    maximum = max(raw_scores, default=0.0)
    return [score / maximum if maximum else 0.0 for score in raw_scores]


def _hybrid_algorithm_name(
    cosine_threshold: float | None, post_rerank_cosine_threshold: float | None
) -> str:
    if cosine_threshold is None and post_rerank_cosine_threshold is None:
        return "lexical_semantic_hybrid"
    if post_rerank_cosine_threshold is not None:
        return (
            "lexical_semantic_hybrid_post_rrf_cosine_gate_"
            f"{round(post_rerank_cosine_threshold * 100):03d}"
        )
    return f"lexical_semantic_hybrid_cosine_gate_{round(cosine_threshold * 100):03d}"


def _topic_aware_create_candidates(
    lab: LocalKnowledgeLab, *, prompt: str, topics: tuple[str, ...]
) -> list[LocalChunk]:
    """Apply semantic gates, then rerank with topic/card lexical evidence."""
    query = prompt
    query_vector = tuple(lab.encoder.encode(query))
    if not query_vector:
        return []
    cluster_by_chunk_id = {
        chunk_id: cluster for cluster in lab.clusters for chunk_id in cluster.chunk_ids
    }
    selected_cluster_ids = {
        cluster.id
        for cluster in lab.clusters
        if _cosine(query_vector, cluster.centroid)
        >= EXPERIMENT_CLUSTER_SIMILARITY_THRESHOLD
    }
    candidates = [
        chunk
        for chunk in lab.chunks
        if chunk.importance in {"core", "supporting"}
        and (cluster := cluster_by_chunk_id.get(chunk.id)) is not None
        and cluster.id in selected_cluster_ids
        and _cosine(query_vector, tuple(chunk.vector))
        >= EXPERIMENT_CHUNK_SIMILARITY_THRESHOLD
    ]
    return _rank_topic_hybrid(
        candidates, query=query, topics=topics, encoder=lab.encoder
    )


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
    semantic = sorted(
        chunks,
        key=lambda chunk: _cosine(query_vector, tuple(chunk.vector)),
        reverse=True,
    )
    ranks = {
        chunk.id: SEMANTIC_RRF_WEIGHT / (RRF_K + rank)
        for rank, chunk in enumerate(semantic, start=1)
    }
    topic_terms = _topic_terms(topics)
    lexical = sorted(
        (chunk for chunk in chunks if _topic_overlap(topic_terms, chunk) > 0),
        key=lambda chunk: _topic_overlap(topic_terms, chunk),
        reverse=True,
    )
    for rank, chunk in enumerate(lexical, start=1):
        ranks[chunk.id] = ranks.get(chunk.id, 0.0) + TOPIC_LEXICAL_RRF_WEIGHT / (
            RRF_K + rank
        )
    return sorted(chunks, key=lambda chunk: ranks[chunk.id], reverse=True)


def _topic_terms(topics: tuple[str, ...]) -> set[str]:
    return {
        term
        for topic in topics
        for term in topic.casefold().replace("-", " ").split()
        if len(term) > 2
    }


def _topic_overlap(topic_terms: set[str], chunk: LocalChunk) -> int:
    if not topic_terms:
        return 0
    card_terms = set(
        (chunk.description + " " + " ".join(chunk.section_path))
        .casefold()
        .replace("-", " ")
        .split()
    )
    return len(topic_terms & card_terms)


def _hybrid_candidates(
    lab: LocalKnowledgeLab,
    *,
    prompt: str,
    limit: int,
    cosine_threshold: float | None = HYBRID_COSINE_THRESHOLD_DISABLED,
    post_rerank_cosine_threshold: float | None = HYBRID_COSINE_THRESHOLD_DISABLED,
) -> list[LocalChunk]:
    query_vector = tuple(lab.encoder.encode(prompt))
    candidates = lab.chunks
    if cosine_threshold is not None:
        candidates = [
            chunk
            for chunk in candidates
            if _cosine(query_vector, tuple(chunk.vector)) >= cosine_threshold
        ]
    ranked = rank_local_hybrid_candidates(
        [
            (
                chunk.id,
                retrieval_text(chunk.section_path, chunk.text),
                tuple(chunk.vector),
                chunk,
            )
            for chunk in candidates
        ],
        prompt=prompt,
        encoder=lab.encoder,
        limit=limit,
    )
    if post_rerank_cosine_threshold is None:
        return ranked
    return [
        chunk
        for chunk in ranked
        if _cosine(query_vector, tuple(chunk.vector)) >= post_rerank_cosine_threshold
    ]


def evaluate_rows(
    lab: LocalKnowledgeLab,
    rows: Iterable[dict[str, str]],
    *,
    retrieval_limit: int = 8,
    create_mode: str = TOPIC_EXPERIMENT_MODE,
    cluster_similarity_threshold: float = EXPERIMENT_CLUSTER_SIMILARITY_THRESHOLD,
    chunk_similarity_threshold: float = EXPERIMENT_CHUNK_SIMILARITY_THRESHOLD,
    hybrid_cosine_threshold: float | None = HYBRID_COSINE_THRESHOLD_DISABLED,
    hybrid_post_rerank_cosine_threshold: float
    | None = HYBRID_COSINE_THRESHOLD_DISABLED,
    topic_semantic_rerank_threshold: float = EXPERIMENT_TOPIC_SEMANTIC_RERANK_THRESHOLD,
) -> list[dict[str, str]]:
    """Add retrieval coverage and over-retrieval measurements to golden-set rows."""
    if retrieval_limit < 1:
        raise ValueError("retrieval_limit_must_be_positive")
    if hybrid_cosine_threshold is not None and not -1 <= hybrid_cosine_threshold <= 1:
        raise ValueError("hybrid_cosine_threshold_must_be_between_negative_one_and_one")
    if (
        hybrid_post_rerank_cosine_threshold is not None
        and not -1 <= hybrid_post_rerank_cosine_threshold <= 1
    ):
        raise ValueError(
            "hybrid_post_rerank_cosine_threshold_must_be_between_negative_one_and_one"
        )
    if (
        hybrid_cosine_threshold is not None
        and hybrid_post_rerank_cosine_threshold is not None
    ):
        raise ValueError("hybrid_cosine_gate_modes_are_mutually_exclusive")
    if not -1 <= topic_semantic_rerank_threshold <= 1:
        raise ValueError(
            "topic_semantic_rerank_threshold_must_be_between_negative_one_and_one"
        )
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
            cluster_similarity_threshold=cluster_similarity_threshold,
            chunk_similarity_threshold=chunk_similarity_threshold,
            hybrid_cosine_threshold=hybrid_cosine_threshold,
            hybrid_post_rerank_cosine_threshold=hybrid_post_rerank_cosine_threshold,
            topic_semantic_rerank_threshold=topic_semantic_rerank_threshold,
        )
        retrieved_ids = [chunk.id for chunk in retrieved]
        expected_set, retrieved_set = set(expected), set(retrieved_ids)
        matched = [chunk_id for chunk_id in expected if chunk_id in retrieved_set]
        missing = [chunk_id for chunk_id in expected if chunk_id not in retrieved_set]
        extras = [
            chunk_id for chunk_id in retrieved_ids if chunk_id not in expected_set
        ]
        expected_count, retrieved_count = len(expected), len(retrieved_ids)
        precision = (
            len(matched) / retrieved_count
            if retrieved_count
            else (1.0 if not expected else 0.0)
        )
        result = dict(row)
        result.update(
            {
                "retrieval_algorithm": algorithm,
                "retrieved_chunks": json.dumps(retrieved_ids),
                "expected_chunk_count": str(expected_count),
                "expected_retrieved_chunks": json.dumps(matched),
                "expected_retrieved_count": str(len(matched)),
                "missing_expected_chunks": json.dumps(missing),
                "missing_expected_count": str(len(missing)),
                "extra_retrieved_chunks": json.dumps(extras),
                "extra_retrieved_count": str(len(extras)),
                "recall": f"{len(matched) / expected_count:.6f}"
                if expected_count
                else "1.000000",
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
    create_mode: str = TOPIC_EXPERIMENT_MODE,
    cluster_similarity_threshold: float = EXPERIMENT_CLUSTER_SIMILARITY_THRESHOLD,
    chunk_similarity_threshold: float = EXPERIMENT_CHUNK_SIMILARITY_THRESHOLD,
    hybrid_cosine_threshold: float | None = HYBRID_COSINE_THRESHOLD_DISABLED,
    hybrid_post_rerank_cosine_threshold: float
    | None = HYBRID_COSINE_THRESHOLD_DISABLED,
    topic_semantic_rerank_threshold: float = EXPERIMENT_TOPIC_SEMANTIC_RERANK_THRESHOLD,
) -> list[dict[str, str]]:
    """Load a local-lab index, evaluate every CSV row, and atomically write results."""
    with dataset_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _validate_headers(reader.fieldnames)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or ())
    lab = LocalKnowledgeLab.load_knowledge_base(
        knowledge_base_path,
        encoder=encoder,
        card_provider=None,  # type: ignore[arg-type]  # Evaluation never generates chunk cards.
    )
    if rebuilt_knowledge_base_output_path is not None:
        lab.rebuild_clusters()
        lab.write_knowledge_base(rebuilt_knowledge_base_output_path)
    results = evaluate_rows(
        lab,
        rows,
        retrieval_limit=retrieval_limit,
        create_mode=create_mode,
        cluster_similarity_threshold=cluster_similarity_threshold,
        chunk_similarity_threshold=chunk_similarity_threshold,
        hybrid_cosine_threshold=hybrid_cosine_threshold,
        hybrid_post_rerank_cosine_threshold=hybrid_post_rerank_cosine_threshold,
        topic_semantic_rerank_threshold=topic_semantic_rerank_threshold,
    )
    result_fields = fieldnames + [
        column for column in RESULT_COLUMNS if column not in fieldnames
    ]
    _write_results(output_path, results, result_fields)
    if debug_output_path is not None:
        write_debug_report(
            debug_output_path,
            build_debug_cases(
                lab,
                rows,
                retrieval_limit=retrieval_limit,
                create_mode=create_mode,
                cluster_similarity_threshold=cluster_similarity_threshold,
                chunk_similarity_threshold=chunk_similarity_threshold,
                hybrid_cosine_threshold=hybrid_cosine_threshold,
                hybrid_post_rerank_cosine_threshold=hybrid_post_rerank_cosine_threshold,
                topic_semantic_rerank_threshold=topic_semantic_rerank_threshold,
            ),
        )
    return results


def build_debug_cases(
    lab: LocalKnowledgeLab,
    rows: Iterable[dict[str, str]],
    *,
    retrieval_limit: int = 8,
    create_mode: str = TOPIC_EXPERIMENT_MODE,
    cluster_similarity_threshold: float = EXPERIMENT_CLUSTER_SIMILARITY_THRESHOLD,
    chunk_similarity_threshold: float = EXPERIMENT_CHUNK_SIMILARITY_THRESHOLD,
    hybrid_cosine_threshold: float | None = HYBRID_COSINE_THRESHOLD_DISABLED,
    hybrid_post_rerank_cosine_threshold: float
    | None = HYBRID_COSINE_THRESHOLD_DISABLED,
    topic_semantic_rerank_threshold: float = EXPERIMENT_TOPIC_SEMANTIC_RERANK_THRESHOLD,
    retrieved_overrides: Mapping[str, list[LocalChunk]] | None = None,
    algorithm_overrides: Mapping[str, str] | None = None,
) -> list[dict[str, object]]:
    """Precompute cluster and chunk similarity diagnostics for the static debug UI."""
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
                create_mode=create_mode,
                cluster_similarity_threshold=cluster_similarity_threshold,
                chunk_similarity_threshold=chunk_similarity_threshold,
                hybrid_cosine_threshold=hybrid_cosine_threshold,
                hybrid_post_rerank_cosine_threshold=hybrid_post_rerank_cosine_threshold,
                topic_semantic_rerank_threshold=topic_semantic_rerank_threshold,
            )
        try:
            query_vector = tuple(lab.encoder.encode(prompt))
        except Exception:  # noqa: BLE001 - debug output should survive an unavailable local encoder.
            query_vector = ()
        expected_ids, retrieved_ids = set(expected), {chunk.id for chunk in retrieved}
        clusters = []
        rendered_chunk_ids: set[str] = set()
        for cluster in sorted(
            lab.clusters,
            key=lambda value: _cosine(
                query_vector,
                _mean_vector(
                    tuple(chunks_by_id[chunk_id].vector)
                    for chunk_id in value.chunk_ids
                    if chunk_id in chunks_by_id
                ),
            ),
            reverse=True,
        ):
            centroid_similarity = _cosine(
                query_vector,
                _mean_vector(
                    tuple(chunks_by_id[chunk_id].vector)
                    for chunk_id in cluster.chunk_ids
                    if chunk_id in chunks_by_id
                ),
            )
            selected_cluster = any(
                chunk.id in retrieved_ids
                for chunk_id in cluster.chunk_ids
                if (chunk := chunks_by_id.get(chunk_id)) is not None
            )
            chunks = []
            for chunk_id in cluster.chunk_ids:
                chunk = chunks_by_id.get(chunk_id)
                if chunk is None:
                    continue
                rendered_chunk_ids.add(chunk.id)
                similarity = _cosine(query_vector, tuple(chunk.vector))
                chunks.append(
                    {
                        "id": chunk.id,
                        "section": " > ".join(chunk.section_path) or "Untitled",
                        "description": chunk.description,
                        "importance": chunk.importance,
                        "similarity": round(similarity, 4),
                        "selected": (
                            selected_cluster
                            and chunk.importance in {"core", "supporting"}
                            and chunk.id in retrieved_ids
                        ),
                        "expected": chunk.id in expected_ids,
                        "retrieved": chunk.id in retrieved_ids,
                        "missing": chunk.id in expected_ids and chunk.id not in retrieved_ids,
                        "extra": chunk.id in retrieved_ids
                        and chunk.id not in expected_ids,
                    }
                )
            clusters.append(
                {
                    "id": cluster.id,
                    "label": cluster.label or "Untitled cluster",
                    "centroid_similarity": round(centroid_similarity, 4),
                    "selected": selected_cluster,
                    "chunks": chunks,
                }
            )
        missing_ids = [chunk_id for chunk_id in expected if chunk_id not in rendered_chunk_ids]
        if missing_ids:
            clusters.append(
                {
                    "id": f"{task_id}:missing",
                    "label": "Missing expected chunks",
                    "centroid_similarity": -1.0,
                    "selected": False,
                    "chunks": [
                        {
                            "id": chunk_id,
                            "section": (
                                " > ".join(chunks_by_id[chunk_id].section_path)
                                if chunk_id in chunks_by_id
                                else "Missing from knowledge base"
                            ),
                            "description": (
                                chunks_by_id[chunk_id].description
                                if chunk_id in chunks_by_id
                                else "Expected chunk is not present in the loaded corpus."
                            ),
                            "importance": (
                                chunks_by_id[chunk_id].importance
                                if chunk_id in chunks_by_id
                                else "unknown"
                            ),
                            "similarity": (
                                round(
                                    _cosine(
                                        query_vector,
                                        tuple(chunks_by_id[chunk_id].vector),
                                    ),
                                    4,
                                )
                                if chunk_id in chunks_by_id
                                else -1.0
                            ),
                            "selected": False,
                            "expected": True,
                            "retrieved": False,
                            "missing": True,
                            "extra": False,
                        }
                        for chunk_id in missing_ids
                    ],
                }
            )
        if not clusters:
            clusters.append(
                {
                    "id": f"{task_id}:empty",
                    "label": "No indexed clusters",
                    "centroid_similarity": -1.0,
                    "selected": False,
                    "chunks": [],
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
                "cluster_threshold": cluster_similarity_threshold,
                "chunk_threshold": chunk_similarity_threshold,
                "clusters": clusters,
            }
        )
    return cases


def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if not left or len(left) != len(right):
        return -1.0
    denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(
        sum(value * value for value in right)
    )
    return (
        sum(
            left_value * right_value
            for left_value, right_value in zip(left, right, strict=True)
        )
        / denominator
        if denominator
        else -1.0
    )


def write_debug_report(path: Path, cases: list[dict[str, object]]) -> None:
    """Write a browser-local interactive cluster retrieval inspection report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(cases).replace("</", "<\\/")
    path.write_text(_debug_html(payload), encoding="utf-8")


def _debug_html(payload: str) -> str:
    """Return the self-contained debugger UI, with data inserted separately for safety."""
    return (
        """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Retrieval cluster debugger</title><style>
*{box-sizing:border-box}body{margin:0;background:#101725;color:#e9eef8;font:16px system-ui,sans-serif}
header{padding:1.5rem max(1.25rem,calc((100vw - 1400px)/2));background:#172238;border-bottom:1px solid #31405e}
h1{margin:0 0 .35rem;font-size:1.45rem}p{color:#b6c2d9;margin:.35rem 0}main{max-width:1400px;margin:auto;padding:1.25rem}
select{width:100%;padding:.75rem;background:#0c1320;color:#fff;border:1px solid #52627f;border-radius:.45rem;font:inherit}
.summary{display:flex;flex-wrap:wrap;gap:.8rem;margin:1rem 0}.pill{background:#1c2940;border-radius:999px;padding:.4rem .7rem;font-size:.9rem}
.layout{display:grid;grid-template-columns:minmax(290px,35%) 1fr;gap:1rem}.panel{background:#172238;border:1px solid #31405e;border-radius:.7rem;padding:1rem;min-width:0}
.cluster{width:100%;text-align:left;background:#101725;color:#e9eef8;border:1px solid #31405e;border-radius:.45rem;padding:.7rem;margin:.45rem 0;cursor:pointer;font:inherit}
.cluster:hover,.cluster.active{border-color:#75a7ff;background:#1c3156}.cluster.selected{border-left:4px solid #6ea8fe}.score{float:right;font-variant-numeric:tabular-nums;color:#9cb1d4}
.chunk{border:1px solid #31405e;border-radius:.45rem;padding:.8rem;margin:.55rem 0;background:#101725}.chunk.expected{border:2px solid #3fb950}.chunk.missing{border:2px solid #f85149}.chunk.extra{border:2px solid #b77b23}
.meta{display:flex;gap:.5rem;flex-wrap:wrap;font-size:.82rem;color:#b6c2d9;margin:.35rem 0}.tag{background:#263956;border-radius:.25rem;padding:.15rem .35rem}
.notice{background:#263956;border-radius:.45rem;padding:.7rem;color:#d7e4fa}.legend{display:flex;gap:1rem;flex-wrap:wrap;font-size:.9rem}.legend span{padding:.2rem .45rem;border-radius:.25rem}.expected-key{border:2px solid #3fb950}.missing-key{border:2px solid #f85149}.extra-key{border:2px solid #b77b23}
@media(max-width:800px){.layout{grid-template-columns:1fr}}</style></head><body>
<header><h1>Retrieval cluster debugger</h1><p>Select a golden-dataset prompt, inspect centroid similarity, then click a cluster to inspect its chunks. Green marks retrieved expected chunks, red marks missing expected chunks, and brown marks retrieved extras.</p></header>
<main><label for="prompt">Evaluation prompt</label><select id="prompt"></select><section id="summary" class="summary"></section><div class="legend"><span class="expected-key">Expected and retrieved</span><span class="missing-key">Expected but missing</span><span class="extra-key">Retrieved extra</span></div><div class="layout"><section class="panel"><h2>Clusters</h2><div id="clusters"></div></section><section class="panel"><h2 id="chunk-title">Chunks</h2><div id="chunks"></div></section></div></main>
<script>const cases="""
        + payload
        + """;
const select=document.querySelector('#prompt'),summary=document.querySelector('#summary'),clusters=document.querySelector('#clusters'),chunks=document.querySelector('#chunks'),title=document.querySelector('#chunk-title');let current,active=0;
const text=(tag,value,klass='')=>{const node=document.createElement(tag);node.textContent=value;if(klass)node.className=klass;return node};
for(const item of cases){const option=text('option',`${item.task_id} · ${item.prompt}`);option.value=item.task_id;select.append(option)}
function renderChunks(cluster){title.textContent=`Chunks · ${cluster.label}`;chunks.replaceChildren();for(const chunk of cluster.chunks){const card=text('article','','chunk');if(chunk.missing)card.classList.add('missing');else if(chunk.expected&&chunk.retrieved)card.classList.add('expected');else if(chunk.extra)card.classList.add('extra');card.setAttribute('aria-label',chunk.missing?'Missing expected chunk':chunk.expected&&chunk.retrieved?'Expected chunk retrieved':chunk.extra?'Retrieved extra chunk':'Chunk');card.append(text('strong',chunk.id));const meta=text('div','meta');for(const value of [`similarity ${chunk.similarity.toFixed(4)}`,chunk.importance,chunk.section,chunk.selected?'passes chunk threshold':'below chunk threshold',chunk.missing?'missing expected chunk':chunk.retrieved?'retrieved':'not retrieved'])meta.append(text('span',value,'tag'));card.append(meta,text('div',chunk.description||'No chunk description'));chunks.append(card)}}
function render(){current=cases.find(item=>item.task_id===select.value)||cases[0];active=0;summary.replaceChildren();for(const value of [`${current.intent} · ${current.algorithm}`,`expected ${current.expected_retrieved_count}/${current.expected_count}`,`retrieved ${current.retrieved_count}`,`extras ${current.extra_count}`,`thresholds: centroid ${current.cluster_threshold}, chunk ${current.chunk_threshold}`])summary.append(text('span',value,'pill'));clusters.replaceChildren();if(current.intent!=='create_note')clusters.append(text('p','Cluster scores are shown for inspection; this prompt uses hybrid retrieval.','notice'));current.clusters.forEach((cluster,index)=>{const button=text('button',cluster.label,'cluster');if(cluster.selected)button.classList.add('selected');if(index===active)button.classList.add('active');button.append(text('span',cluster.centroid_similarity.toFixed(4),'score'));button.onclick=()=>{active=index;for(const entry of clusters.querySelectorAll('.cluster'))entry.classList.remove('active');button.classList.add('active');renderChunks(cluster)};clusters.append(button)});renderChunks(current.clusters[active])}
select.onchange=render;render();</script></body></html>"""
    )


def _expected_chunk_ids(row: dict[str, str]) -> list[str]:
    raw = _required(row, "expected_chunks")
    try:
        values: Any = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid_expected_chunks:{row.get('task_id', '')}") from error
    if not isinstance(values, list) or not all(
        isinstance(value, str) for value in values
    ):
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
    if not isinstance(values, list) or not all(
        isinstance(value, str) for value in values
    ):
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


def _write_results(
    path: Path, rows: list[dict[str, str]], fieldnames: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as handle:
        temporary_path = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate golden retrieval cases using local-lab output."
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--knowledge-base", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="CSV to write. Defaults to --dataset, adding result columns in place.",
    )
    parser.add_argument(
        "--embedding-model",
        type=Path,
        default=Path(".local/models/huggingface/BAAI-bge-small-en-v1.5"),
    )
    parser.add_argument("--retrieval-limit", type=int, default=8)
    parser.add_argument(
        "--hybrid-cosine-threshold",
        type=float,
        help="Q&A-only eligibility gate. Retain chunks whose query cosine is at least this value before hybrid ranking.",
    )
    parser.add_argument(
        "--hybrid-post-rerank-cosine-threshold",
        type=float,
        help="Q&A-only post-RRF gate. Rank the usual top chunks, then retain those at or above this query cosine.",
    )
    parser.add_argument(
        "--topic-semantic-rerank-threshold",
        type=float,
        default=EXPERIMENT_TOPIC_SEMANTIC_RERANK_THRESHOLD,
        help="Create-note selected-topic semantic rerank gate; independent of the initial chunk eligibility threshold.",
    )
    parser.add_argument(
        "--cluster-similarity-threshold",
        type=float,
        default=EXPERIMENT_CLUSTER_SIMILARITY_THRESHOLD,
    )
    parser.add_argument(
        "--chunk-similarity-threshold",
        type=float,
        default=EXPERIMENT_CHUNK_SIMILARITY_THRESHOLD,
    )
    parser.add_argument(
        "--create-mode",
        choices=(
            TOPIC_EXPERIMENT_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_LEXICAL_RERANK_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_TOPIC_LEXICAL_RERANK_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_TOPIC_SEMANTIC_RERANK_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_BM25_HYBRID_RERANK_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_JACCARD_HYBRID_RERANK_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_LEXICAL_RERANK_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_80_LEXICAL_20_RERANK_MODE,
            PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_RERANK_MODE,
        ),
        default=TOPIC_EXPERIMENT_MODE,
        help="Use the production semantic selector, its existing reranks, or raw-cosine BM25/Jaccard 20/80 hybrid reranks filtered at 0.55.",
    )
    parser.add_argument(
        "--debug-output",
        type=Path,
        help="Write an interactive local HTML cluster-similarity debugger.",
    )
    parser.add_argument(
        "--rebuilt-knowledge-base-output",
        type=Path,
        help="Rebuild semantic-description clusters and write a new knowledge-base JSON.",
    )
    return parser


def _mean_vector(vectors: Iterable[tuple[float, ...]]) -> tuple[float, ...]:
    values = [vector for vector in vectors if vector]
    if not values:
        return ()
    dimension = len(values[0])
    compatible = [vector for vector in values if len(vector) == dimension]
    return tuple(
        sum(vector[index] for vector in compatible) / len(compatible)
        for index in range(dimension)
    )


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
        cluster_similarity_threshold=args.cluster_similarity_threshold,
        chunk_similarity_threshold=args.chunk_similarity_threshold,
        create_mode=args.create_mode,
        hybrid_cosine_threshold=args.hybrid_cosine_threshold,
        hybrid_post_rerank_cosine_threshold=args.hybrid_post_rerank_cosine_threshold,
        topic_semantic_rerank_threshold=args.topic_semantic_rerank_threshold,
    )
    matched = sum(int(row["expected_retrieved_count"]) for row in results)
    expected = sum(int(row["expected_chunk_count"]) for row in results)
    print(
        f"Evaluated {len(results)} prompts: retrieved {matched}/{expected} expected chunks."
    )


if __name__ == "__main__":
    main()
