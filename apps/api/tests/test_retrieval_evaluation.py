import csv
import json
from pathlib import Path

from evaluation.retrieval_evaluation import (
    PRODUCTION_CLUSTER_SEMANTIC_BM25_HYBRID_RERANK_MODE,
    PRODUCTION_CLUSTER_SEMANTIC_JACCARD_HYBRID_RERANK_MODE,
    PRODUCTION_CLUSTER_SEMANTIC_LEXICAL_RERANK_MODE,
    PRODUCTION_CLUSTER_SEMANTIC_MODE,
    PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_LEXICAL_RERANK_MODE,
    PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_80_LEXICAL_20_RERANK_MODE,
    PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_RERANK_MODE,
    PRODUCTION_CLUSTER_SEMANTIC_TOPIC_LEXICAL_RERANK_MODE,
    PRODUCTION_CLUSTER_SEMANTIC_TOPIC_SEMANTIC_RERANK_MODE,
    _rank_topic_hybrid,
    _topic_aware_create_candidates,
    evaluate_dataset,
    evaluate_rows,
    retrieve_for_intent,
)

from ai_notes.local_lab import LocalChunk, LocalCluster, LocalKnowledgeLab
from ai_notes.services.chunk_cards import CardContextBuilder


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


def test_evaluate_rows_routes_create_and_question_answer_and_counts_extras() -> None:
    results = evaluate_rows(
        _lab(),
        [
            {
                "task_id": "create",
                "prompt": "Create an alpha note",
                "prompt_intent": "create_note",
                "expected_chunks": '["chunk-alpha"]',
            },
            {
                "task_id": "answer",
                "prompt": "What is alpha?",
                "prompt_intent": "q/a",
                "expected_chunks": '["chunk-alpha"]',
            },
        ],
        retrieval_limit=2,
    )

    assert results[0]["retrieval_algorithm"] == "topic_semantic_cluster_hybrid"
    assert json.loads(results[0]["retrieved_chunks"]) == ["chunk-alpha"]
    assert results[1]["retrieval_algorithm"] == "lexical_semantic_hybrid"
    assert results[1]["expected_retrieved_count"] == "1"
    assert results[1]["extra_retrieved_count"] == "1"
    assert json.loads(results[1]["extra_retrieved_chunks"]) == ["chunk-beta"]


def test_production_cluster_semantic_mode_uses_the_requested_gates() -> None:
    algorithm, chunks = retrieve_for_intent(
        _lab(),
        prompt="Create an alpha note",
        prompt_intent="create_note",
        retrieval_limit=8,
        create_mode=PRODUCTION_CLUSTER_SEMANTIC_MODE,
    )

    assert algorithm == "production_cluster_semantic_065_070"
    assert [chunk.id for chunk in chunks] == ["chunk-alpha"]


def test_create_lexical_rerank_prioritizes_prompt_overlap_after_semantic_gates() -> None:
    lexical_match = _chunk("lexical-match", "alpha launch plan", [0.75, 0.66])
    semantic_match = _chunk("semantic-match", "generic project material", [0.99, 0.1])
    lab = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=None,  # type: ignore[arg-type]
        chunks=[semantic_match, lexical_match],
        clusters=[
            LocalCluster(
                "cluster",
                "revision-1",
                "topic",
                (1.0, 0.0),
                (semantic_match.id, lexical_match.id),
            )
        ],
    )

    algorithm, chunks = retrieve_for_intent(
        lab,
        prompt="Create an alpha plan",
        prompt_intent="create_note",
        retrieval_limit=8,
        create_mode=PRODUCTION_CLUSTER_SEMANTIC_LEXICAL_RERANK_MODE,
    )

    assert algorithm == "production_cluster_semantic_065_070_lexical060_semantic040_rerank"
    assert [chunk.id for chunk in chunks] == ["lexical-match", "semantic-match"]


def test_create_bm25_hybrid_rerank_uses_raw_cosine() -> None:
    lexical_match = _chunk("lexical-match", "alpha plan plan", [0.99, 0.1])
    semantic_match = _chunk("semantic-match", "generic material", [0.7, 0.7])
    lab = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=None,  # type: ignore[arg-type]
        chunks=[semantic_match, lexical_match],
        clusters=[
            LocalCluster(
                "cluster",
                "revision-1",
                "topic",
                (1.0, 0.0),
                (semantic_match.id, lexical_match.id),
            )
        ],
    )

    algorithm, chunks = retrieve_for_intent(
        lab,
        prompt="Create an alpha plan",
        prompt_intent="create_note",
        retrieval_limit=8,
        chunk_similarity_threshold=0.65,
        create_mode=PRODUCTION_CLUSTER_SEMANTIC_BM25_HYBRID_RERANK_MODE,
    )

    assert (
        algorithm
        == "production_cluster_semantic_065_065_bm25020_semantic080_rawcosine_hybrid055_filter"
    )
    assert [chunk.id for chunk in chunks] == ["lexical-match", "semantic-match"]


def test_create_jaccard_hybrid_rerank_filters_below_point_five_five() -> None:
    lexical_match = _chunk("lexical-match", "alpha plan", [0.99, 0.1])
    semantic_match = _chunk("semantic-match", "generic material", [0.7, 0.7])
    lab = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=None,  # type: ignore[arg-type]
        chunks=[semantic_match, lexical_match],
        clusters=[
            LocalCluster(
                "cluster",
                "revision-1",
                "topic",
                (1.0, 0.0),
                (semantic_match.id, lexical_match.id),
            )
        ],
    )

    _, chunks = retrieve_for_intent(
        lab,
        prompt="Create an alpha plan",
        prompt_intent="create_note",
        retrieval_limit=8,
        chunk_similarity_threshold=0.65,
        create_mode=PRODUCTION_CLUSTER_SEMANTIC_JACCARD_HYBRID_RERANK_MODE,
    )

    assert [chunk.id for chunk in chunks] == ["lexical-match", "semantic-match"]


def test_create_raw_cosine_60_lexical_40_rerank_prioritizes_lexical_match() -> None:
    lexical_match = _chunk("lexical-match", "alpha plan", [0.71, 0.70])
    semantic_match = _chunk("semantic-match", "generic material", [0.99, 0.1])
    lab = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=None,  # type: ignore[arg-type]
        chunks=[semantic_match, lexical_match],
        clusters=[
            LocalCluster(
                "cluster",
                "revision-1",
                "topic",
                (1.0, 0.0),
                (semantic_match.id, lexical_match.id),
            )
        ],
    )

    algorithm, chunks = retrieve_for_intent(
        lab,
        prompt="Create an alpha plan",
        prompt_intent="create_note",
        retrieval_limit=8,
        chunk_similarity_threshold=0.70,
        create_mode=PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_LEXICAL_RERANK_MODE,
    )

    assert algorithm == "production_cluster_semantic_065_070_lexical040_semantic060_rawcosine_rerank"
    assert [chunk.id for chunk in chunks] == ["lexical-match", "semantic-match"]


def test_create_raw_cosine_80_lexical_20_rerank_prioritizes_semantic_match() -> None:
    lexical_match = _chunk("lexical-match", "alpha plan", [0.71, 0.70])
    semantic_match = _chunk("semantic-match", "generic material", [0.99, 0.1])
    lab = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=None,  # type: ignore[arg-type]
        chunks=[lexical_match, semantic_match],
        clusters=[
            LocalCluster(
                "cluster",
                "revision-1",
                "topic",
                (1.0, 0.0),
                (lexical_match.id, semantic_match.id),
            )
        ],
    )

    algorithm, chunks = retrieve_for_intent(
        lab,
        prompt="Create an alpha plan",
        prompt_intent="create_note",
        retrieval_limit=8,
        chunk_similarity_threshold=0.70,
        create_mode=PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_80_LEXICAL_20_RERANK_MODE,
    )

    assert algorithm == "production_cluster_semantic_065_070_lexical020_semantic080_rawcosine_rerank"
    assert [chunk.id for chunk in chunks] == ["semantic-match", "lexical-match"]


def test_create_raw_cosine_rerank_orders_semantic_qualified_chunks() -> None:
    lower_cosine = _chunk("lower-cosine", "alpha plan", [0.71, 0.70])
    higher_cosine = _chunk("higher-cosine", "generic material", [0.99, 0.1])
    lab = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=None,  # type: ignore[arg-type]
        chunks=[lower_cosine, higher_cosine],
        clusters=[
            LocalCluster(
                "cluster",
                "revision-1",
                "topic",
                (1.0, 0.0),
                (lower_cosine.id, higher_cosine.id),
            )
        ],
    )

    algorithm, chunks = retrieve_for_intent(
        lab,
        prompt="Create an alpha plan",
        prompt_intent="create_note",
        retrieval_limit=8,
        chunk_similarity_threshold=0.70,
        create_mode=PRODUCTION_CLUSTER_SEMANTIC_RAW_COSINE_RERANK_MODE,
    )

    assert algorithm == "production_cluster_semantic_065_070_rawcosine_rerank"
    assert [chunk.id for chunk in chunks] == ["higher-cosine", "lower-cosine"]


def test_create_topic_query_rerank_uses_selected_cluster_labels() -> None:
    prompt_match = _chunk("prompt-match", "alpha generic material", [0.75, 0.66])
    topic_match = _chunk("topic-match", "roadmap delivery milestones", [0.99, 0.1])
    lab = LocalKnowledgeLab(
        encoder=FakeEmbeddingEncoder(),
        card_provider=None,  # type: ignore[arg-type]
        chunks=[prompt_match, topic_match],
        clusters=[
            LocalCluster(
                "cluster",
                "revision-1",
                "roadmap",
                (1.0, 0.0),
                (prompt_match.id, topic_match.id),
            )
        ],
    )

    algorithm, chunks = retrieve_for_intent(
        lab,
        prompt="Create an alpha note",
        prompt_intent="create_note",
        retrieval_limit=8,
        create_mode=PRODUCTION_CLUSTER_SEMANTIC_TOPIC_LEXICAL_RERANK_MODE,
    )

    assert (
        algorithm == "production_cluster_semantic_065_070_lexical060_semantic040_topic_query_rerank"
    )
    assert [chunk.id for chunk in chunks] == ["topic-match", "prompt-match"]


def test_create_topic_semantic_rerank_filters_selected_chunks() -> None:
    class TopicEncoder:
        def encode(self, text: str) -> tuple[float, float]:
            return (0.0, 1.0) if "roadmap" in text.casefold() else (1.0, 0.0)

    topic_match = _chunk("topic-match", "roadmap delivery", [0.71, 0.71])
    off_topic = _chunk("off-topic", "alpha generic", [0.99, 0.1])
    lab = LocalKnowledgeLab(
        encoder=TopicEncoder(),
        card_provider=None,  # type: ignore[arg-type]
        chunks=[off_topic, topic_match],
        clusters=[
            LocalCluster(
                "cluster",
                "revision-1",
                "roadmap",
                (1.0, 0.0),
                (off_topic.id, topic_match.id),
            )
        ],
    )

    algorithm, chunks = retrieve_for_intent(
        lab,
        prompt="Create an alpha note",
        prompt_intent="create_note",
        retrieval_limit=8,
        create_mode=PRODUCTION_CLUSTER_SEMANTIC_TOPIC_SEMANTIC_RERANK_MODE,
        topic_semantic_rerank_threshold=0.6,
    )

    assert algorithm == "production_cluster_semantic_065_070_topic_semantic060_rerank"
    assert [chunk.id for chunk in chunks] == ["topic-match"]


def test_question_answer_cosine_gate_filters_weak_hybrid_candidates() -> None:
    algorithm, chunks = retrieve_for_intent(
        _lab(),
        prompt="What is alpha?",
        prompt_intent="q/a",
        retrieval_limit=8,
        hybrid_cosine_threshold=0.7,
    )

    assert algorithm == "lexical_semantic_hybrid_cosine_gate_070"
    assert [chunk.id for chunk in chunks] == ["chunk-alpha"]


def test_question_answer_post_rrf_cosine_gate_filters_after_hybrid_ranking() -> None:
    algorithm, chunks = retrieve_for_intent(
        _lab(),
        prompt="What is alpha?",
        prompt_intent="q/a",
        retrieval_limit=8,
        hybrid_post_rerank_cosine_threshold=0.7,
    )

    assert algorithm == "lexical_semantic_hybrid_post_rrf_cosine_gate_070"
    assert [chunk.id for chunk in chunks] == ["chunk-alpha"]


def test_topic_overlap_boosts_matching_card_description() -> None:
    class IdenticalEmbeddingEncoder:
        def encode(self, text: str) -> tuple[float, ...]:
            return (1.0, 0.0)

    matching = _chunk("matching", "evidence", [1.0, 0.0])
    matching.description = "Layer normalization for recurrent sequences"
    other = _chunk("other", "evidence", [1.0, 0.0])
    other.description = "Transformer training configuration"

    ranked = _rank_topic_hybrid(
        [other, matching],
        query="Create study notes",
        topics=("Recurrent sequences",),
        encoder=IdenticalEmbeddingEncoder(),
    )

    assert [chunk.id for chunk in ranked] == ["matching", "other"]


def test_topics_do_not_change_the_semantic_create_query() -> None:
    class RecordingEncoder:
        def __init__(self) -> None:
            self.inputs: list[str] = []

        def encode(self, text: str) -> tuple[float, ...]:
            self.inputs.append(text)
            return (1.0, 0.0) if "alpha" in text.casefold() else (0.0, 1.0)

    lab = _lab()
    encoder = RecordingEncoder()
    lab.encoder = encoder

    _topic_aware_create_candidates(
        lab,
        prompt="Create an alpha note",
        topics=("unrelated transformer topic",),
    )

    assert encoder.inputs
    assert set(encoder.inputs) == {"Create an alpha note"}


def test_production_cluster_selector_uses_v3_similarity_defaults() -> None:
    builder = CardContextBuilder(provider_name="test", model="test")

    assert builder.cluster_similarity_threshold == 0.65
    assert builder.chunk_similarity_threshold == 0.70


def test_debug_report_shows_cluster_and_chunk_similarity_with_result_markers(
    tmp_path: Path,
) -> None:
    from evaluation.retrieval_evaluation import build_debug_cases, write_debug_report

    cases = build_debug_cases(
        _lab(),
        [
            {
                "task_id": "create",
                "prompt": "Create an alpha note",
                "prompt_intent": "create_note",
                "expected_chunks": '["chunk-alpha"]',
            }
        ],
    )
    report = tmp_path / "debugger.html"

    write_debug_report(report, cases)

    contents = report.read_text(encoding="utf-8")
    assert "Retrieval cluster debugger" in contents
    assert "centroid_similarity" in contents
    assert "chunk-alpha" in contents
    assert "chunk-beta" in contents
    assert "text('article','','chunk')" in contents


def test_evaluate_dataset_writes_new_columns_to_a_separate_csv(tmp_path: Path) -> None:
    dataset = tmp_path / "golden.csv"
    output = tmp_path / "evaluated.csv"
    knowledge_base = tmp_path / "knowledge-base.json"
    dataset.write_text(
        'task_id,prompt,prompt_intent,expected_chunks\nQ1,alpha,q/a,"[""chunk-alpha""]"\n',
        encoding="utf-8",
    )
    knowledge_base.write_text(
        json.dumps(
            {
                "format_version": 3,
                "chunks": [
                    {
                        "id": "chunk-alpha",
                        "source_path": "source.md",
                        "source_name": "source.md",
                        "source_revision": "revision-1",
                        "ordinal": 0,
                        "text": "alpha evidence",
                        "section_path": ["Topic"],
                        "line_start": 1,
                        "line_end": 1,
                        "page_start": None,
                        "page_end": None,
                        "vector": [1.0, 0.0],
                        "description": "topic",
                        "importance": "core",
                        "coverage_roles": [],
                    }
                ],
                "clusters": [],
            }
        ),
        encoding="utf-8",
    )
    evaluate_dataset(
        dataset_path=dataset,
        knowledge_base_path=knowledge_base,
        output_path=output,
        encoder=FakeEmbeddingEncoder(),
    )

    with output.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["retrieved_chunks"]
    assert row["expected_retrieved_count"] == "1"


def test_evaluate_dataset_rebuilds_knowledge_base_with_current_clusters(tmp_path: Path) -> None:
    dataset = tmp_path / "golden.csv"
    output = tmp_path / "evaluated.csv"
    original = tmp_path / "knowledge-base.json"
    rebuilt = tmp_path / "semantic-description-knowledge-base.json"
    dataset.write_text(
        "task_id,prompt,prompt_intent,expected_chunks,topics\n"
        'Q1,alpha,create_note,"[""chunk-alpha""]","[""alpha""]"\n',
        encoding="utf-8",
    )
    original.write_text(
        json.dumps(
            {
                "format_version": 3,
                "chunks": [
                    {
                        "id": "chunk-alpha",
                        "source_path": "source.md",
                        "source_name": "source.md",
                        "source_revision": "revision-1",
                        "ordinal": 0,
                        "text": "alpha evidence",
                        "section_path": ["Topic"],
                        "line_start": 1,
                        "line_end": 1,
                        "page_start": None,
                        "page_end": None,
                        "vector": [1.0, 0.0],
                        "description": "alpha topic",
                        "importance": "core",
                        "coverage_roles": [],
                    }
                ],
                "clusters": [],
            }
        ),
        encoding="utf-8",
    )

    evaluate_dataset(
        dataset_path=dataset,
        knowledge_base_path=original,
        output_path=output,
        encoder=FakeEmbeddingEncoder(),
        rebuilt_knowledge_base_output_path=rebuilt,
    )

    payload = json.loads(rebuilt.read_text(encoding="utf-8"))
    assert payload["format_version"] == 4
    assert payload["clusters"]
