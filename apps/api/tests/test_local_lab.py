import json
from pathlib import Path

import pytest

from ai_notes.integrations.generative_ai import GeneratedProposal, GeneratedResult, SectionPatch
from ai_notes.local_lab import LocalKnowledgeLab, run_note_action
from ai_notes.services.assistant_routes import AssistantRoute
from ai_notes.services.retrieval import assign_nearest_centroid, split_cluster_in_two


class FakeEmbeddingEncoder:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def encode(self, text: str) -> tuple[float, ...]:
        if "Alpha" in text:
            return (1.0, 0.0)
        return (0.0, 1.0)

    def encode_many(
        self, texts: list[str], *, batch_size: int = 8
    ) -> tuple[tuple[float, ...], ...]:
        self.batch_sizes.append(batch_size)
        return tuple(self.encode(text) for text in texts)


def test_centroid_assignment_matches_online_mean() -> None:
    assignment = assign_nearest_centroid(
        vector=[0.8, 0.2],
        centroids=[[1.0, 0.0]],
        member_counts=[2],
        threshold=0.7,
    )

    assert assignment.cluster_index == 0
    assert assignment.similarity > 0.7
    assert assignment.centroid == pytest.approx([0.9333333333, 0.0666666667])


def test_cluster_split_returns_two_nonempty_children() -> None:
    split = split_cluster_in_two(vectors=[[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.01, 0.99]])

    assert set(split.assignments) == {0, 1}
    assert len(split.centroids) == 2


@pytest.mark.anyio
async def test_local_lab_writes_cluster_report_without_database(tmp_path: Path) -> None:
    alpha = tmp_path / "alpha.md"
    beta = tmp_path / "beta.md"
    alpha.write_text("# Alpha\n\nAlpha knowledge.", encoding="utf-8")
    beta.write_text("# Beta\n\nBeta knowledge.", encoding="utf-8")
    encoder = FakeEmbeddingEncoder()
    lab = LocalKnowledgeLab(encoder=encoder, threshold=0.9, embedding_batch_size=8)

    await lab.ingest([alpha, beta])
    report_dir = tmp_path / "report"
    lab.write_report(report_dir)

    assert len(lab.chunks) == 2
    assert encoder.batch_sizes == [8, 8]
    assert len(lab.clusters) == 2
    assert (report_dir / "clusters.csv").read_text(encoding="utf-8").count("cluster-") == 2
    assert "Local knowledge clusters" in (report_dir / "report.html").read_text(encoding="utf-8")
    assert "Alpha knowledge." in (report_dir / "chunks.csv").read_text(encoding="utf-8")
    timings = (report_dir / "timings.csv").read_text(encoding="utf-8")
    assert "total_ingestion" in timings
    assert "extract" in timings
    assert "Ingestion timing" in (report_dir / "report.html").read_text(encoding="utf-8")
    knowledge_base = report_dir / "knowledge-base.json"
    loaded = LocalKnowledgeLab.load_knowledge_base(knowledge_base, encoder=FakeEmbeddingEncoder())
    assert [chunk.id for chunk in loaded.chunks] == [chunk.id for chunk in lab.chunks]
    assert [cluster.id for cluster in loaded.clusters] == [cluster.id for cluster in lab.clusters]
    assert len(loaded.context("Alpha")) == 2


@pytest.mark.anyio
async def test_local_lab_splits_at_cap_and_writes_evidence_report(tmp_path: Path) -> None:
    sources = []
    for ordinal in range(3):
        source = tmp_path / f"alpha-{ordinal}.md"
        source.write_text(f"# Alpha\n\nAlpha knowledge {ordinal}.", encoding="utf-8")
        sources.append(source)
    lab = LocalKnowledgeLab(encoder=FakeEmbeddingEncoder(), threshold=0.9, cluster_size_cap=2)

    await lab.ingest(sources)
    report_dir = tmp_path / "report"
    lab.write_evaluation_report(report_dir, [{"id": "alpha", "prompt": "Alpha"}])

    assert len(lab.clusters) == 2
    assert sorted(cluster.member_count for cluster in lab.clusters) == [1, 2]
    report = json.loads((report_dir / "evaluation-report.json").read_text(encoding="utf-8"))
    assert report["configuration"]["cluster_size_cap"] == 2
    assert len(report["prompts"][0]["selected_chunks"]) == 3
    assert report["metrics_status"]["recall_precision_ndcg"] == "pending_gold_dataset"


@pytest.mark.anyio
async def test_local_lab_creates_and_updates_only_local_markdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.md"
    source.write_text("# Alpha\n\nAlpha knowledge.", encoding="utf-8")
    lab = LocalKnowledgeLab(encoder=FakeEmbeddingEncoder(), threshold=0.9)
    await lab.ingest([source])

    class FakeProvider:
        def __init__(self, **_: object) -> None:
            pass

        async def generate(self, **kwargs: object) -> GeneratedResult:
            sources = kwargs["sources"]
            assert isinstance(sources, list)
            evidence_ref = sources[0].ref
            route = kwargs["route"]
            if route == AssistantRoute.CREATE_NOTE:
                proposal = GeneratedProposal(
                    operation="create_note",
                    target_id=None,
                    name="Brief.md",
                    content="# Brief\n\nCreated locally.",
                    tag_ids=(),
                    preview="brief",
                    reason="test",
                    source_refs=(evidence_ref,),
                )
            else:
                target = next(item.note_id for item in sources if item.ref == "target-note")
                proposal = GeneratedProposal(
                    operation="update_note",
                    target_id=target,
                    name=None,
                    content=None,
                    tag_ids=(),
                    preview="update",
                    reason="test",
                    source_refs=(evidence_ref,),
                    patches=(
                        SectionPatch(section="Risks", operation="add", content="Local risk."),
                    ),
                )
            return GeneratedResult(kind="proposal", proposal=proposal)

    monkeypatch.setattr("ai_notes.local_lab.LocalQwenChatProvider", FakeProvider)
    output_dir = tmp_path / "output"
    notes_dir = tmp_path / "notes"
    created = await run_note_action(
        lab=lab,
        route=AssistantRoute.CREATE_NOTE,
        prompt="Create a brief",
        qwen_base_url="http://local.test/v1",
        qwen_model="test",
        output_dir=output_dir,
        notes_dir=notes_dir,
        apply=True,
    )
    assert created.read_text(encoding="utf-8") == "# Brief\n\nCreated locally.\n"

    updated = await run_note_action(
        lab=lab,
        route=AssistantRoute.UPDATE_NOTE,
        prompt="Add risks",
        qwen_base_url="http://local.test/v1",
        qwen_model="test",
        output_dir=output_dir,
        notes_dir=notes_dir,
        target_note=created,
        apply=True,
    )
    assert updated == created
    assert "# Risks\nLocal risk." in created.read_text(encoding="utf-8")
    assert (output_dir / "note_proposal.json").is_file()
