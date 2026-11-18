"""Local-only ingestion and note-action harness for evaluation.

This module intentionally has no database, Drive, or HTTP API dependency. It
uses the production document extraction, chunking, embedding, and online
nearest-centroid assignment primitives, then writes inspectable local artifacts.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import html
import json
import mimetypes
import re
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ai_kit.documents import (
    GOOGLE_DOCUMENT_MIME_TYPE,
    PDF_MIME_TYPES,
    TEXT_MIME_TYPES,
    DoclingDocumentConverter,
    chunk_document,
    extract_native_text,
    extract_pdf_document,
    retrieval_text,
)
from ai_kit.embeddings import EmbeddingEncoder, SentenceTransformerEmbeddingEncoder

from ai_notes.integrations.generative_ai import (
    GeneratedProposal,
    GroundingSource,
    LocalQwenChatProvider,
)
from ai_notes.services.assistant import AssistantService
from ai_notes.services.assistant_routes import AssistantRoute
from ai_notes.services.retrieval import (
    RetrievalService,
    assign_nearest_centroid,
    split_cluster_in_two,
)

KNOWLEDGE_BASE_FORMAT_VERSION = 2


@dataclass
class LocalCluster:
    id: str
    label: str
    centroid: list[float]
    member_count: int = 0


@dataclass
class LocalChunk:
    id: str
    source_path: str
    source_name: str
    source_revision: str
    ordinal: int
    text: str
    section_path: tuple[str, ...]
    line_start: int | None
    line_end: int | None
    page_start: int | None
    page_end: int | None
    vector: list[float]
    cluster_id: str
    cluster_similarity: float


@dataclass(frozen=True)
class LocalStageTiming:
    """Elapsed time for one local ingestion stage, without source content."""

    source_path: str
    stage: str
    seconds: float


@dataclass
class LocalKnowledgeLab:
    """In-memory equivalent of the production extraction-to-cluster path."""

    encoder: EmbeddingEncoder
    threshold: float = 0.78
    cluster_size_cap: int = 20
    embedding_batch_size: int = 8
    converter: DoclingDocumentConverter = field(
        default_factory=lambda: DoclingDocumentConverter(
            reuse_pipeline=True,
        )
    )
    clusters: list[LocalCluster] = field(default_factory=list)
    chunks: list[LocalChunk] = field(default_factory=list)
    timings: list[LocalStageTiming] = field(default_factory=list)

    async def ingest(self, paths: Iterable[Path]) -> None:
        """Extract, chunk, embed, and assign local files without durable state."""
        if self.embedding_batch_size < 1:
            raise ValueError("local_embedding_batch_size_must_be_positive")
        ingestion_started = time.perf_counter()
        for path in _expand_paths(paths):
            source_started = time.perf_counter()
            mime_type = _mime_type(path)
            stage_started = time.perf_counter()
            raw = path.read_bytes()
            self._record_timing(path, "read", stage_started)
            stage_started = time.perf_counter()
            if mime_type in TEXT_MIME_TYPES | {GOOGLE_DOCUMENT_MIME_TYPE}:
                document = extract_native_text(raw, mime_type=mime_type)
            elif mime_type in PDF_MIME_TYPES:
                document = await asyncio.to_thread(
                    extract_pdf_document,
                    raw,
                    mime_type=mime_type,
                    filename=path.name,
                    converter=self.converter,
                )
            else:
                raise ValueError(f"unsupported_local_mime_type:{path.name}:{mime_type}")
            self._record_timing(path, "extract", stage_started)
            stage_started = time.perf_counter()
            parts = list(chunk_document(document))
            self._record_timing(path, "chunk", stage_started)
            stage_started = time.perf_counter()
            vectors = self.encoder.encode_many(
                [retrieval_text(part.path, part.text) for part in parts],
                batch_size=self.embedding_batch_size,
            )
            self._record_timing(path, "embed", stage_started)
            if len(vectors) != len(parts):
                raise ValueError(f"embedding_count_mismatch:{path.name}")
            for ordinal, (part, encoded_vector) in enumerate(zip(parts, vectors, strict=True)):
                vector = list(encoded_vector)
                if not vector:
                    raise ValueError(f"empty_embedding:{path.name}:{ordinal}")
                stage_started = time.perf_counter()
                assignment = assign_nearest_centroid(
                    vector=vector,
                    centroids=[cluster.centroid for cluster in self.clusters],
                    member_counts=[cluster.member_count for cluster in self.clusters],
                    threshold=self.threshold,
                )
                if assignment.cluster_index is None:
                    cluster = LocalCluster(
                        id=f"cluster-{len(self.clusters) + 1:03d}",
                        label=_cluster_label(part.path),
                        centroid=assignment.centroid,
                    )
                    self.clusters.append(cluster)
                elif self.clusters[assignment.cluster_index].member_count < self.cluster_size_cap:
                    cluster = self.clusters[assignment.cluster_index]
                    cluster.centroid = assignment.centroid
                else:
                    cluster = self._split_cluster(
                        parent=self.clusters[assignment.cluster_index],
                        incoming=LocalChunk(
                            id=_chunk_id(path, ordinal),
                            source_path=str(path),
                            source_name=path.name,
                            source_revision=_file_revision(path),
                            ordinal=ordinal,
                            text=part.text,
                            section_path=tuple(part.path),
                            line_start=part.line_start,
                            line_end=part.line_end,
                            page_start=part.page_start,
                            page_end=part.page_end,
                            vector=vector,
                            cluster_id="",
                            cluster_similarity=0.0,
                        ),
                    )
                    self._record_timing(path, "cluster", stage_started)
                    continue
                cluster.member_count += 1
                self.chunks.append(
                    LocalChunk(
                        id=_chunk_id(path, ordinal),
                        source_path=str(path),
                        source_name=path.name,
                        source_revision=_file_revision(path),
                        ordinal=ordinal,
                        text=part.text,
                        section_path=tuple(part.path),
                        line_start=part.line_start,
                        line_end=part.line_end,
                        page_start=part.page_start,
                        page_end=part.page_end,
                        vector=vector,
                        cluster_id=cluster.id,
                        cluster_similarity=assignment.similarity,
                    )
                )
                self._record_timing(path, "cluster", stage_started)
            self._record_timing(path, "total", source_started)
        self.timings.append(
            LocalStageTiming(
                source_path="",
                stage="total_ingestion",
                seconds=time.perf_counter() - ingestion_started,
            )
        )

    @classmethod
    def load_knowledge_base(cls, path: Path, *, encoder: EmbeddingEncoder) -> LocalKnowledgeLab:
        """Load an inspect-generated index without reprocessing its source files."""
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload["format_version"] not in {1, KNOWLEDGE_BASE_FORMAT_VERSION}:
                raise ValueError("unsupported_local_knowledge_base_format")
            clusters = [LocalCluster(**cluster) for cluster in payload["clusters"]]
            chunks = [
                LocalChunk(**{**chunk, "section_path": tuple(chunk["section_path"])})
                for chunk in payload["chunks"]
            ]
            return cls(
                encoder=encoder,
                threshold=float(payload["cluster_threshold"]),
                cluster_size_cap=int(payload.get("cluster_size_cap", 20)),
                clusters=clusters,
                chunks=chunks,
            )
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError("invalid_local_knowledge_base") from error

    def _split_cluster(self, *, parent: LocalCluster, incoming: LocalChunk) -> LocalCluster:
        """Replace an overflowing local cluster with exactly two semantic children."""
        members = [chunk for chunk in self.chunks if chunk.cluster_id == parent.id]
        split = split_cluster_in_two(
            vectors=[chunk.vector for chunk in members] + [incoming.vector]
        )
        sibling = LocalCluster(
            id=f"cluster-{len(self.clusters) + 1:03d}",
            label="Untitled topic",
            centroid=split.centroids[1],
        )
        self.clusters.append(sibling)
        parent.centroid = split.centroids[0]
        parent.member_count = 0
        sibling.member_count = 0
        for index, chunk in enumerate(members + [incoming]):
            child = parent if split.assignments[index] == 0 else sibling
            chunk.cluster_id = child.id
            chunk.cluster_similarity = RetrievalService._cosine(
                tuple(chunk.vector), tuple(child.centroid)
            )
            child.member_count += 1
        parent.label = _cluster_label(
            next(
                chunk.section_path
                for chunk in members + [incoming]
                if chunk.cluster_id == parent.id
            )
        )
        sibling.label = _cluster_label(
            next(
                chunk.section_path
                for chunk in members + [incoming]
                if chunk.cluster_id == sibling.id
            )
        )
        self.chunks.append(incoming)
        return parent

    def _record_timing(self, path: Path, stage: str, started: float) -> None:
        self.timings.append(
            LocalStageTiming(
                source_path=str(path),
                stage=stage,
                seconds=time.perf_counter() - started,
            )
        )

    def context(
        self, prompt: str, *, topic_limit: int = 5, chunks_per_topic: int = 4
    ) -> list[LocalChunk]:
        """Mirror create-note cluster ranking, retaining chunks as the evidence."""
        query = list(self.encoder.encode(prompt))
        ranked = sorted(
            self.clusters,
            key=lambda cluster: RetrievalService._cosine(tuple(query), tuple(cluster.centroid)),
            reverse=True,
        )[:topic_limit]
        selected_ids = {cluster.id for cluster in ranked}
        selected: list[LocalChunk] = []
        for cluster in ranked:
            members = [chunk for chunk in self.chunks if chunk.cluster_id == cluster.id]
            members.sort(key=lambda chunk: chunk.cluster_similarity, reverse=True)
            selected.extend(members[:chunks_per_topic])
        if not selected_ids:
            return []
        return selected

    def write_report(self, output_dir: Path) -> None:
        """Write Excel-openable CSVs plus a self-contained HTML cluster browser."""
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(
            output_dir / "clusters.csv",
            [
                {
                    "cluster_id": cluster.id,
                    "label": cluster.label,
                    "member_count": cluster.member_count,
                }
                for cluster in self.clusters
            ],
            ["cluster_id", "label", "member_count"],
        )
        _write_csv(
            output_dir / "chunks.csv",
            [
                {
                    "chunk_id": chunk.id,
                    "cluster_id": chunk.cluster_id,
                    "cluster_similarity": f"{chunk.cluster_similarity:.6f}",
                    "source_path": chunk.source_path,
                    "section_path": " > ".join(chunk.section_path),
                    "line_start": chunk.line_start or "",
                    "line_end": chunk.line_end or "",
                    "page_start": chunk.page_start or "",
                    "page_end": chunk.page_end or "",
                    "text": chunk.text,
                }
                for chunk in self.chunks
            ],
            [
                "chunk_id",
                "cluster_id",
                "cluster_similarity",
                "source_path",
                "section_path",
                "line_start",
                "line_end",
                "page_start",
                "page_end",
                "text",
            ],
        )
        _write_csv(
            output_dir / "timings.csv",
            [
                {
                    "source_path": timing.source_path,
                    "stage": timing.stage,
                    "seconds": f"{timing.seconds:.6f}",
                }
                for timing in self.timings
            ],
            ["source_path", "stage", "seconds"],
        )
        (output_dir / "knowledge-base.json").write_text(
            json.dumps(
                {
                    "format_version": KNOWLEDGE_BASE_FORMAT_VERSION,
                    "cluster_threshold": self.threshold,
                    "cluster_size_cap": self.cluster_size_cap,
                    "clusters": [asdict(cluster) for cluster in self.clusters],
                    "chunks": [asdict(chunk) for chunk in self.chunks],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (output_dir / "report.html").write_text(self._html_report(), encoding="utf-8")

    def write_evaluation_report(self, output_dir: Path, prompts: list[dict[str, str]]) -> None:
        """Write label-free evidence provenance for later gold-set scoring."""
        output_dir.mkdir(parents=True, exist_ok=True)
        prompt_rows: list[dict[str, object]] = []
        for item in prompts:
            prompt = item["prompt"]
            query = tuple(self.encoder.encode(prompt))
            ranked = sorted(
                self.clusters,
                key=lambda cluster: RetrievalService._cosine(query, tuple(cluster.centroid)),
                reverse=True,
            )[:5]
            selected = self.context(prompt)
            prompt_rows.append(
                {
                    "id": item.get("id", prompt),
                    "prompt": prompt,
                    "selected_cluster_ids": [cluster.id for cluster in ranked],
                    "selected_chunks": [
                        {
                            "chunk_id": chunk.id,
                            "cluster_id": chunk.cluster_id,
                            "source_path": chunk.source_path,
                            "section_path": list(chunk.section_path),
                            "line_start": chunk.line_start,
                            "line_end": chunk.line_end,
                            "text": chunk.text,
                        }
                        for chunk in selected
                    ],
                    "evidence_diversity": {
                        "distinct_sources": len({chunk.source_path for chunk in selected}),
                        "distinct_sections": len(
                            {(chunk.source_path, chunk.section_path) for chunk in selected}
                        ),
                    },
                }
            )
        payload = {
            "report_version": 1,
            "configuration": {
                "cluster_threshold": self.threshold,
                "cluster_size_cap": self.cluster_size_cap,
            },
            "cluster_summary": [
                {
                    "cluster_id": cluster.id,
                    "label": cluster.label,
                    "member_count": cluster.member_count,
                }
                for cluster in self.clusters
            ],
            "metrics_status": {
                "evidence_diversity": "available",
                "citation_entailment": "review against selected_chunks",
                "recall_precision_ndcg": "pending_gold_dataset",
                "note_outcome_metrics": "pending_expected_results",
            },
            "prompts": prompt_rows,
        }
        (output_dir / "evaluation-report.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        lines = [
            "# Cluster Cap Evaluation Report",
            "",
            f"- Cluster size cap: {self.cluster_size_cap}",
            f"- Similarity threshold: {self.threshold}",
            "",
            "## Gold-label status",
            "",
            "Recall, precision, nDCG, and note outcomes are pending the golden dataset.",
            "",
            "## Evidence packets",
        ]
        for row in prompt_rows:
            lines.extend(
                ["", f"### {row['id']}", "", f"Prompt: {row['prompt']}", "", "Selected chunks:"]
            )
            lines.extend(
                "- `"
                + str(chunk["chunk_id"])
                + "` — "
                + str(chunk["source_path"])
                + " / "
                + " > ".join(chunk["section_path"])
                for chunk in row["selected_chunks"]
            )
        (output_dir / "evaluation-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _html_report(self) -> str:
        members = {cluster.id: [] for cluster in self.clusters}
        for chunk in self.chunks:
            members.setdefault(chunk.cluster_id, []).append(chunk)
        cards = "".join(
            "<section class='cluster'>"
            f"<h2>{html.escape(cluster.label)}</h2>"
            f"<p><code>{html.escape(cluster.id)}</code> · {cluster.member_count} chunks</p>"
            + "".join(
                "<article><strong>"
                + html.escape(chunk.source_name)
                + "</strong><small>"
                + html.escape(" > ".join(chunk.section_path) or "No heading")
                + f" · similarity {chunk.cluster_similarity:.3f}</small><pre>"
                + html.escape(chunk.text)
                + "</pre></article>"
                for chunk in members.get(cluster.id, [])
            )
            + "</section>"
            for cluster in self.clusters
        )
        styles = """body{font:16px system-ui;margin:2rem;background:#f7f7f8;color:#1d1d21}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:1rem}
.cluster{background:white;border:1px solid #ddd;border-radius:12px;padding:1rem}
h1,h2{margin-top:0}article{border-top:1px solid #eee;padding:.75rem 0}
small{display:block;color:#666;margin:.25rem 0}
pre{white-space:pre-wrap;font:13px ui-monospace;margin:0}
table{border-collapse:collapse;background:white;margin:1rem 0}
th,td{border:1px solid #ddd;padding:.5rem;text-align:left}th{background:#eee}"""
        summary = (
            f"{len(self.chunks)} chunks across {len(self.clusters)} clusters. "
            "CSV files in this folder open in Excel. Timings begin after embedding-model loading."
        )
        timing_rows = "".join(
            "<tr><td>"
            + html.escape(timing.source_path or "All sources")
            + "</td><td>"
            + html.escape(timing.stage)
            + f"</td><td>{timing.seconds:.3f}</td></tr>"
            for timing in self.timings
        )
        return (
            '<!doctype html><html><head><meta charset="utf-8">'
            "<title>Local knowledge clusters</title><style>"
            f"{styles}</style></head><body><h1>Local knowledge clusters</h1><p>{summary}</p>"
            "<h2>Ingestion timing</h2><table><thead><tr><th>Source</th><th>Stage</th>"
            "<th>Seconds</th></tr></thead><tbody>"
            f"{timing_rows}</tbody></table>"
            f'<main class="grid">{cards}</main></body></html>'
        )


async def run_note_action(
    *,
    lab: LocalKnowledgeLab,
    route: AssistantRoute,
    prompt: str,
    qwen_base_url: str,
    qwen_model: str,
    output_dir: Path,
    notes_dir: Path,
    target_note: Path | None = None,
    apply: bool = False,
) -> Path:
    """Create an approval-style local proposal, optionally applying it to Markdown."""
    if route not in {AssistantRoute.CREATE_NOTE, AssistantRoute.UPDATE_NOTE}:
        raise ValueError("unsupported_local_note_action")
    evidence = lab.context(prompt)
    sources = [_grounding_source(chunk) for chunk in evidence]
    target_id: str | None = None
    if route == AssistantRoute.UPDATE_NOTE:
        if target_note is None or not target_note.is_file():
            raise ValueError("update_requires_existing_target_note")
        target_id = str(target_note.resolve())
        sources.append(
            GroundingSource(
                ref="target-note",
                note_id=target_id,
                drive_file_id=target_id,
                name=target_note.name,
                revision_id=_file_revision(target_note),
                content=target_note.read_text(encoding="utf-8"),
                source_type="note",
            )
        )
        prompt = f"{prompt}\n\nFor update_note, set target_id exactly to: {target_id}"
    provider = LocalQwenChatProvider(base_url=qwen_base_url, model=qwen_model, timeout_seconds=120)
    result = await provider.generate(
        prompt=prompt,
        route=route,
        sources=sources,
        instructions=[],
        safety_identifier="local-lab",
    )
    if result.kind != "proposal" or result.proposal is None:
        raise ValueError("local_model_did_not_return_proposal")
    proposal = result.proposal
    expected = "create_note" if route == AssistantRoute.CREATE_NOTE else "update_note"
    if proposal.operation != expected:
        raise ValueError(f"unexpected_local_proposal_operation:{proposal.operation}")
    AssistantService._validate_proposal(
        proposal,
        {target_id} if target_id else set(),
        {source.ref: source for source in sources},
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    proposal_path = output_dir / "note_proposal.json"
    proposal_path.write_text(json.dumps(_proposal_payload(proposal), indent=2), encoding="utf-8")
    if not apply:
        return proposal_path
    notes_dir.mkdir(parents=True, exist_ok=True)
    if route == AssistantRoute.CREATE_NOTE:
        destination = notes_dir / _safe_note_name(proposal.name or "Untitled.md")
        destination.write_text((proposal.content or "").rstrip() + "\n", encoding="utf-8")
        return destination
    assert target_note is not None
    current = target_note.read_text(encoding="utf-8")
    content = proposal.content or AssistantService._apply_section_patches(current, proposal.patches)
    target_note.write_text(content.rstrip() + "\n", encoding="utf-8")
    return target_note


def _grounding_source(chunk: LocalChunk) -> GroundingSource:
    return GroundingSource(
        ref=f"chunk-{chunk.id}",
        note_id=None,
        attachment_id=chunk.source_path,
        source_type="attachment",
        drive_file_id=chunk.source_path,
        name=chunk.source_name,
        revision_id=chunk.source_revision,
        content=chunk.text,
        section_path=chunk.section_path,
        line_start=chunk.line_start,
        line_end=chunk.line_end,
    )


def _proposal_payload(proposal: GeneratedProposal) -> dict[str, object]:
    payload = asdict(proposal)
    payload["source_refs"] = list(proposal.source_refs)
    payload["patches"] = [asdict(patch) for patch in proposal.patches]
    return payload


def _expand_paths(paths: Iterable[Path]) -> list[Path]:
    expanded: list[Path] = []
    for path in paths:
        if path.is_dir():
            expanded.extend(item for item in sorted(path.rglob("*")) if item.is_file())
        elif path.is_file():
            expanded.append(path)
        else:
            raise FileNotFoundError(path)
    return expanded


def _mime_type(path: Path) -> str:
    if path.suffix.casefold() in {".md", ".markdown"}:
        return "text/markdown"
    if path.suffix.casefold() in {".txt", ".text"}:
        return "text/plain"
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def _cluster_label(path: tuple[str, ...]) -> str:
    return (path[-1].strip() if path and path[-1].strip() else "Untitled topic")[:255]


def _chunk_id(path: Path, ordinal: int) -> str:
    digest = hashlib.sha256(f"{path.resolve()}:{ordinal}".encode()).hexdigest()[:12]
    return f"chunk-{digest}"


def _file_revision(path: Path) -> str:
    stat = path.stat()
    return f"local-{stat.st_mtime_ns}-{stat.st_size}"


def _safe_note_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._ -]+", "-", name).strip(" .-") or "Untitled"
    return stem if stem.casefold().endswith(".md") else f"{stem}.md"


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run AI Notes ingestion locally without Drive or a DB."
    )
    parser.add_argument("action", choices=("inspect", "create", "update"))
    parser.add_argument("sources", nargs="*", type=Path, help="Files or folders to ingest.")
    parser.add_argument(
        "--knowledge-base",
        type=Path,
        help="Reuse an inspect-generated knowledge-base.json without re-ingesting sources.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(".local/lab-output"))
    parser.add_argument(
        "--embedding-model",
        type=Path,
        default=Path(".local/models/huggingface/BAAI-bge-small-en-v1.5"),
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=8,
        help="Chunks embedded per local model call; use 8 for an 8 GB machine.",
    )
    parser.add_argument("--cluster-threshold", type=float, default=0.78)
    parser.add_argument(
        "--cluster-size-cap",
        type=int,
        default=20,
        help="Maximum members before a matching cluster is split into two children.",
    )
    parser.add_argument(
        "--evaluation-prompts",
        type=Path,
        help='JSON array of {"id": "...", "prompt": "..."} objects for evidence reports.',
    )
    parser.add_argument("--prompt")
    parser.add_argument("--qwen-base-url")
    parser.add_argument("--qwen-model", default="qwen3-1.7b")
    parser.add_argument("--notes-dir", type=Path, default=Path(".local/lab-notes"))
    parser.add_argument("--target-note", type=Path)
    parser.add_argument(
        "--apply", action="store_true", help="Apply the proposal to local Markdown after review."
    )
    return parser


async def _main_async(args: argparse.Namespace) -> int:
    if args.knowledge_base and args.sources:
        raise ValueError("local_knowledge_base_cannot_be_combined_with_sources")
    if not args.knowledge_base and not args.sources:
        raise ValueError("local_lab_requires_sources_or_knowledge_base")
    if args.cluster_size_cap < 2:
        raise ValueError("local_cluster_size_cap_must_be_at_least_two")
    if args.embedding_batch_size < 1:
        raise ValueError("local_embedding_batch_size_must_be_positive")
    encoder = SentenceTransformerEmbeddingEncoder(args.embedding_model)
    if args.knowledge_base:
        if args.action == "inspect":
            raise ValueError("local_inspect_requires_sources")
        lab = LocalKnowledgeLab.load_knowledge_base(args.knowledge_base, encoder=encoder)
        print(f"Loaded local knowledge base: {args.knowledge_base}")
    else:
        lab = LocalKnowledgeLab(
            encoder=encoder,
            threshold=args.cluster_threshold,
            cluster_size_cap=args.cluster_size_cap,
            embedding_batch_size=args.embedding_batch_size,
        )
        await lab.ingest(args.sources)
        lab.write_report(args.output_dir)
    evaluation_prompts = _load_evaluation_prompts(args.evaluation_prompts)
    if args.prompt:
        evaluation_prompts.append({"id": f"{args.action}-prompt", "prompt": args.prompt})
    if evaluation_prompts:
        lab.write_evaluation_report(args.output_dir, evaluation_prompts)
    if args.action == "inspect":
        print(f"Wrote local cluster report and knowledge base: {args.output_dir}")
        return 0
    if not args.prompt or not args.qwen_base_url:
        raise ValueError("local_note_actions_require_prompt_and_qwen_base_url")
    if args.action == "update" and args.target_note is None:
        raise ValueError("local_update_requires_target_note")
    route = AssistantRoute.CREATE_NOTE if args.action == "create" else AssistantRoute.UPDATE_NOTE
    result = await run_note_action(
        lab=lab,
        route=route,
        prompt=args.prompt,
        qwen_base_url=args.qwen_base_url,
        qwen_model=args.qwen_model,
        output_dir=args.output_dir,
        notes_dir=args.notes_dir,
        target_note=getattr(args, "target_note", None),
        apply=args.apply,
    )
    print(f"Wrote local note artifact: {result}")
    return 0


def _load_evaluation_prompts(path: Path | None) -> list[dict[str, str]]:
    if path is None:
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError
        prompts = [
            {"id": str(item.get("id", item["prompt"])), "prompt": str(item["prompt"])}
            for item in payload
            if isinstance(item, dict)
            and isinstance(item.get("prompt"), str)
            and item["prompt"].strip()
        ]
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("invalid_evaluation_prompts") from error
    if not prompts:
        raise ValueError("evaluation_prompts_empty")
    return prompts


def main() -> None:
    args = _parser().parse_args()
    raise SystemExit(asyncio.run(_main_async(args)))


if __name__ == "__main__":
    main()
