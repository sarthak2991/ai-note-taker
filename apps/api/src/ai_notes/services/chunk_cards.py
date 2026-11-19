"""Heading-aware local-LLM cards and deterministic evidence coverage planning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import (
    Attachment,
    ChunkCard,
    ChunkCluster,
    ChunkClusterMember,
    ContentChunk,
    ContentEmbedding,
    ContentExtraction,
    Note,
    NoteVersion,
)


class ChunkCardProvider(Protocol):
    provider_name: str
    model: str

    async def describe_chunks(
        self, *, chunks: list[dict[str, object]]
    ) -> list[dict[str, object]]: ...

    def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool: ...


@dataclass(frozen=True)
class ChunkCardData:
    """Portable card output shared by database and local-lab ingestion."""

    description: str
    importance: str
    coverage_roles: tuple[str, ...]
    model_revision: str | None = None


@dataclass(frozen=True)
class CardSelectionCandidate:
    """A persistence-neutral candidate for heading-aware evidence selection."""

    section_path: tuple[str, ...]
    description: str
    importance: str
    ordinal: int
    source_order: str
    value: object


@dataclass(frozen=True)
class CardContext:
    labels: tuple[str, ...]
    chunks: tuple[tuple[ContentChunk, str | None, str | None, str, str, str], ...]


async def describe_chunk_cards(
    provider: ChunkCardProvider, *, chunks: list[dict[str, object]], batch_size: int = 6
) -> dict[str, ChunkCardData]:
    """Describe complete heading sections in bounded, provider-aware batches."""
    if batch_size < 1:
        raise ValueError("chunk_card_batch_size_must_be_positive")
    cards: dict[str, ChunkCardData] = {}
    outline = tuple(dict.fromkeys(str(chunk.get("heading") or "Untitled") for chunk in chunks))
    by_heading: dict[str, list[dict[str, object]]] = {}
    for chunk in chunks:
        by_heading.setdefault(str(chunk.get("heading") or "Untitled"), []).append(chunk)
    batch: list[dict[str, object]] = []
    for section in by_heading.values():
        # A section is preferred as one unit, but a Free-tier request may not
        # fit all of it. Add contiguous chunks until the next one would exceed
        # the active model budget, then carry the remainder to the next call.
        for source_chunk in section:
            chunk = {**source_chunk, "document_outline": outline}
            candidate = batch + [chunk]
            estimate = sum(max(1, len(str(value["text"])) // 4) for value in candidate)
            accepts = getattr(provider, "can_accept", lambda **_: True)
            if batch and (
                len(candidate) > batch_size
                or not accepts(estimated_input_tokens=estimate, chunk_count=len(candidate))
            ):
                output = await provider.describe_chunks(chunks=batch)
                by_id = {str(value["chunk_id"]): value for value in output}
                for value in batch:
                    chunk_id = str(value["chunk_id"])
                    card = by_id.get(chunk_id)
                    if card is None:
                        raise ValueError("missing_chunk_card")
                    cards[chunk_id] = ChunkCardData(
                        str(card["description"]),
                        str(card["importance"]),
                        tuple(str(role) for role in card["coverage_roles"]),
                        str(card.get("_model")) if card.get("_model") else None,
                    )
                batch = []
            batch.append(chunk)
    if batch:
        output = await provider.describe_chunks(chunks=batch)
        by_id = {str(value["chunk_id"]): value for value in output}
        for chunk in batch:
            chunk_id = str(chunk["chunk_id"])
            card = by_id.get(chunk_id)
            if card is None:
                raise ValueError("missing_chunk_card")
            cards[chunk_id] = ChunkCardData(
                str(card["description"]),
                str(card["importance"]),
                tuple(str(role) for role in card["coverage_roles"]),
                str(card.get("_model")) if card.get("_model") else None,
            )
    return cards


def select_card_candidates(
    candidates: list[CardSelectionCandidate], *, instruction: str, max_chunks_per_heading: int = 5
) -> list[CardSelectionCandidate]:
    """Apply the production card relevance, importance, and heading-coverage policy."""
    if max_chunks_per_heading < 1:
        raise ValueError("max_chunks_per_heading_must_be_positive")
    terms = set(instruction.casefold().split())
    weights = {"core": 3, "supporting": 2, "boilerplate": 1}
    ranked = sorted(
        candidates,
        key=lambda candidate: (
            weights.get(candidate.importance, 0),
            len(
                terms
                & set(
                    (candidate.description + " " + " ".join(candidate.section_path))
                    .casefold()
                    .split()
                )
            ),
            -candidate.ordinal,
        ),
        reverse=True,
    )
    counts: dict[tuple[str, ...], int] = {}
    selected = []
    for candidate in ranked:
        heading = candidate.section_path or ("Untitled",)
        if counts.get(heading, 0) >= max_chunks_per_heading:
            continue
        counts[heading] = counts.get(heading, 0) + 1
        selected.append(candidate)
    return sorted(selected, key=lambda candidate: (candidate.source_order, candidate.ordinal))


class ChunkCardService:
    def __init__(self, *, provider: ChunkCardProvider, batch_size: int = 24) -> None:
        self.provider = provider
        self.batch_size = batch_size

    async def describe(self, session: AsyncSession, *, chunks: list[ContentChunk]) -> None:
        pending = []
        model_revisions = tuple(getattr(self.provider, "models", (self.provider.model,)))
        for chunk in chunks:
            exists = await session.scalar(
                select(ChunkCard).where(
                    ChunkCard.content_chunk_id == chunk.id,
                    ChunkCard.model_name == self.provider.provider_name,
                    ChunkCard.model_revision.in_(model_revisions),
                    ChunkCard.input_checksum == chunk.content_checksum,
                )
            )
            if exists is None:
                pending.append(chunk)
        cards = await describe_chunk_cards(
            self.provider,
            chunks=[
                {
                    "chunk_id": chunk.id,
                    "heading": " > ".join(chunk.section_path or ()),
                    "text": chunk.text,
                }
                for chunk in pending
            ],
            batch_size=self.batch_size,
        )
        for chunk in pending:
            card = cards[chunk.id]
            session.add(
                ChunkCard(
                    workspace_id=chunk.workspace_id,
                    content_chunk_id=chunk.id,
                    model_name=self.provider.provider_name,
                    model_revision=card.model_revision or self.provider.model,
                    input_checksum=chunk.content_checksum,
                    description=card.description,
                    importance=card.importance,
                    coverage_roles=list(card.coverage_roles),
                )
            )


class CardContextBuilder:
    """Select cited create-note evidence from revision-scoped semantic clusters."""

    def __init__(
        self,
        *,
        provider_name: str,
        model: str | tuple[str, ...],
        cluster_similarity_threshold: float = 0.42,
        chunk_similarity_threshold: float = 0.35,
    ) -> None:
        self.provider_name = provider_name
        self.models = (model,) if isinstance(model, str) else model
        self.cluster_similarity_threshold = cluster_similarity_threshold
        self.chunk_similarity_threshold = chunk_similarity_threshold

    async def build(
        self,
        session: AsyncSession,
        *,
        workspace_id: str,
        instruction: str,
        note_revisions: dict[str, str],
        attachment_revisions: dict[str, str],
        query_vector: tuple[float, ...] = (),
    ) -> CardContext | None:
        rows = await self._rows(session, workspace_id, note_revisions, attachment_revisions)
        if not rows:
            return None
        selected, cluster_labels = await self._select_cluster_evidence(
            session, rows=rows, query_vector=query_vector
        )
        selected_rows = [candidate.value for candidate in selected]
        labels = cluster_labels or tuple(
            dict.fromkeys(" > ".join(row[0].section_path or ("Untitled",)) for row in selected_rows)
        )
        return CardContext(
            labels,
            tuple(
                (chunk, note_id, attachment_id, source_type, revision_id, card.description)
                for chunk, card, note_id, attachment_id, source_type, revision_id in selected_rows
            ),
        )

    async def _select_cluster_evidence(self, session: AsyncSession, *, rows, query_vector):
        """Use relevant clusters; retain complete core/supporting coverage if none match."""
        candidates = [
            CardSelectionCandidate(
                section_path=tuple(row[0].section_path or ()),
                description=row[1].description,
                importance=row[1].importance,
                ordinal=row[0].ordinal,
                source_order=row[5],
                value=row,
            )
            for row in rows
            if row[1].importance in {"core", "supporting"}
        ]
        if not candidates:
            return [], ()
        # A missing local embedding must not make a selected document disappear.
        if not query_vector:
            return sorted(candidates, key=lambda value: (value.source_order, value.ordinal)), ()
        chunk_ids = [candidate.value[0].id for candidate in candidates]
        memberships = list(
            await session.execute(
                select(ChunkCluster, ChunkClusterMember, ContentEmbedding)
                .join(ChunkClusterMember, ChunkClusterMember.chunk_cluster_id == ChunkCluster.id)
                .outerjoin(
                    ContentEmbedding,
                    (ContentEmbedding.content_chunk_id == ChunkClusterMember.content_chunk_id)
                    & (ContentEmbedding.status == "indexed"),
                )
                .where(ChunkClusterMember.content_chunk_id.in_(chunk_ids))
            )
        )
        cluster_scores: dict[str, float] = {}
        cluster_labels: dict[str, str] = {}
        chunk_scores: dict[str, float] = {}
        chunk_clusters: dict[str, str] = {}
        for cluster, member, embedding in memberships:
            cluster_score = self._cosine(query_vector, tuple(cluster.centroid_vector or ()))
            cluster_scores[cluster.id] = cluster_score
            cluster_labels[cluster.id] = cluster.label
            if embedding and embedding.vector_data:
                chunk_scores[member.content_chunk_id] = max(
                    chunk_scores.get(member.content_chunk_id, -1.0),
                    self._cosine(query_vector, tuple(embedding.vector_data)),
                )
            chunk_clusters[member.content_chunk_id] = cluster.id
        selected_cluster_ids = {
            cluster_id
            for cluster_id, score in cluster_scores.items()
            if score >= self.cluster_similarity_threshold
        }
        if not selected_cluster_ids:
            return sorted(candidates, key=lambda value: (value.source_order, value.ordinal)), ()
        selected = [
            candidate
            for candidate in candidates
            if chunk_clusters.get(candidate.value[0].id) in selected_cluster_ids
            and chunk_scores.get(candidate.value[0].id, -1.0) >= self.chunk_similarity_threshold
        ]
        # A relevant cluster with no individually close core/supporting chunks is not evidence.
        return (
            sorted(selected, key=lambda value: (value.source_order, value.ordinal)),
            tuple(cluster_labels[value] for value in selected_cluster_ids),
        )

    @staticmethod
    def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
        if not left or len(left) != len(right):
            return -1.0
        denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(
            sum(value * value for value in right)
        )
        return (
            sum(a * b for a, b in zip(left, right, strict=True)) / denominator
            if denominator
            else -1.0
        )

    async def _rows(
        self,
        session: AsyncSession,
        workspace_id: str,
        note_revisions: dict[str, str],
        attachment_revisions: dict[str, str],
    ):
        base = [
            ChunkCard.workspace_id == workspace_id,
            ChunkCard.model_name == self.provider_name,
            ChunkCard.model_revision.in_(self.models),
        ]
        result = []
        if note_revisions:
            rows = await session.execute(
                select(ContentChunk, ChunkCard, Note, NoteVersion)
                .join(ChunkCard, ChunkCard.content_chunk_id == ContentChunk.id)
                .join(ContentExtraction, ContentExtraction.id == ContentChunk.content_extraction_id)
                .join(NoteVersion, NoteVersion.id == ContentExtraction.note_version_id)
                .join(Note, Note.id == NoteVersion.note_id)
                .where(
                    *base,
                    Note.id.in_(note_revisions),
                    NoteVersion.drive_revision_id.in_(note_revisions.values()),
                    ContentExtraction.source_revision_id == NoteVersion.drive_revision_id,
                )
            )
            result.extend(
                (chunk, card, note.id, None, "note", version.drive_revision_id)
                for chunk, card, note, version in rows
            )
        if attachment_revisions:
            rows = await session.execute(
                select(ContentChunk, ChunkCard, Attachment, ContentExtraction)
                .join(ChunkCard, ChunkCard.content_chunk_id == ContentChunk.id)
                .join(ContentExtraction, ContentExtraction.id == ContentChunk.content_extraction_id)
                .join(Attachment, Attachment.id == ContentExtraction.attachment_id)
                .where(
                    *base,
                    Attachment.id.in_(attachment_revisions),
                    ContentExtraction.source_revision_id.in_(attachment_revisions.values()),
                    ContentExtraction.status == "indexed",
                )
            )
            result.extend(
                (
                    chunk,
                    card,
                    None,
                    attachment.id,
                    "attachment",
                    extraction.source_revision_id or "",
                )
                for chunk, card, attachment, extraction in rows
            )
        return result
