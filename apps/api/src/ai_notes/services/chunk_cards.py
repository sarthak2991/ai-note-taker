"""Heading-aware local-LLM cards and deterministic evidence coverage planning."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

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
)

logger = logging.getLogger(__name__)


class ChunkCardProvider(Protocol):
    provider_name: str
    model: str

    async def describe_chunks(
        self, *, chunks: list[dict[str, object]]
    ) -> list[dict[str, object]]: ...

    def can_accept(self, *, estimated_input_tokens: int, chunk_count: int) -> bool: ...

    def estimate_input_tokens(self, *, chunks: list[dict[str, object]]) -> int: ...


class ChunkReranker(Protocol):
    """Score an instruction/chunk pair for final create-note ordering."""

    def score(self, instruction: str, chunks: list[str]) -> list[float]: ...


class CrossEncoderChunkReranker:
    """Lazy local cross-encoder wrapper so API startup does not load model weights."""

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = str(model_path)
        self._model: Any | None = None

    def score(self, instruction: str, chunks: list[str]) -> list[float]:
        if not chunks:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_path)
        return [
            1.0 / (1.0 + math.exp(-float(score)))
            for score in self._model.predict(
                [(instruction, chunk) for chunk in chunks], show_progress_bar=False
            )
        ]


@dataclass(frozen=True)
class ChunkCardData:
    """Portable card output shared by database and local-lab ingestion."""

    description: str
    importance: str
    coverage_roles: tuple[str, ...]
    topics: tuple[str, ...] = ()
    has_equation: bool = False
    has_table: bool = False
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
    provider: ChunkCardProvider,
    *,
    chunks: list[dict[str, object]],
    batch_size: int | None = None,
    on_quota_wait: Callable[[int], Awaitable[None]] | None = None,
) -> dict[str, ChunkCardData]:
    """Describe sections in batches sized from the provider's complete request estimate."""
    if batch_size is not None and batch_size < 1:
        raise ValueError("chunk_card_batch_size_must_be_positive")
    cards: dict[str, ChunkCardData] = {}
    by_heading: dict[str, list[dict[str, object]]] = {}
    for chunk in chunks:
        by_heading.setdefault(str(chunk.get("heading") or "Untitled"), []).append(chunk)
    batch: list[dict[str, object]] = []
    for section in by_heading.values():
        # A section is preferred as one unit, but a Free-tier request may not
        # fit all of it. Add contiguous chunks until the next one would exceed
        # the active model budget, then carry the remainder to the next call.
        for source_chunk in section:
            chunk = dict(source_chunk)
            candidate = batch + [chunk]
            estimate_request = getattr(provider, "estimate_input_tokens", None)
            estimate = (
                estimate_request(chunks=candidate)
                if callable(estimate_request)
                else sum(max(1, len(str(value["text"])) // 4) for value in candidate) + 700
            )
            accepts = getattr(provider, "can_accept", lambda **_: True)
            if batch and (
                (batch_size is not None and len(candidate) > batch_size)
                or not accepts(estimated_input_tokens=estimate, chunk_count=len(candidate))
            ):
                await _describe_batch(provider, batch, cards, on_quota_wait)
                batch = []
            batch.append(chunk)
    if batch:
        await _describe_batch(provider, batch, cards, on_quota_wait)
    return cards


async def _describe_batch(
    provider: ChunkCardProvider,
    batch: list[dict[str, object]],
    cards: dict[str, ChunkCardData],
    on_quota_wait: Callable[[int], Awaitable[None]] | None,
) -> None:
    """Describe one batch, optionally letting a local caller wait for provider quota."""
    while True:
        try:
            output = await provider.describe_chunks(chunks=batch)
            break
        except RuntimeError as error:
            retry_after_seconds = getattr(error, "retry_after_seconds", None)
            if on_quota_wait is None or not isinstance(retry_after_seconds, int):
                raise
            await on_quota_wait(max(1, retry_after_seconds))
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
            tuple(str(topic) for topic in card.get("topics", [])[:5]),
            bool(card.get("has_equation", False)),
            bool(card.get("has_table", False)),
            str(card.get("_model")) if card.get("_model") else None,
        )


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
    def __init__(self, *, provider: ChunkCardProvider, batch_size: int | None = None) -> None:
        self.provider = provider
        self.batch_size = batch_size

    async def describe(
        self, session: AsyncSession, *, chunks: list[ContentChunk], document_title: str
    ) -> None:
        pending = []
        filename_title = Path(document_title).stem
        root_heading = next(
            (
                chunk.section_path[0].strip()
                for chunk in chunks
                if chunk.section_path and chunk.section_path[0].strip()
            ),
            None,
        )
        normalized_document_title = (
            f"{filename_title} — {root_heading}" if root_heading else filename_title
        )
        document_title_candidates = list(
            dict.fromkeys(value for value in (filename_title, root_heading) if value)
        )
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
                    document_title=normalized_document_title,
                    document_title_candidates=document_title_candidates,
                    section_topic=" > ".join(chunk.section_path or [normalized_document_title]),
                    has_equation=card.has_equation,
                    has_table=card.has_table,
                    importance=card.importance,
                    coverage_roles=list(card.coverage_roles),
                    topics=list(card.topics),
                )
            )


class CardContextBuilder:
    """Select cited create-note evidence from revision-scoped semantic clusters."""

    def __init__(
        self,
        *,
        provider_name: str,
        model: str | tuple[str, ...],
        cluster_similarity_threshold: float = 0.65,
        chunk_similarity_threshold: float = 0.70,
        reranker: ChunkReranker | None = None,
        rerank_retention_fraction: float = 1.0,
        topic_reranker_max_ratio: float = 0.7,
    ) -> None:
        if not 0 < rerank_retention_fraction <= 1:
            raise ValueError("rerank_retention_fraction_must_be_between_zero_and_one")
        self.provider_name = provider_name
        self.models = (model,) if isinstance(model, str) else model
        self.cluster_similarity_threshold = cluster_similarity_threshold
        self.chunk_similarity_threshold = chunk_similarity_threshold
        self.reranker = reranker
        self.rerank_retention_fraction = rerank_retention_fraction
        self.topic_reranker_max_ratio = topic_reranker_max_ratio

    async def build_broad_document_context(
        self,
        session: AsyncSession,
        *,
        workspace_id: str,
        attachment_revisions: dict[str, str],
        instruction: str,
        query_vector: tuple[float, ...],
        topics: list[str] | None = None,
    ) -> CardContext | None:
        """Select broad-document evidence with a soft generated-metadata lexical filter."""
        rows = await self._rows(session, workspace_id, {}, attachment_revisions)
        candidates = [
            CardSelectionCandidate(
                section_path=tuple(row[0].section_path or ()), description=row[1].description,
                importance=row[1].importance, ordinal=row[0].ordinal, source_order=row[5], value=row,
            )
            for row in rows if row[1].importance != "boilerplate"
        ]
        topic_query = " ".join(topic.strip() for topic in (topics or ()) if topic.strip())
        if topic_query and candidates:
            metadata_text = [
                " ".join(
                    (
                        *(candidate.value[1].topics or ()),
                        candidate.value[1].section_topic or "",
                        candidate.value[1].document_title or "",
                    )
                )
                for candidate in candidates
            ]
            metadata_scores = _bm25_scores(topic_query, metadata_text)
            matched = [
                candidate
                for candidate, score in zip(candidates, metadata_scores, strict=True)
                if score > 0
            ]
            if matched:
                candidates = matched
        selected = await self._rerank_and_limit(
            candidates,
            instruction,
            retention_fraction=1.0,
        )
        return self._context_from_selected(selected)

    async def build_topic_hybrid_context(
        self,
        session: AsyncSession,
        *,
        workspace_id: str,
        attachment_revisions: dict[str, str],
        instruction: str,
        topics: list[str],
        query_vector: tuple[float, ...],
    ) -> CardContext | None:
        """Fuse top-20 generated-topic lexical and semantic candidates for the experiment."""
        rows = await self._rows(session, workspace_id, {}, attachment_revisions)
        candidates = [
            CardSelectionCandidate(
                section_path=tuple(row[0].section_path or ()), description=row[1].description,
                importance=row[1].importance, ordinal=row[0].ordinal, source_order=row[5], value=row,
            )
            for row in rows if row[1].importance != "boilerplate"
        ]
        query = " ".join(topic.strip() for topic in topics if topic.strip()) or instruction
        lexical_scores = _bm25_scores(
            query, [" ".join(candidate.value[1].topics) for candidate in candidates]
        )
        lexical = sorted(
            ((score, index) for index, score in enumerate(lexical_scores) if score > 0), reverse=True
        )[:20]
        semantic = sorted(
            (
                (self._cosine(query_vector, tuple(candidate.value[1].description_vector_data or ())), index)
                for index, candidate in enumerate(candidates)
            ), reverse=True,
        )[:20]
        ranks: dict[int, float] = {}
        for ranked in (lexical, semantic):
            for rank, (_, index) in enumerate(ranked, start=1):
                ranks[index] = ranks.get(index, 0.0) + 1 / (60 + rank)
        fused = [candidates[index] for index in sorted(ranks, key=ranks.__getitem__, reverse=True)]
        selected = await self._rerank_topic_candidates(fused, instruction)
        return self._context_from_selected(selected)

    def _context_from_selected(self, selected: list[CardSelectionCandidate]) -> CardContext:
        return CardContext(
            tuple(dict.fromkeys(row.value[1].section_topic or "Untitled" for row in selected)),
            tuple(
                (chunk, note_id, attachment_id, source_type, revision_id, card.description)
                for chunk, card, note_id, attachment_id, source_type, revision_id in (
                    row.value for row in selected
                )
            ),
        )

    async def _rerank_topic_candidates(
        self, candidates: list[CardSelectionCandidate], instruction: str
    ) -> list[CardSelectionCandidate]:
        if not candidates:
            return []
        ordered = candidates
        if self.reranker is not None:
            scores = await asyncio.to_thread(
                self.reranker.score, instruction, [_reranker_text(candidate) for candidate in ordered]
            )
            if len(scores) != len(ordered):
                raise RuntimeError("create_cross_encoder_score_count_mismatch")
            ordered = _filter_topic_reranked(
                scores,
                ordered,
                max_ratio=self.topic_reranker_max_ratio,
            )
        return ordered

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
            session, rows=rows, query_vector=query_vector, instruction=instruction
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

    async def build_strict_selected_context(
        self,
        session: AsyncSession,
        *,
        workspace_id: str,
        attachment_revisions: dict[str, str],
        instruction: str,
        query_vector: tuple[float, ...],
        document_title: str | None,
        section_topic: str | None,
        has_equation: bool,
        has_table: bool,
    ) -> CardContext | None:
        """Return selected-document evidence with exact generated-metadata matches."""
        rows = await self._rows(session, workspace_id, {}, attachment_revisions)
        if not rows:
            return None
        title, topic = _normalize_metadata(document_title), _normalize_metadata(section_topic)
        filtered_rows = [
            row for row in rows
            if (not title or _document_title_matches(row[1], title))
            and (not topic or _normalize_metadata(row[1].section_topic) == topic)
            and row[1].has_equation is has_equation
            and row[1].has_table is has_table
        ]
        candidates = [
            CardSelectionCandidate(
                section_path=tuple(row[0].section_path or ()),
                description=row[1].description,
                importance=row[1].importance,
                ordinal=row[0].ordinal,
                source_order=row[5],
                value=row,
            )
            for row in filtered_rows
        ]
        selected = await self._select_strict_hybrid_evidence(
            candidates, instruction=instruction, query_vector=query_vector
        )
        return CardContext(
            tuple(dict.fromkeys(row.value[1].section_topic or "Untitled" for row in selected)),
            tuple(
                (chunk, note_id, attachment_id, source_type, revision_id, card.description)
                for chunk, card, note_id, attachment_id, source_type, revision_id in (
                    row.value for row in selected
                )
            ),
        )

    async def _select_strict_hybrid_evidence(
        self,
        candidates: list[CardSelectionCandidate],
        *,
        instruction: str,
        query_vector: tuple[float, ...],
    ) -> list[CardSelectionCandidate]:
        """Use 30% normalized BM25 and 70% semantic similarity before reranking."""
        if not candidates:
            return []
        lexical_scores = _bm25_scores(instruction, [candidate.value[0].text for candidate in candidates])
        semantic_scores = [
            max(0.0, self._cosine(query_vector, tuple(candidate.value[1].description_vector_data or ())))
            for candidate in candidates
        ]
        maximum_lexical = max(lexical_scores, default=0.0)
        hybrid = [
            0.3 * (lexical / maximum_lexical if maximum_lexical else 0.0) + 0.7 * semantic
            for lexical, semantic in zip(lexical_scores, semantic_scores, strict=True)
        ]
        threshold_filtered = [
            candidate
            for candidate, score in zip(candidates, hybrid, strict=True)
            if score >= 0.8
        ]
        if threshold_filtered:
            return await self._rerank_and_limit(threshold_filtered, instruction)
        # A broad request can leave no high-confidence match.  Preserve all substantive,
        # metadata-matched evidence for the token-bounded proposal batches rather than
        # letting a text-only reranker promote incidental boilerplate or references.
        fallback = [
            candidate
            for candidate in candidates
            if candidate.value[1].importance != "boilerplate"
        ]
        logger.info(
            "Strict fallback excluded boilerplate scope=system operation=create_retrieval "
            "candidate_count=%s retained_count=%s",
            len(candidates),
            len(fallback),
        )
        return sorted(
            fallback,
            key=lambda candidate: (candidate.source_order, candidate.ordinal),
        )

    async def _select_cluster_evidence(
        self, session: AsyncSession, *, rows, query_vector, instruction: str
    ):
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
        # Do not create an ungrounded proposal when semantic retrieval is unavailable.
        if not query_vector:
            return [], ()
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
            return [], ()
        selected = [
            candidate
            for candidate in candidates
            if chunk_clusters.get(candidate.value[0].id) in selected_cluster_ids
            and chunk_scores.get(candidate.value[0].id, -1.0) >= self.chunk_similarity_threshold
        ]
        # A relevant cluster with no individually close core/supporting chunks is not evidence.
        labels = tuple(sorted(cluster_labels[value] for value in selected_cluster_ids))
        return (
            await self._rerank_and_limit(
                selected,
                instruction,
            ),
            labels,
        )

    async def _rerank_and_limit(
        self,
        candidates: list[CardSelectionCandidate],
        instruction: str,
        *,
        key: Callable[[CardSelectionCandidate], object] | None = None,
        retention_fraction: float | None = None,
    ) -> list[CardSelectionCandidate]:
        ordered = sorted(
            candidates,
            key=key or (lambda value: (value.source_order, value.ordinal)),
        )
        if self.reranker is not None:
            scores = await asyncio.to_thread(
                self.reranker.score,
                instruction,
                [_reranker_text(candidate) for candidate in ordered],
            )
            if len(scores) != len(ordered):
                raise RuntimeError("create_cross_encoder_score_count_mismatch")
            scored = list(enumerate(zip(scores, ordered, strict=True)))
            ordered = [
                candidate
                for _, (_, candidate) in sorted(
                    scored, key=lambda value: (value[1][0], -value[0]), reverse=True
                )
            ]
        limit = math.ceil(len(ordered) * (
            self.rerank_retention_fraction
            if retention_fraction is None
            else retention_fraction
        ))
        return ordered[:limit]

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
        # Notes deliberately have no generated cards or clusters. Their raw
        # chunks remain first-class retrieval and creation evidence.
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


def _normalize_metadata(value: str | None) -> str:
    return " ".join((value or "").casefold().split())


def _document_title_matches(card: ChunkCard, normalized_query: str) -> bool:
    """Match either generated title candidate, including legacy combined values."""
    candidates = list(getattr(card, "document_title_candidates", None) or ())
    if not candidates:
        # Existing cards predate the candidate list and store `filename — heading`.
        candidates = re.split(r"\s+[—–-]\s+", card.document_title or "")
    candidates.append(card.document_title or "")
    return any(_normalize_metadata(candidate) == normalized_query for candidate in candidates)


def _reranker_text(candidate: CardSelectionCandidate) -> str:
    """Give the cross-encoder card metadata plus chunk evidence."""
    chunk, card = candidate.value[0], candidate.value[1]
    heading = card.section_topic or " > ".join(chunk.section_path or ())
    topics = ", ".join(card.topics or ())
    return (
        f"Heading: {heading}\n"
        f"Topics: {topics}\n"
        f"Description: {card.description}\n"
        f"Chunk: {chunk.text}"
    )


def _filter_topic_reranked(
    scores: list[float],
    candidates: list[CardSelectionCandidate],
    *,
    max_ratio: float,
) -> list[CardSelectionCandidate]:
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
    average_length = sum(len(document) for document in documents) / len(documents)
    scores = []
    for document in documents:
        score = 0.0
        for term in set(terms):
            document_frequency = sum(term in candidate for candidate in documents)
            inverse_frequency = math.log(1 + (len(documents) - document_frequency + 0.5) / (document_frequency + 0.5))
            frequency = document.count(term)
            denominator = frequency + 1.2 * (1 - 0.75 + 0.75 * len(document) / average_length)
            score += inverse_frequency * frequency * 2.2 / denominator if denominator else 0.0
        scores.append(score)
    return scores
