"""Revision-scoped hybrid semantic clustering for persisted chunk cards."""

from __future__ import annotations

import math

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import (
    ChunkCard,
    ChunkCluster,
    ChunkClusterMember,
    ContentChunk,
    ContentEmbedding,
)


def _cosine(left: list[float], right: list[float]) -> float:
    denominator = math.sqrt(sum(x * x for x in left)) * math.sqrt(sum(x * x for x in right))
    return (
        sum(x * y for x, y in zip(left, right, strict=True)) / denominator if denominator else 0.0
    )


def _terms(value: str) -> set[str]:
    return {part.casefold() for part in value.split() if len(part) > 2}


def _description_similarity(left: str, right: str) -> float:
    left_terms, right_terms = _terms(left), _terms(right)
    return (
        len(left_terms & right_terms) / len(left_terms | right_terms)
        if left_terms | right_terms
        else 0.0
    )


class ChunkClusterService:
    threshold = 0.72
    importance = {"core": 3, "supporting": 2, "boilerplate": 1}

    async def rebuild(
        self, session: AsyncSession, *, extraction_id: str, workspace_id: str
    ) -> None:
        await session.execute(
            delete(ChunkCluster).where(ChunkCluster.content_extraction_id == extraction_id)
        )
        rows = await session.execute(
            select(ContentChunk, ContentEmbedding, ChunkCard)
            .join(ContentEmbedding, ContentEmbedding.content_chunk_id == ContentChunk.id)
            .join(ChunkCard, ChunkCard.content_chunk_id == ContentChunk.id)
            .where(
                ContentChunk.content_extraction_id == extraction_id,
                ContentEmbedding.status == "indexed",
                ContentEmbedding.vector_data.is_not(None),
            )
            .order_by(ContentChunk.ordinal, ChunkCard.created_at.desc())
        )
        records: list[tuple[ContentChunk, ContentEmbedding, ChunkCard]] = []
        seen: set[str] = set()
        for chunk, embedding, card in rows:
            if chunk.id not in seen and embedding.vector_data:
                records.append((chunk, embedding, card))
                seen.add(chunk.id)
        groups: list[list[tuple[ContentChunk, ContentEmbedding, ChunkCard, float]]] = []
        centroids: list[list[float]] = []
        for chunk, embedding, card in records:
            vector = list(embedding.vector_data or ())
            best_index, best_score = -1, -1.0
            for index, centroid in enumerate(centroids):
                representative = groups[index][0][2]
                heading_score = (
                    1.0 if chunk.section_path == groups[index][0][0].section_path else 0.0
                )
                score = (
                    0.75 * _cosine(vector, centroid)
                    + 0.20 * _description_similarity(card.description, representative.description)
                    + 0.05 * heading_score
                )
                if score > best_score:
                    best_index, best_score = index, score
            if best_score >= self.threshold:
                groups[best_index].append((chunk, embedding, card, best_score))
                count = len(groups[best_index])
                centroids[best_index] = [
                    ((value * (count - 1)) + incoming) / count
                    for value, incoming in zip(centroids[best_index], vector, strict=True)
                ]
            else:
                groups.append([(chunk, embedding, card, 1.0)])
                centroids.append(vector)
        for group, centroid in zip(groups, centroids, strict=True):
            representative = max(
                group,
                key=lambda value: (
                    self.importance.get(value[2].importance, 0),
                    _cosine(list(value[1].vector_data or ()), centroid),
                    -value[0].ordinal,
                ),
            )
            cluster = ChunkCluster(
                workspace_id=workspace_id,
                content_extraction_id=extraction_id,
                centroid_vector=centroid,
                representative_chunk_id=representative[0].id,
                label=representative[2].description,
                member_count=len(group),
            )
            session.add(cluster)
            await session.flush()
            session.add_all(
                ChunkClusterMember(
                    chunk_cluster_id=cluster.id, content_chunk_id=chunk.id, similarity=similarity
                )
                for chunk, _, _, similarity in group
            )
