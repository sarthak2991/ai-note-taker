"""Revision-scoped hybrid semantic clustering for persisted chunk cards."""

from __future__ import annotations

import math

from ai_kit.documents import checksum
from ai_kit.embeddings import EmbeddingEncoder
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


class ChunkClusterService:
    default_threshold = 0.72
    importance = {"core": 3, "supporting": 2, "boilerplate": 1}
    content_weight = 0.65
    description_weight = 0.30
    heading_weight = 0.05

    def __init__(
        self,
        *,
        description_encoder: EmbeddingEncoder,
        description_embedding_model_name: str,
        description_embedding_model_revision: str,
        similarity_threshold: float = default_threshold,
    ) -> None:
        if not -1 <= similarity_threshold <= 1:
            raise ValueError("cluster_similarity_threshold_out_of_range")
        self.description_encoder = description_encoder
        self.description_embedding_model_name = description_embedding_model_name
        self.description_embedding_model_revision = description_embedding_model_revision
        self.threshold = similarity_threshold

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
        groups: list[
            list[tuple[ContentChunk, ContentEmbedding, ChunkCard, list[float], float]]
        ] = []
        centroids: list[list[float]] = []
        for chunk, embedding, card in records:
            vector = list(embedding.vector_data or ())
            description_vector = self._description_vector(card)
            best_index, best_score = -1, -1.0
            for index, centroid in enumerate(centroids):
                representative = groups[index][0]
                heading_score = (
                    1.0 if chunk.section_path == representative[0].section_path else 0.0
                )
                score = (
                    self.content_weight * _cosine(vector, centroid)
                    + self.description_weight * _cosine(description_vector, representative[3])
                    + self.heading_weight * heading_score
                )
                if score > best_score:
                    best_index, best_score = index, score
            if best_score >= self.threshold:
                groups[best_index].append(
                    (chunk, embedding, card, description_vector, best_score)
                )
                count = len(groups[best_index])
                centroids[best_index] = [
                    ((value * (count - 1)) + incoming) / count
                    for value, incoming in zip(centroids[best_index], vector, strict=True)
                ]
            else:
                groups.append([(chunk, embedding, card, description_vector, 1.0)])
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
                for chunk, _, _, _, similarity in group
            )

    def _description_vector(self, card: ChunkCard) -> list[float]:
        description_input = (
            f"This chunk belongs to: {card.section_topic or card.document_title}\n\n"
            f"{card.description}"
        )
        input_checksum = checksum(description_input)
        if (
            card.description_vector_data
            and card.description_embedding_model_name == self.description_embedding_model_name
            and card.description_embedding_model_revision
            == self.description_embedding_model_revision
            and card.description_embedding_input_checksum == input_checksum
        ):
            return list(card.description_vector_data)
        vector = list(self.description_encoder.encode(description_input))
        if not vector:
            raise ValueError("empty_description_embedding")
        card.description_vector_data = vector
        card.description_embedding_model_name = self.description_embedding_model_name
        card.description_embedding_model_revision = self.description_embedding_model_revision
        card.description_embedding_input_checksum = input_checksum
        return vector
