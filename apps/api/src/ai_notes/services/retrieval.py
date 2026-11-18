"""Local embedding persistence and hybrid retrieval for indexed note chunks."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass

from ai_kit.embeddings import EmbeddingEncoder
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import (
    Attachment,
    ContentChunk,
    ContentEmbedding,
    ContentExtraction,
    ExtractionJob,
    Note,
    NoteVersion,
    TopicCluster,
    TopicClusterMember,
)

logger = logging.getLogger(__name__)
RRF_K = 60


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    note_id: str | None
    attachment_id: str | None
    source_type: str
    drive_file_id: str
    name: str
    revision_id: str
    text: str
    section_path: tuple[str, ...]
    line_start: int | None
    line_end: int | None


@dataclass(frozen=True)
class CentroidAssignment:
    """Pure nearest-centroid decision shared by durable and local ingestion."""

    cluster_index: int | None
    similarity: float
    centroid: list[float]


def assign_nearest_centroid(
    *, vector: list[float], centroids: list[list[float]], member_counts: list[int], threshold: float
) -> CentroidAssignment:
    """Assign one vector using the production online centroid rule.

    ``cluster_index=None`` means the caller must create a new cluster. The returned
    centroid is the value to persist for an existing cluster or the new cluster.
    """
    if len(centroids) != len(member_counts):
        raise ValueError("centroid_member_count_mismatch")
    best_index = max(
        range(len(centroids)),
        key=lambda index: RetrievalService._cosine(tuple(vector), tuple(centroids[index])),
        default=None,
    )
    if best_index is None:
        return CentroidAssignment(None, 1.0, list(vector))
    similarity = RetrievalService._cosine(tuple(vector), tuple(centroids[best_index]))
    if similarity < threshold:
        return CentroidAssignment(None, 1.0, list(vector))
    count = member_counts[best_index]
    centroid = [
        ((value * count) + incoming) / (count + 1)
        for value, incoming in zip(centroids[best_index], vector, strict=True)
    ]
    return CentroidAssignment(best_index, similarity, centroid)


class TopicClusterService:
    """Maintains small, revision-scoped semantic clusters without external state."""

    def __init__(
        self,
        *,
        model_name: str,
        model_revision: str,
        threshold: float = 0.78,
    ) -> None:
        self.model_name = model_name
        self.model_revision = model_revision
        self.threshold = threshold

    async def assign(
        self, session: AsyncSession, *, chunk: ContentChunk, vector: list[float]
    ) -> None:
        existing = await session.scalar(
            select(TopicClusterMember).where(TopicClusterMember.content_chunk_id == chunk.id)
        )
        if existing is not None:
            return
        clusters = list(
            await session.scalars(
                select(TopicCluster).where(
                    TopicCluster.workspace_id == chunk.workspace_id,
                    TopicCluster.model_name == self.model_name,
                    TopicCluster.model_revision == self.model_revision,
                )
            )
        )
        assignment = assign_nearest_centroid(
            vector=vector,
            centroids=[list(cluster.centroid_vector or ()) for cluster in clusters],
            member_counts=[cluster.member_count for cluster in clusters],
            threshold=self.threshold,
        )
        if assignment.cluster_index is None:
            best = TopicCluster(
                workspace_id=chunk.workspace_id,
                model_name=self.model_name,
                model_revision=self.model_revision,
                centroid_vector=assignment.centroid,
                label=self._label(chunk),
                member_count=0,
            )
            session.add(best)
            await session.flush()
        else:
            best = clusters[assignment.cluster_index]
            best.centroid_vector = assignment.centroid
        best.member_count += 1
        session.add(
            TopicClusterMember(
                topic_cluster_id=best.id,
                content_chunk_id=chunk.id,
                similarity=assignment.similarity,
            )
        )

    @staticmethod
    def _label(chunk: ContentChunk) -> str:
        path = tuple(chunk.section_path or ())
        return (path[-1].strip() if path and path[-1].strip() else "Untitled topic")[:255]


class ChunkEmbeddingService:
    """Persists normalized local embeddings without making model access a network dependency."""

    def __init__(
        self,
        *,
        encoder: EmbeddingEncoder,
        model_name: str,
        model_revision: str,
        cluster_threshold: float = 0.78,
    ) -> None:
        self.encoder = encoder
        self.model_name = model_name
        self.model_revision = model_revision
        self.clusters = TopicClusterService(
            model_name=model_name,
            model_revision=model_revision, threshold=cluster_threshold
        )

    async def index(self, session: AsyncSession, *, chunks: list[ContentChunk]) -> None:
        for chunk in chunks:
            existing = await session.scalar(
                select(ContentEmbedding).where(
                    ContentEmbedding.content_chunk_id == chunk.id,
                    ContentEmbedding.model_name == self.model_name,
                    ContentEmbedding.model_revision == self.model_revision,
                    ContentEmbedding.input_checksum == chunk.content_checksum,
                )
            )
            if existing is not None:
                continue
            embedding = ContentEmbedding(
                workspace_id=chunk.workspace_id,
                content_chunk_id=chunk.id,
                model_name=self.model_name,
                model_revision=self.model_revision,
                input_checksum=chunk.content_checksum,
                status="embedding",
            )
            session.add(embedding)
            try:
                embedding.vector_data = list(self.encoder.encode(chunk.search_text))
                if not embedding.vector_data:
                    raise ValueError("empty_embedding")
                embedding.status = "indexed"
                await self.clusters.assign(session, chunk=chunk, vector=embedding.vector_data)
            except Exception:
                embedding.status = "failed"
                embedding.error_code = "embedding_failed"
        logger.info(
            "Chunk embeddings indexed scope=system operation=ingestion chunk_count=%s", len(chunks)
        )


class RetrievalService:
    """SQLite-safe hybrid search over selected or workspace-current indexed revisions."""

    def __init__(self, *, encoder: EmbeddingEncoder, model_name: str, model_revision: str) -> None:
        self.encoder = encoder
        self.model_name = model_name
        self.model_revision = model_revision

    async def retrieve(
        self,
        session: AsyncSession,
        *,
        workspace_id: str,
        prompt: str,
        revisions_by_note_id: dict[str, str],
        revisions_by_attachment_id: dict[str, str] | None = None,
        limit: int = 8,
    ) -> list[RetrievedChunk]:
        revisions_by_attachment_id = revisions_by_attachment_id or {}
        if not revisions_by_note_id and not revisions_by_attachment_id:
            return []
        note_rows = list(
            await session.execute(
                select(ContentChunk, ContentEmbedding, Note, NoteVersion)
                .join(ContentExtraction, ContentExtraction.id == ContentChunk.content_extraction_id)
                .join(NoteVersion, NoteVersion.id == ContentExtraction.note_version_id)
                .join(Note, Note.id == NoteVersion.note_id)
                .outerjoin(
                    ContentEmbedding,
                    (ContentEmbedding.content_chunk_id == ContentChunk.id)
                    & (ContentEmbedding.model_name == self.model_name)
                    & (ContentEmbedding.model_revision == self.model_revision)
                    & (ContentEmbedding.input_checksum == ContentChunk.content_checksum)
                    & (ContentEmbedding.status == "indexed"),
                )
                .where(
                    ContentChunk.workspace_id == workspace_id,
                    Note.id.in_(revisions_by_note_id),
                    NoteVersion.drive_revision_id.in_(revisions_by_note_id.values()),
                )
            )
        )
        attachment_rows = list(
            await session.execute(
                select(ContentChunk, ContentEmbedding, Attachment, ContentExtraction)
                .join(ContentExtraction, ContentExtraction.id == ContentChunk.content_extraction_id)
                .join(Attachment, Attachment.id == ContentExtraction.attachment_id)
                .outerjoin(
                    ContentEmbedding,
                    (ContentEmbedding.content_chunk_id == ContentChunk.id)
                    & (ContentEmbedding.model_name == self.model_name)
                    & (ContentEmbedding.model_revision == self.model_revision)
                    & (ContentEmbedding.input_checksum == ContentChunk.content_checksum)
                    & (ContentEmbedding.status == "indexed"),
                )
                .where(
                    ContentChunk.workspace_id == workspace_id,
                    Attachment.id.in_(revisions_by_attachment_id),
                    Attachment.deleted_at.is_(None),
                    ContentExtraction.source_revision_id.in_(revisions_by_attachment_id.values()),
                    ContentExtraction.status == "indexed",
                )
            )
        )
        rows = [("note", *row) for row in note_rows] + [
            ("attachment", *row) for row in attachment_rows
        ]
        return self._rank(rows, prompt=prompt, limit=limit)

    async def retrieve_workspace(
        self,
        session: AsyncSession,
        *,
        workspace_id: str,
        prompt: str,
        limit: int = 8,
        viewer_user_id: str | None = None,
        candidate_scope: str | None = None,
        scope_folder_id: str | None = None,
        note_only: bool = False,
    ) -> list[RetrievedChunk]:
        """Return locally current, non-trashed indexed sources across one workspace.

        Drive remains canonical. The assistant re-checks each returned source through
        the Drive-backed workspace service before using its text as model context.
        """
        latest_note_versions = (
            select(
                NoteVersion.note_id.label("note_id"),
                func.max(NoteVersion.created_at).label("created_at"),
            )
            .group_by(NoteVersion.note_id)
            .subquery()
        )
        note_filters = [
            ContentChunk.workspace_id == workspace_id,
            Note.workspace_id == workspace_id,
            Note.deleted_at.is_(None),
            ContentExtraction.status == "indexed",
            ContentExtraction.source_revision_id == NoteVersion.drive_revision_id,
        ]
        if viewer_user_id is not None:
            note_filters.append(
                or_(Note.knowledge_scope != "personal", Note.created_by_user_id == viewer_user_id)
            )
        if candidate_scope == "personal":
            note_filters.append(Note.knowledge_scope == "personal")
        elif candidate_scope == "folder":
            note_filters.append(
                or_(
                    Note.knowledge_scope == "global",
                    and_(
                        Note.knowledge_scope == "folder",
                        Note.scope_folder_id == scope_folder_id,
                    ),
                )
            )
        elif candidate_scope == "folder_only":
            note_filters.append(
                and_(Note.knowledge_scope == "folder", Note.scope_folder_id == scope_folder_id)
            )
        elif candidate_scope == "global":
            note_filters.append(Note.knowledge_scope == "global")
        note_rows = list(
            await session.execute(
                select(ContentChunk, ContentEmbedding, Note, NoteVersion)
                .join(ContentExtraction, ContentExtraction.id == ContentChunk.content_extraction_id)
                .join(NoteVersion, NoteVersion.id == ContentExtraction.note_version_id)
                .join(Note, Note.id == NoteVersion.note_id)
                .join(
                    latest_note_versions,
                    (latest_note_versions.c.note_id == NoteVersion.note_id)
                    & (latest_note_versions.c.created_at == NoteVersion.created_at),
                )
                .outerjoin(
                    ContentEmbedding,
                    (ContentEmbedding.content_chunk_id == ContentChunk.id)
                    & (ContentEmbedding.model_name == self.model_name)
                    & (ContentEmbedding.model_revision == self.model_revision)
                    & (ContentEmbedding.input_checksum == ContentChunk.content_checksum)
                    & (ContentEmbedding.status == "indexed"),
                )
                .where(*note_filters)
            )
        )
        latest_attachment_jobs = (
            select(
                ExtractionJob.attachment_id.label("attachment_id"),
                func.max(ExtractionJob.created_at).label("created_at"),
            )
            .where(
                ExtractionJob.attachment_id.is_not(None),
            )
            .group_by(ExtractionJob.attachment_id)
            .subquery()
        )
        attachment_filters = [
            ContentChunk.workspace_id == workspace_id,
            Attachment.workspace_id == workspace_id,
            Attachment.deleted_at.is_(None),
            ContentExtraction.status == "indexed",
        ]
        if viewer_user_id is not None:
            attachment_filters.append(
                or_(
                    Attachment.knowledge_scope != "personal",
                    Attachment.created_by_user_id == viewer_user_id,
                )
            )
        attachment_rows = (
            []
            if note_only
            else list(
                await session.execute(
                    select(ContentChunk, ContentEmbedding, Attachment, ExtractionJob)
                    .join(
                        ContentExtraction,
                        ContentExtraction.id == ContentChunk.content_extraction_id,
                    )
                    .join(Attachment, Attachment.id == ContentExtraction.attachment_id)
                    .join(
                        latest_attachment_jobs,
                        (latest_attachment_jobs.c.attachment_id == Attachment.id)
                        & (latest_attachment_jobs.c.created_at == ExtractionJob.created_at),
                    )
                    .join(
                        ExtractionJob,
                        (ExtractionJob.attachment_id == Attachment.id)
                        & (ExtractionJob.created_at == latest_attachment_jobs.c.created_at)
                        & (
                            ExtractionJob.source_revision_id == ContentExtraction.source_revision_id
                        ),
                    )
                    .outerjoin(
                        ContentEmbedding,
                        (ContentEmbedding.content_chunk_id == ContentChunk.id)
                        & (ContentEmbedding.model_name == self.model_name)
                        & (ContentEmbedding.model_revision == self.model_revision)
                        & (ContentEmbedding.input_checksum == ContentChunk.content_checksum)
                        & (ContentEmbedding.status == "indexed"),
                    )
                    .where(*attachment_filters)
                )
            )
        )
        results = self._rank(
            [("note", *row) for row in note_rows]
            + [("attachment", *row) for row in attachment_rows],
            prompt=prompt,
            limit=limit,
        )
        return results

    def _rank(
        self, rows: list[tuple[object, ...]], *, prompt: str, limit: int
    ) -> list[RetrievedChunk]:
        query_terms = set(re.findall(r"[\w]+", prompt.casefold()))
        try:
            query_vector = self.encoder.encode(prompt)
        except Exception:
            query_vector = ()
        lexical = sorted(
            rows,
            key=lambda row: len(
                query_terms & set(re.findall(r"[\w]+", row[1].search_text.casefold()))
            ),
            reverse=True,
        )
        semantic = sorted(
            rows,
            key=lambda row: (
                self._cosine(query_vector, tuple(row[2].vector_data or ())) if row[2] else -1.0
            ),
            reverse=True,
        )
        ranks: dict[str, float] = {}
        for candidates in (lexical[:50], semantic[:50]):
            for rank, row in enumerate(candidates, start=1):
                ranks[row[1].id] = ranks.get(row[1].id, 0) + 1 / (RRF_K + rank)
        by_id = {row[1].id: row for row in rows}
        selected = sorted(ranks, key=ranks.__getitem__, reverse=True)[:limit]
        result: list[RetrievedChunk] = []
        for chunk_id in selected:
            source_type, chunk, _, source, revision = by_id[chunk_id]
            result.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    note_id=source.id if source_type == "note" else None,
                    attachment_id=source.id if source_type == "attachment" else None,
                    source_type=source_type,
                    drive_file_id=source.drive_file_id,
                    name=source.drive_file_id,
                    revision_id=(
                        revision.drive_revision_id
                        if source_type == "note"
                        else revision.source_revision_id
                    ),
                    text=chunk.text,
                    section_path=tuple(chunk.section_path or ()),
                    line_start=chunk.line_start,
                    line_end=chunk.line_end,
                )
            )
        return result

    @staticmethod
    def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
        if not left or len(left) != len(right):
            return -1.0
        magnitude = math.sqrt(sum(value * value for value in left)) * math.sqrt(
            sum(value * value for value in right)
        )
        return (
            sum(a * b for a, b in zip(left, right, strict=True)) / magnitude if magnitude else -1.0
        )
