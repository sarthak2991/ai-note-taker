"""Cluster-guided, citation-preserving context for note creation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ai_kit.embeddings import EmbeddingEncoder
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import (
    Attachment,
    ContentChunk,
    ContentExtraction,
    Note,
    NoteLink,
    NoteVersion,
    TopicCluster,
    TopicClusterMember,
)
from ai_notes.services.retrieval import RetrievalService


class TopicSelector(Protocol):
    async def select_topic_ids(
        self, *, instruction: str, candidates: list[dict[str, object]], limit: int = 5
    ) -> list[str]: ...


@dataclass(frozen=True)
class TopicContext:
    cluster_ids: tuple[str, ...]
    labels: tuple[str, ...]
    chunks: tuple[tuple[ContentChunk, str | None, str | None, str, str], ...]


class TopicContextBuilder:
    """Ranks selected-source clusters; labels aid retrieval but chunks remain evidence."""

    def __init__(
        self,
        *,
        encoder: EmbeddingEncoder,
        model_name: str,
        model_revision: str,
        selector: TopicSelector | None = None,
        shortlist_limit: int = 20,
        topic_limit: int = 5,
        chunks_per_topic: int = 4,
    ) -> None:
        self.encoder = encoder
        self.model_name = model_name
        self.model_revision = model_revision
        self.selector = selector
        self.shortlist_limit = shortlist_limit
        self.topic_limit = topic_limit
        self.chunks_per_topic = chunks_per_topic

    async def build(
        self,
        session: AsyncSession,
        *,
        workspace_id: str,
        instruction: str,
        note_revisions: dict[str, str],
        attachment_revisions: dict[str, str],
    ) -> TopicContext | None:
        rows = await self._rows(
            session,
            workspace_id=workspace_id,
            note_revisions=note_revisions,
            attachment_revisions=attachment_revisions,
        )
        if not rows:
            return None
        linked_note_ids = await self._linked_note_ids(
            session, workspace_id=workspace_id, note_ids=set(note_revisions)
        )
        try:
            query_vector = tuple(self.encoder.encode(instruction))
        except Exception:
            query_vector = ()
        grouped: dict[
            str,
            list[
                tuple[
                    TopicCluster, TopicClusterMember, ContentChunk, str | None, str | None, str, str
                ]
            ],
        ] = {}
        for row in rows:
            grouped.setdefault(row[0].id, []).append(row)
        ranked: list[
            tuple[
                float,
                str,
                list[
                    tuple[
                        TopicCluster,
                        TopicClusterMember,
                        ContentChunk,
                        str | None,
                        str | None,
                        str,
                        str,
                    ]
                ],
            ]
        ] = []
        for cluster_id, members in grouped.items():
            cluster = members[0][0]
            source_ids = {
                note_id or attachment_id for _, _, _, note_id, attachment_id, _, _ in members
            }
            semantic = max(
                0.0, RetrievalService._cosine(query_vector, tuple(cluster.centroid_vector))
            )
            selected_source_boost = min(1.0, len(source_ids) / 2)
            graph_link_relevance = (
                0.6
                if any(note_id in linked_note_ids for _, _, _, note_id, _, _, _ in members)
                else 0.0
            )
            score = semantic + selected_source_boost + graph_link_relevance
            ranked.append((score, cluster_id, members))
        ranked.sort(key=lambda value: value[0], reverse=True)
        shortlisted = ranked[: self.shortlist_limit]
        valid_ids = {cluster_id for _, cluster_id, _ in shortlisted}
        chosen_ids = [cluster_id for _, cluster_id, _ in shortlisted[: self.topic_limit]]
        if self.selector and shortlisted:
            candidates = [
                {
                    "id": cluster_id,
                    "label": members[0][0].label,
                    "score": round(score, 4),
                    "representative_sections": list(
                        dict.fromkeys(
                            "/".join(member[2].section_path or ()) for member in members[:3]
                        )
                    ),
                }
                for score, cluster_id, members in shortlisted
            ]
            try:
                selected = await self.selector.select_topic_ids(
                    instruction=instruction, candidates=candidates, limit=self.topic_limit
                )
                selected = [cluster_id for cluster_id in selected if cluster_id in valid_ids]
                if selected:
                    chosen_ids = selected
            except Exception:
                # A local reranker is optional; deterministic retrieval remains available.
                pass
        by_id = {cluster_id: members for _, cluster_id, members in shortlisted}
        chosen_rows: list[tuple[ContentChunk, str | None, str | None, str, str]] = []
        labels: list[str] = []
        for cluster_id in chosen_ids:
            members = sorted(by_id[cluster_id], key=lambda row: row[1].similarity, reverse=True)
            labels.append(members[0][0].label)
            chosen_rows.extend(
                (chunk, note_id, attachment_id, source_type, revision_id)
                for _, _, chunk, note_id, attachment_id, source_type, revision_id in members[
                    : self.chunks_per_topic
                ]
            )
        return TopicContext(tuple(chosen_ids), tuple(labels), tuple(chosen_rows))

    async def _rows(
        self,
        session: AsyncSession,
        *,
        workspace_id: str,
        note_revisions: dict[str, str],
        attachment_revisions: dict[str, str],
    ) -> list[
        tuple[TopicCluster, TopicClusterMember, ContentChunk, str | None, str | None, str, str]
    ]:
        base = [
            TopicCluster.workspace_id == workspace_id,
            TopicCluster.model_name == self.model_name,
            TopicCluster.model_revision == self.model_revision,
        ]
        result: list[
            tuple[TopicCluster, TopicClusterMember, ContentChunk, str | None, str | None, str, str]
        ] = []
        if note_revisions:
            rows = await session.execute(
                select(TopicCluster, TopicClusterMember, ContentChunk, Note, NoteVersion)
                .join(TopicClusterMember, TopicClusterMember.topic_cluster_id == TopicCluster.id)
                .join(ContentChunk, ContentChunk.id == TopicClusterMember.content_chunk_id)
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
                (cluster, member, chunk, note.id, None, "note", version.drive_revision_id)
                for cluster, member, chunk, note, version in rows
            )
        if attachment_revisions:
            rows = await session.execute(
                select(
                    TopicCluster, TopicClusterMember, ContentChunk, Attachment, ContentExtraction
                )
                .join(TopicClusterMember, TopicClusterMember.topic_cluster_id == TopicCluster.id)
                .join(ContentChunk, ContentChunk.id == TopicClusterMember.content_chunk_id)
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
                    cluster,
                    member,
                    chunk,
                    None,
                    attachment.id,
                    "attachment",
                    extraction.source_revision_id or "",
                )
                for cluster, member, chunk, attachment, extraction in rows
            )
        return result

    @staticmethod
    async def _linked_note_ids(
        session: AsyncSession, *, workspace_id: str, note_ids: set[str]
    ) -> set[str]:
        if not note_ids:
            return set()
        links = await session.execute(
            select(NoteLink.source_note_id, NoteLink.target_note_id).where(
                NoteLink.workspace_id == workspace_id,
                (NoteLink.source_note_id.in_(note_ids) | NoteLink.target_note_id.in_(note_ids)),
            )
        )
        return {value for row in links for value in row if value not in note_ids}
