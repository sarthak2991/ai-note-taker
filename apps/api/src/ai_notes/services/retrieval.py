"""Local embedding persistence and hybrid retrieval for indexed note chunks."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace

from ai_kit.embeddings import EmbeddingEncoder
from sqlalchemy import and_, func, literal_column, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import (
    Attachment,
    ChunkCard,
    ContentChunk,
    ContentEmbedding,
    ContentExtraction,
    ExtractionJob,
    Note,
    NoteVersion,
)
from ai_notes.services.chunk_cards import ChunkReranker

logger = logging.getLogger(__name__)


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
    embedding: tuple[float, ...] = ()
    card_importance: str = ""
    card_description: str = ""
    card_topics: tuple[str, ...] = ()
    card_section_topic: str = ""
    card_description_embedding: tuple[float, ...] = ()
    score: float = 0.0


@dataclass(frozen=True)
class UpdateChunkMapping:
    """A bounded relationship between document evidence and a target-note chunk."""

    document_chunk: RetrievedChunk
    note_chunk: RetrievedChunk
    semantic_score: float
    lexical_score: float
    score: float


def map_update_chunks(
    document_chunks: list[RetrievedChunk],
    note_chunks: list[RetrievedChunk],
    *,
    minimum_score: float = 0.7,
) -> list[UpdateChunkMapping]:
    """Map selected document evidence to target-note chunks with a 50/50 score.

    Document card descriptions and topics enrich the lexical representation. When
    a card description embedding is available it is preferred for the document's
    semantic score; otherwise the indexed chunk embedding is used.
    """
    if not 0 <= minimum_score <= 1:
        raise ValueError("minimum_score_must_be_between_zero_and_one")
    note_texts = [_mapping_text(note_chunk) for note_chunk in note_chunks]
    mappings: list[UpdateChunkMapping] = []
    for document_chunk in document_chunks:
        lexical_scores = _bm25_scores(_mapping_text(document_chunk), note_texts)
        scored = sorted(
            (
                UpdateChunkMapping(
                    document_chunk=document_chunk,
                    note_chunk=note_chunk,
                    semantic_score=_mapping_semantic_score(document_chunk, note_chunk),
                    lexical_score=lexical_scores[note_index],
                    score=0.0,
                )
                for note_index, note_chunk in enumerate(note_chunks)
            ),
            key=lambda mapping: (
                0.5 * mapping.semantic_score + 0.5 * mapping.lexical_score,
                mapping.note_chunk.chunk_id,
            ),
            reverse=True,
        )
        for mapping in scored:
            score = 0.5 * mapping.semantic_score + 0.5 * mapping.lexical_score
            if score < minimum_score:
                continue
            mappings.append(
                replace(
                    mapping,
                    score=score,
                )
            )
    return mappings


def _mapping_semantic_score(document_chunk: RetrievedChunk, note_chunk: RetrievedChunk) -> float:
    document_vectors = (
        document_chunk.card_description_embedding,
        document_chunk.embedding,
    )
    note_vectors = (
        note_chunk.card_description_embedding,
        note_chunk.embedding,
    )
    for document_vector in document_vectors:
        for note_vector in note_vectors:
            if document_vector and note_vector and len(document_vector) == len(note_vector):
                return max(0.0, min(1.0, _cosine(document_vector, note_vector)))
    return 0.0


def _mapping_text(chunk: RetrievedChunk) -> str:
    return " ".join(
        str(value)
        for value in (
            chunk.text,
            chunk.section_path,
            chunk.card_description,
            chunk.card_topics,
            chunk.card_section_topic,
        )
        if value
    )


def _retrieval_text(chunk: ContentChunk) -> str:
    """Include indexed section headings in the lexical retrieval document."""
    heading = " > ".join(chunk.section_path or ())
    return f"{heading}\n{chunk.search_text}" if heading else chunk.search_text


def _bm25_scores(query: str, texts: list[str]) -> list[float]:
    query_terms = re.findall(r"[\w]+", query.casefold())
    documents = [re.findall(r"[\w]+", text.casefold()) for text in texts]
    if not query_terms or not documents:
        return [0.0] * len(texts)
    average_length = sum(len(document) for document in documents) / len(documents)
    if average_length == 0:
        return [0.0] * len(texts)
    scores: list[float] = []
    for document in documents:
        score = 0.0
        for term in set(query_terms):
            document_frequency = sum(term in candidate for candidate in documents)
            inverse_frequency = math.log(
                1 + (len(documents) - document_frequency + 0.5) / (document_frequency + 0.5)
            )
            frequency = document.count(term)
            denominator = frequency + 1.2 * (
                1 - 0.75 + 0.75 * len(document) / average_length
            )
            score += inverse_frequency * frequency * 2.2 / denominator if denominator else 0.0
        scores.append(score)
    maximum = max(scores, default=0.0)
    return [score / maximum if maximum else 0.0 for score in scores]


def rank_local_hybrid_candidates[RankedValue](
    candidates: list[tuple[str, str, tuple[float, ...], RankedValue]],
    *,
    prompt: str,
    encoder: EmbeddingEncoder,
    limit: int,
) -> list[RankedValue]:
    """Apply equal-weight lexical/cosine ranking to in-memory chunks.

    This is intentionally database-independent so local evaluation uses the same
    fallback ranking policy as production SQLite development and test runs.
    """
    try:
        query_vector = tuple(encoder.encode(prompt))
    except Exception:
        query_vector = ()
    by_id = {candidate[0]: candidate[3] for candidate in candidates}
    lexical_scores = dict(
        zip(
            (candidate[0] for candidate in candidates),
            _bm25_scores(prompt, [candidate[1] for candidate in candidates]),
            strict=True,
        )
    )
    selected_ids = sorted(
        by_id,
        key=lambda candidate_id: (
            0.5 * lexical_scores[candidate_id]
            + 0.5
            * max(
                0.0,
                _cosine(
                    query_vector,
                    next(candidate[2] for candidate in candidates if candidate[0] == candidate_id),
                ),
            ),
            candidate_id,
        ),
        reverse=True,
    )[:limit]
    return [by_id[candidate_id] for candidate_id in selected_ids]


def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if not left or len(left) != len(right):
        return -1.0
    magnitude = math.sqrt(sum(value * value for value in left)) * math.sqrt(
        sum(value * value for value in right)
    )
    return sum(a * b for a, b in zip(left, right, strict=True)) / magnitude if magnitude else -1.0


class ChunkEmbeddingService:
    """Persists normalized local embeddings without making model access a network dependency."""

    def __init__(
        self,
        *,
        encoder: EmbeddingEncoder,
        model_name: str,
        model_revision: str,
        batch_size: int = 8,
    ) -> None:
        if batch_size < 1:
            raise ValueError("embedding_batch_size_must_be_positive")
        self.encoder = encoder
        self.model_name = model_name
        self.model_revision = model_revision
        self.batch_size = batch_size

    async def index(self, session: AsyncSession, *, chunks: list[ContentChunk]) -> None:
        pending: list[tuple[ContentChunk, ContentEmbedding]] = []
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
            pending.append((chunk, embedding))

        for offset in range(0, len(pending), self.batch_size):
            batch = pending[offset : offset + self.batch_size]
            texts = [chunk.search_text for chunk, _ in batch]
            try:
                encode_many = getattr(self.encoder, "encode_many", None)
                if callable(encode_many):
                    vectors = encode_many(texts, batch_size=self.batch_size)
                else:
                    vectors = tuple(self.encoder.encode(text) for text in texts)
                if len(vectors) != len(batch):
                    raise ValueError("embedding_count_mismatch")
            except Exception:
                for _, embedding in batch:
                    embedding.status = "failed"
                    embedding.error_code = "embedding_failed"
                continue
            for (_, embedding), vector in zip(batch, vectors, strict=True):
                embedding.vector_data = list(vector)
                if not embedding.vector_data:
                    embedding.status = "failed"
                    embedding.error_code = "embedding_failed"
                    continue
                embedding.status = "indexed"
        logger.info(
            "Chunk embeddings indexed scope=system operation=ingestion chunk_count=%s", len(chunks)
        )


class RetrievalService:
    """SQLite-safe hybrid search over selected or workspace-current indexed revisions."""

    def __init__(
        self,
        *,
        encoder: EmbeddingEncoder,
        model_name: str,
        model_revision: str,
        reranker: ChunkReranker | None = None,
        reranker_card_provider: str = "groq",
        reranker_card_models: tuple[str, ...] = (),
    ) -> None:
        self.encoder = encoder
        self.model_name = model_name
        self.model_revision = model_revision
        self.reranker = reranker
        self.reranker_card_provider = reranker_card_provider
        self.reranker_card_models = reranker_card_models

    def encode_query(self, prompt: str) -> tuple[float, ...]:
        """Return the local semantic query vector without making retrieval mandatory."""
        try:
            return tuple(self.encoder.encode(prompt))
        except Exception:
            return ()

    async def retrieve(
        self,
        session: AsyncSession,
        *,
        workspace_id: str,
        prompt: str,
        revisions_by_note_id: dict[str, str],
        revisions_by_attachment_id: dict[str, str] | None = None,
        limit: int | None = 8,
        min_score: float | None = None,
        post_rrf_cosine_threshold: float | None = None,
        rerank: bool = False,
    ) -> list[RetrievedChunk]:
        revisions_by_attachment_id = revisions_by_attachment_id or {}
        if not revisions_by_note_id and not revisions_by_attachment_id:
            return []
        note_rows = list(
            await session.execute(
                select(ContentChunk, ContentEmbedding, Note, NoteVersion)
                .join(ContentExtraction, ContentExtraction.id == ContentChunk.content_extraction_id)
                .join(
                    NoteVersion,
                    or_(
                        and_(
                            NoteVersion.content_extraction_id == ContentExtraction.id,
                            NoteVersion.content_checksum == ContentExtraction.source_checksum,
                        ),
                        and_(
                            NoteVersion.content_extraction_id.is_(None),
                            NoteVersion.content_checksum.is_(None),
                            ContentExtraction.note_version_id == NoteVersion.id,
                            ContentExtraction.source_revision_id == NoteVersion.drive_revision_id,
                        ),
                    ),
                )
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
                    Note.deleted_at.is_(None),
                    Note.drive_trashed.is_(False),
                    NoteVersion.drive_revision_id.in_(revisions_by_note_id.values()),
                    ContentExtraction.status == "indexed",
                )
            )
        )
        attachment_rows = [] if not revisions_by_attachment_id else list(
            await session.execute(
                select(ContentChunk, ContentEmbedding, Attachment, Attachment)
                .join(ContentExtraction, ContentExtraction.id == ContentChunk.content_extraction_id)
                .join(
                    Attachment,
                    or_(
                        and_(
                            Attachment.content_extraction_id == ContentExtraction.id,
                            Attachment.content_checksum == ContentExtraction.source_checksum,
                        ),
                        and_(
                            Attachment.content_extraction_id.is_(None),
                            Attachment.content_checksum.is_(None),
                            ContentExtraction.attachment_id == Attachment.id,
                        ),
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
                .where(
                    ContentChunk.workspace_id == workspace_id,
                    or_(
                        *(
                            or_(
                                and_(
                                    Attachment.id == attachment_id,
                                    Attachment.content_revision_id == revision_id,
                                    Attachment.content_extraction_id == ContentExtraction.id,
                                    Attachment.content_checksum == ContentExtraction.source_checksum,
                                ),
                                and_(
                                    Attachment.id == attachment_id,
                                    Attachment.content_extraction_id.is_(None),
                                    Attachment.content_checksum.is_(None),
                                    ContentExtraction.attachment_id == Attachment.id,
                                    ContentExtraction.source_revision_id == revision_id,
                                ),
                            )
                            for attachment_id, revision_id in revisions_by_attachment_id.items()
                        )
                    ),
                    Attachment.deleted_at.is_(None),
                    Attachment.drive_trashed.is_(False),
                    ContentExtraction.status == "indexed",
                )
            )
        )
        rows = [("note", *row) for row in note_rows] + [
            ("attachment", *row) for row in attachment_rows
        ]
        return await self._rank(
            session,
            rows,
            prompt=prompt,
            limit=limit,
            min_score=min_score,
            post_rrf_cosine_threshold=post_rrf_cosine_threshold,
            rerank=rerank,
        )

    async def retrieve_workspace(
        self,
        session: AsyncSession,
        *,
        workspace_id: str,
        prompt: str,
        limit: int = 8,
        min_score: float | None = None,
        viewer_user_id: str | None = None,
        candidate_scope: str | None = None,
        scope_folder_id: str | None = None,
        note_only: bool = False,
        document_title: str | None = None,
        section_topic: str | None = None,
        has_equation: bool = False,
        has_table: bool = False,
        metadata_topics: tuple[str, ...] = (),
        post_rrf_cosine_threshold: float | None = None,
        rerank: bool = False,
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
            Note.drive_trashed.is_(False),
            ContentExtraction.status == "indexed",
            or_(
                and_(
                    NoteVersion.content_extraction_id == ContentExtraction.id,
                    NoteVersion.content_checksum == ContentExtraction.source_checksum,
                ),
                and_(
                    NoteVersion.content_extraction_id.is_(None),
                    NoteVersion.content_checksum.is_(None),
                    ContentExtraction.note_version_id == NoteVersion.id,
                    ContentExtraction.source_revision_id == NoteVersion.drive_revision_id,
                ),
            ),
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
                .join(
                    NoteVersion,
                    or_(
                        NoteVersion.content_extraction_id == ContentExtraction.id,
                        and_(
                            NoteVersion.content_extraction_id.is_(None),
                            ContentExtraction.note_version_id == NoteVersion.id,
                        ),
                    ),
                )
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
            Attachment.drive_trashed.is_(False),
            ContentExtraction.status == "indexed",
            or_(
                and_(
                    Attachment.content_extraction_id == ContentExtraction.id,
                    Attachment.content_checksum == ContentExtraction.source_checksum,
                    Attachment.content_revision_id.is_not(None),
                ),
                and_(
                    Attachment.content_extraction_id.is_(None),
                    Attachment.content_checksum.is_(None),
                    ContentExtraction.attachment_id == Attachment.id,
                    ContentExtraction.source_revision_id == ExtractionJob.source_revision_id,
                ),
            ),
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
                    select(ContentChunk, ContentEmbedding, Attachment, Attachment)
                    .join(
                        ContentExtraction,
                        ContentExtraction.id == ContentChunk.content_extraction_id,
                    )
                    .join(
                        Attachment,
                        or_(
                            and_(
                                Attachment.content_extraction_id == ContentExtraction.id,
                                Attachment.content_checksum == ContentExtraction.source_checksum,
                            ),
                            and_(
                                Attachment.content_extraction_id.is_(None),
                                Attachment.content_checksum.is_(None),
                                ContentExtraction.attachment_id == Attachment.id,
                            ),
                        ),
                    )
                    .join(
                        latest_attachment_jobs,
                        latest_attachment_jobs.c.attachment_id == Attachment.id,
                    )
                    .join(
                        ExtractionJob,
                        (ExtractionJob.attachment_id == Attachment.id)
                        & (ExtractionJob.created_at == latest_attachment_jobs.c.created_at)
                        & or_(
                            ExtractionJob.status == "indexed",
                            and_(
                                Attachment.content_extraction_id == ContentExtraction.id,
                                Attachment.content_checksum == ExtractionJob.source_checksum,
                            ),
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
        rows = [("note", *row) for row in note_rows] + [
            ("attachment", *row) for row in attachment_rows
        ]
        if document_title or section_topic or has_equation or has_table or metadata_topics:
            rows = await self._filter_rows_by_metadata(
                session,
                rows,
                document_title=document_title,
                section_topic=section_topic,
                has_equation=has_equation,
                has_table=has_table,
                topics=metadata_topics,
            )
        results = await self._rank(
            session,
            rows,
            prompt=prompt,
            limit=limit,
            min_score=min_score,
            post_rrf_cosine_threshold=post_rrf_cosine_threshold,
            rerank=rerank,
        )
        return results

    async def _filter_rows_by_metadata(
        self,
        session: AsyncSession,
        rows: list[tuple[object, ...]],
        *,
        document_title: str | None,
        section_topic: str | None,
        has_equation: bool,
        has_table: bool,
        topics: tuple[str, ...],
    ) -> list[tuple[object, ...]]:
        """Apply broad-route metadata constraints before score ranking."""
        if not rows:
            return rows
        chunk_ids = [row[1].id for row in rows]
        cards = await session.scalars(
            select(ChunkCard)
            .where(ChunkCard.content_chunk_id.in_(chunk_ids))
            .order_by(ChunkCard.created_at.desc())
        )
        cards_by_chunk: dict[str, ChunkCard] = {}
        for card in cards:
            cards_by_chunk.setdefault(card.content_chunk_id, card)

        title_query = " ".join(document_title.casefold().split()) if document_title else ""
        section_query = " ".join(section_topic.casefold().split()) if section_topic else ""
        topic_queries = tuple(" ".join(topic.casefold().split()) for topic in topics if topic.strip())

        def matches(row: tuple[object, ...], *, soft_topics: bool = True) -> bool:
            _source_type, chunk, _embedding, source, _revision = row
            card = cards_by_chunk.get(chunk.id)
            if title_query:
                available_titles = (
                    getattr(source, "drive_name", None) or "",
                    card.document_title if card else "",
                    *(card.document_title_candidates or () if card else ()),
                )
                if not any(
                    title_query in " ".join(title.casefold().split())
                    for title in available_titles if title
                ):
                    return False
            section_metadata = " ".join(
                " ".join(
                    value for value in (
                        *(chunk.section_path or ()), card.section_topic if card else ""
                    ) if value
                ).casefold().split()
            )
            if section_query and section_query not in section_metadata:
                return False
            # Cardless chunks remain eligible when card-only flags are unavailable.
            if card is not None and has_equation and not card.has_equation:
                return False
            if card is not None and has_table and not card.has_table:
                return False
            if topic_queries and card is not None and soft_topics:
                metadata = " ".join((*(card.topics or ()), card.section_topic, card.document_title)).casefold()
                if not any(topic in metadata for topic in topic_queries):
                    return False
            return True

        constrained = [row for row in rows if matches(row)]
        if topic_queries and not any(
            card is not None
            and any(
                topic in " ".join((*(card.topics or ()), card.section_topic, card.document_title)).casefold()
                for topic in topic_queries
            )
            for card in cards_by_chunk.values()
        ):
            # Match CardContextBuilder's soft metadata behavior when nothing matches.
            constrained = [
                row for row in rows
                if matches(row, soft_topics=False)
            ]
        return constrained

    async def _rank(
        self,
        session: AsyncSession,
        rows: list[tuple[object, ...]],
        *,
        prompt: str,
        limit: int | None,
        min_score: float | None = None,
        post_rrf_cosine_threshold: float | None = None,
        rerank: bool = False,
    ) -> list[RetrievedChunk]:
        try:
            query_vector = self.encoder.encode(prompt)
        except Exception:
            query_vector = ()
        by_id = {row[1].id: row for row in rows}
        scored = sorted(
            (
                (
                    row[1].id,
                    0.5 * lexical_score
                    + 0.5
                    * max(
                        0.0,
                        self._cosine(
                            query_vector,
                            tuple(row[2].vector_data or ()),
                        )
                        if row[2]
                        else 0.0,
                    ),
                )
                for row, lexical_score in zip(
                    rows,
                    _bm25_scores(prompt, [_retrieval_text(row[1]) for row in rows]),
                    strict=True,
                )
            ),
            key=lambda item: (item[1], item[0]),
            reverse=True,
        )
        if min_score is not None:
            if not 0 <= min_score <= 1:
                raise ValueError("min_score_must_be_between_zero_and_one")
            scored = [item for item in scored if item[1] >= min_score]
        selected_scores = scored if limit is None else scored[:limit]
        scores_by_id = dict(selected_scores)
        selected = [chunk_id for chunk_id, _ in selected_scores]
        if post_rrf_cosine_threshold is not None:
            if query_vector:
                selected = [
                    chunk_id
                    for chunk_id in selected
                    if self._cosine(
                        query_vector,
                        tuple(by_id[chunk_id][2].vector_data or ()) if by_id[chunk_id][2] else (),
                    )
                    >= post_rrf_cosine_threshold
                ]
                logger.info(
                    "Post-hybrid chunks filtered scope=system operation_id=retrieval_rerank "
                    "threshold=%s retained_count=%s",
                    post_rrf_cosine_threshold,
                    len(selected),
                )
            else:
                logger.info(
                    "Post-hybrid filtering skipped scope=system operation_id=retrieval_rerank "
                    "reason=query_vector_unavailable"
                )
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
                        else (
                            revision.content_revision_id
                            if hasattr(revision, "content_revision_id")
                            else revision.source_revision_id
                        )
                    ),
                    text=chunk.text,
                    score=scores_by_id[chunk_id],
                    section_path=tuple(chunk.section_path or ()),
                    line_start=chunk.line_start,
                    line_end=chunk.line_end,
                    embedding=(
                        tuple(by_id[chunk_id][2].vector_data or ())
                        if by_id[chunk_id][2]
                        else ()
                    ),
                )
            )
        cards = await self._cards_for_chunks(session, [chunk.chunk_id for chunk in result])
        enriched_result: list[RetrievedChunk] = []
        for chunk in result:
            card = cards.get(chunk.chunk_id)
            enriched_result.append(
                replace(
                    chunk,
                    card_description=card.description if card else "",
                    card_importance=card.importance if card else "",
                    card_topics=tuple(card.topics or ()) if card else (),
                    card_section_topic=card.section_topic if card else "",
                    card_description_embedding=(
                        self._card_description_embedding(card) if card else ()
                    ),
                )
            )
        result = enriched_result
        if not rerank or self.reranker is None or not result:
            return result
        cards = await self._reranker_cards(session, [chunk.chunk_id for chunk in result])
        reranked = await asyncio.to_thread(
            _rerank_qa_candidates,
            result,
            cards,
            prompt,
            self.reranker,
        )
        logger.info(
            "QA reranking applied scope=system operation_id=retrieval_rerank "
            "candidate_count=%s retained_count=%s",
            len(result),
            len(reranked),
        )
        return reranked

    def _encode_card_description(self, card: ChunkCard) -> tuple[float, ...]:
        text = " ".join(
            value
            for value in (
                card.section_topic,
                " ".join(card.topics or ()),
                card.description,
            )
            if value
        )
        try:
            return tuple(self.encoder.encode(text))
        except Exception:
            return ()

    def _card_description_embedding(self, card: ChunkCard) -> tuple[float, ...]:
        if (
            card.description_vector_data
            and card.description_embedding_model_name == self.model_name
            and card.description_embedding_model_revision == self.model_revision
        ):
            return tuple(card.description_vector_data)
        return self._encode_card_description(card)

    async def _cards_for_chunks(
        self, session: AsyncSession, chunk_ids: list[str]
    ) -> dict[str, ChunkCard]:
        if not chunk_ids:
            return {}
        cards = await session.scalars(
            select(ChunkCard)
            .where(ChunkCard.content_chunk_id.in_(chunk_ids))
            .order_by(ChunkCard.created_at.desc())
        )
        selected: dict[str, ChunkCard] = {}
        for card in cards:
            current = selected.get(card.content_chunk_id)
            if current is None or (
                card.description_vector_data is not None
                and current.description_vector_data is None
            ):
                selected[card.content_chunk_id] = card
        return selected

    async def _reranker_cards(
        self, session: AsyncSession, chunk_ids: list[str]
    ) -> dict[str, ChunkCard]:
        if not chunk_ids or not self.reranker_card_models:
            return {}
        cards = await session.scalars(
            select(ChunkCard).where(
                ChunkCard.content_chunk_id.in_(chunk_ids),
                ChunkCard.model_name == self.reranker_card_provider,
                ChunkCard.model_revision.in_(self.reranker_card_models),
            )
        )
        model_order = {model: index for index, model in enumerate(self.reranker_card_models)}
        selected: dict[str, ChunkCard] = {}
        for card in cards:
            current = selected.get(card.content_chunk_id)
            if current is None or model_order[card.model_revision] < model_order[current.model_revision]:
                selected[card.content_chunk_id] = card
        return selected

    @staticmethod
    async def _postgres_lexical_ids(
        session: AsyncSession, *, rows: list[tuple[object, ...]], prompt: str
    ) -> list[str] | None:
        """Rank eligible chunks with the stored PostgreSQL tsvector when available.

        SQLite remains the lightweight test/development backend, so it deliberately
        retains the application-side lexical fallback above.
        """
        if not rows or session.bind is None or session.bind.dialect.name != "postgresql":
            return None
        search_vector = literal_column("content_chunks.search_vector")
        query = func.websearch_to_tsquery("english", prompt)
        result = await session.scalars(
            select(ContentChunk.id)
            .where(
                ContentChunk.id.in_([row[1].id for row in rows]),
                search_vector.op("@@")(query),
            )
            .order_by(func.ts_rank_cd(search_vector, query).desc(), ContentChunk.id)
            .limit(50)
        )
        return list(result)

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


def _reranker_text(chunk: RetrievedChunk, card: ChunkCard | None) -> str:
    """Give the QA cross-encoder card metadata plus chunk evidence."""
    heading = (card.section_topic if card else "") or " > ".join(chunk.section_path)
    topics = ", ".join(card.topics or ()) if card else ""
    description = card.description if card else ""
    return (
        f"Heading: {heading}\n"
        f"Topics: {topics}\n"
        f"Description: {description}\n"
        f"Chunk: {chunk.text}"
    )


def _rerank_qa_candidates(
    candidates: list[RetrievedChunk],
    cards: Mapping[str, ChunkCard],
    prompt: str,
    reranker: ChunkReranker,
) -> list[RetrievedChunk]:
    texts = [_reranker_text(chunk, cards.get(chunk.chunk_id)) for chunk in candidates]
    scores = reranker.score(prompt, texts)
    if len(scores) != len(candidates):
        raise RuntimeError("qa_cross_encoder_score_count_mismatch")
    scored = sorted(zip(scores, candidates, strict=True), key=lambda value: value[0], reverse=True)
    if len(scored) < 2:
        return [candidate for _, candidate in scored]
    gaps = [scored[index][0] - scored[index + 1][0] for index in range(len(scored) - 1)]
    knee_index = max(range(len(gaps)), key=gaps.__getitem__)
    if gaps[knee_index] <= 0:
        return [candidate for _, candidate in scored]
    return [candidate for _, candidate in scored[: knee_index + 1]]
