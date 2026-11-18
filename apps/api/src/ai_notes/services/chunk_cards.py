"""Heading-aware local-LLM cards and deterministic evidence coverage planning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import (
    Attachment,
    ChunkCard,
    ContentChunk,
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


@dataclass(frozen=True)
class CardContext:
    labels: tuple[str, ...]
    chunks: tuple[tuple[ContentChunk, str | None, str | None, str, str, str], ...]


class ChunkCardService:
    def __init__(self, *, provider: ChunkCardProvider, batch_size: int = 6) -> None:
        self.provider = provider
        self.batch_size = batch_size

    async def describe(self, session: AsyncSession, *, chunks: list[ContentChunk]) -> None:
        pending = []
        for chunk in chunks:
            exists = await session.scalar(
                select(ChunkCard).where(
                    ChunkCard.content_chunk_id == chunk.id,
                    ChunkCard.model_name == self.provider.provider_name,
                    ChunkCard.model_revision == self.provider.model,
                    ChunkCard.input_checksum == chunk.content_checksum,
                )
            )
            if exists is None:
                pending.append(chunk)
        for start in range(0, len(pending), self.batch_size):
            batch = pending[start : start + self.batch_size]
            output = await self.provider.describe_chunks(
                chunks=[
                    {
                        "chunk_id": chunk.id,
                        "heading": " > ".join(chunk.section_path or ()),
                        "text": chunk.text,
                    }
                    for chunk in batch
                ]
            )
            by_id = {str(value["chunk_id"]): value for value in output}
            for chunk in batch:
                card = by_id.get(chunk.id)
                if card is None:
                    raise ValueError("missing_chunk_card")
                session.add(
                    ChunkCard(
                        workspace_id=chunk.workspace_id,
                        content_chunk_id=chunk.id,
                        model_name=self.provider.provider_name,
                        model_revision=self.provider.model,
                        input_checksum=chunk.content_checksum,
                        description=str(card["description"]),
                        importance=str(card["importance"]),
                        coverage_roles=list(card["coverage_roles"]),
                    )
                )


class CardContextBuilder:
    """Uses request relevance plus intrinsic importance; chunks remain the only evidence."""

    def __init__(self, *, provider_name: str, model: str, max_chunks_per_heading: int = 5) -> None:
        self.provider_name = provider_name
        self.model = model
        self.max_chunks_per_heading = max_chunks_per_heading

    async def build(
        self,
        session: AsyncSession,
        *,
        workspace_id: str,
        instruction: str,
        note_revisions: dict[str, str],
        attachment_revisions: dict[str, str],
    ) -> CardContext | None:
        rows = await self._rows(session, workspace_id, note_revisions, attachment_revisions)
        if not rows:
            return None
        terms = set(instruction.casefold().split())
        weights = {"core": 3, "supporting": 2, "boilerplate": 1}
        ranked = sorted(
            rows,
            key=lambda row: (
                weights.get(row[1].importance, 0),
                len(
                    terms
                    & set(
                        (row[1].description + " " + " ".join(row[0].section_path or ()))
                        .casefold()
                        .split()
                    )
                ),
                -row[0].ordinal,
            ),
            reverse=True,
        )
        counts: dict[tuple[str, ...], int] = {}
        selected = []
        for row in ranked:
            heading = tuple(row[0].section_path or ("Untitled",))
            if counts.get(heading, 0) >= self.max_chunks_per_heading:
                continue
            counts[heading] = counts.get(heading, 0) + 1
            selected.append(row)
        selected.sort(key=lambda row: (row[5], row[0].ordinal))
        labels = tuple(
            dict.fromkeys(" > ".join(row[0].section_path or ("Untitled",)) for row in selected)
        )
        return CardContext(
            labels,
            tuple(
                (chunk, note_id, attachment_id, source_type, revision_id, card.description)
                for chunk, card, note_id, attachment_id, source_type, revision_id in selected
            ),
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
            ChunkCard.model_revision == self.model,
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
