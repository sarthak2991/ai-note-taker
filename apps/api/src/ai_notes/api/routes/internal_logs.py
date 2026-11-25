from datetime import datetime

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy import Select, and_, distinct, func, select

from ai_notes.api.dependencies import DatabaseSession, InternalLogViewer, get_llm_audit_service
from ai_notes.db.models import (
    Attachment,
    ChunkCard,
    ContentChunk,
    ContentEmbedding,
    ContentExtraction,
    ExtractionJob,
    LlmAuditRecord,
    OperationalEvent,
)

router = APIRouter(tags=["internal"])


class OperationalEventResponse(BaseModel):
    id: str
    created_at: datetime
    service: str
    level: str
    message: str
    api_path: str
    method: str
    status_code: int
    duration_ms: int
    request_id: str
    actor_email: str | None


class LogFilterOptionsResponse(BaseModel):
    services: list[str]
    api_paths: list[str]
    actors: list[str]


class LlmAuditRecordResponse(BaseModel):
    id: str
    created_at: datetime
    ai_run_id: str
    provider: str
    model: str
    attempt_number: int
    validation: dict[str, object]
    request: object | None
    response: object | None


class IngestionDocumentResponse(BaseModel):
    job_id: str
    attachment_id: str
    drive_file_id: str
    source_revision_id: str
    source_key: str
    mime_type: str
    extractor_version: str
    job_status: str
    job_error_code: str | None
    attempt_count: int
    available_at: datetime
    claimed_at: datetime | None
    completed_at: datetime | None
    created_at: datetime
    updated_at: datetime
    extraction_id: str | None
    extraction_status: str | None
    extraction_error_code: str | None
    extracted_character_count: int | None
    extraction_created_at: datetime | None
    extraction_completed_at: datetime | None


class IngestionEmbeddingResponse(BaseModel):
    status: str
    error_code: str | None
    model_name: str
    model_revision: str
    vector_dimensions: int | None


class IngestionChunkResponse(BaseModel):
    id: str
    ordinal: int
    section_path: list[str]
    page_start: int | None
    page_end: int | None
    line_start: int | None
    line_end: int | None
    character_start: int
    character_end: int
    character_count: int
    text_preview: str
    embedding: IngestionEmbeddingResponse | None
    card_description: str | None
    card_importance: str | None


class IngestionDocumentDetailResponse(IngestionDocumentResponse):
    chunk_count: int
    embedding_count: int
    chunks: list[IngestionChunkResponse]


def _ingestion_document(
    job: ExtractionJob, attachment: Attachment, extraction: ContentExtraction | None
) -> IngestionDocumentResponse:
    return IngestionDocumentResponse(
        job_id=job.id,
        attachment_id=attachment.id,
        drive_file_id=attachment.drive_file_id,
        source_revision_id=job.source_revision_id,
        source_key=job.source_key,
        mime_type=job.mime_type,
        extractor_version=job.extractor_version,
        job_status=job.status,
        job_error_code=job.error_code,
        attempt_count=job.attempt_count,
        available_at=job.available_at,
        claimed_at=job.claimed_at,
        completed_at=job.completed_at,
        created_at=job.created_at,
        updated_at=job.updated_at,
        extraction_id=extraction.id if extraction else None,
        extraction_status=extraction.status if extraction else None,
        extraction_error_code=extraction.error_code if extraction else None,
        extracted_character_count=(
            len(extraction.extracted_text) if extraction and extraction.extracted_text else None
        ),
        extraction_created_at=extraction.created_at if extraction else None,
        extraction_completed_at=extraction.completed_at if extraction else None,
    )


def _filtered_events(
    *,
    service: str | None,
    api_path: str | None,
    level: str | None,
    method: str | None,
    status_min: int | None,
    status_max: int | None,
    actor_email: str | None,
    request_id: str | None,
    search: str | None,
    from_at: datetime | None,
    to_at: datetime | None,
) -> Select[tuple[OperationalEvent]]:
    statement = select(OperationalEvent)
    if service:
        statement = statement.where(OperationalEvent.service == service)
    if api_path:
        statement = statement.where(OperationalEvent.api_path == api_path)
    if level:
        statement = statement.where(OperationalEvent.level == level.upper())
    if method:
        statement = statement.where(OperationalEvent.method == method.upper())
    if status_min is not None:
        statement = statement.where(OperationalEvent.status_code >= status_min)
    if status_max is not None:
        statement = statement.where(OperationalEvent.status_code <= status_max)
    if actor_email:
        statement = statement.where(OperationalEvent.actor_email == actor_email.strip().casefold())
    if request_id:
        statement = statement.where(OperationalEvent.request_id == request_id)
    if search:
        statement = statement.where(OperationalEvent.message.ilike(f"%{search.strip()}%"))
    if from_at:
        statement = statement.where(OperationalEvent.created_at >= from_at)
    if to_at:
        statement = statement.where(OperationalEvent.created_at <= to_at)
    return statement


@router.get("/logs", response_model=list[OperationalEventResponse])
async def list_operational_events(
    _: InternalLogViewer,
    session: DatabaseSession,
    service: str | None = None,
    api_path: str | None = None,
    level: str | None = None,
    method: str | None = None,
    status_min: int | None = Query(default=None, ge=100, le=599),
    status_max: int | None = Query(default=None, ge=100, le=599),
    actor_email: str | None = None,
    request_id: str | None = None,
    search: str | None = Query(default=None, max_length=120),
    from_at: datetime | None = None,
    to_at: datetime | None = None,
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=10_000),
) -> list[OperationalEventResponse]:
    events = await session.scalars(
        _filtered_events(
            service=service,
            api_path=api_path,
            level=level,
            method=method,
            status_min=status_min,
            status_max=status_max,
            actor_email=actor_email,
            request_id=request_id,
            search=search,
            from_at=from_at,
            to_at=to_at,
        )
        .order_by(OperationalEvent.created_at.desc(), OperationalEvent.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return [
        OperationalEventResponse.model_validate(event, from_attributes=True) for event in events
    ]


@router.get("/logs/filters", response_model=LogFilterOptionsResponse)
async def log_filter_options(
    _: InternalLogViewer, session: DatabaseSession
) -> LogFilterOptionsResponse:
    async def values(column: object) -> list[str]:
        return list(
            (
                await session.scalars(
                    select(distinct(column)).where(column.is_not(None)).order_by(column)
                )
            ).all()
        )

    return LogFilterOptionsResponse(
        services=await values(OperationalEvent.service),
        api_paths=await values(OperationalEvent.api_path),
        actors=await values(OperationalEvent.actor_email),
    )


@router.get("/llm-audits", response_model=list[LlmAuditRecordResponse])
async def list_llm_audits(
    auth: InternalLogViewer,
    session: DatabaseSession,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=10_000),
) -> list[LlmAuditRecordResponse]:
    audit = get_llm_audit_service()
    if not audit.enabled:
        return []
    records = list(
        await session.scalars(
            select(LlmAuditRecord)
            .where(LlmAuditRecord.workspace_id == auth.workspace.id)
            .order_by(LlmAuditRecord.created_at.desc(), LlmAuditRecord.id.desc())
            .limit(limit)
            .offset(offset)
        )
    )
    session.add(
        OperationalEvent(
            service="llm_audit",
            level="INFO",
            message="LLM audit records viewed",
            api_path="/api/v1/internal/llm-audits",
            method="GET",
            status_code=200,
            duration_ms=0,
            request_id="llm_audit_view",
            actor_email=auth.user.email.strip().casefold(),
        )
    )
    await session.commit()
    return [
        LlmAuditRecordResponse(
            id=record.id,
            created_at=record.created_at,
            ai_run_id=record.ai_run_id,
            provider=record.provider,
            model=record.model,
            attempt_number=record.attempt_number,
            validation=record.validation,
            request=audit.decrypt(record.encrypted_request),
            response=audit.decrypt(record.encrypted_response),
        )
        for record in records
    ]


@router.get("/ingestion/documents", response_model=list[IngestionDocumentResponse])
async def list_ingestion_documents(
    auth: InternalLogViewer,
    session: DatabaseSession,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=10_000),
) -> list[IngestionDocumentResponse]:
    rows = await session.execute(
        select(ExtractionJob, Attachment, ContentExtraction)
        .join(Attachment, Attachment.id == ExtractionJob.attachment_id)
        .outerjoin(
            ContentExtraction,
            and_(
                ContentExtraction.attachment_id == ExtractionJob.attachment_id,
                ContentExtraction.source_revision_id == ExtractionJob.source_revision_id,
            ),
        )
        .where(ExtractionJob.workspace_id == auth.workspace.id)
        .order_by(ExtractionJob.created_at.desc(), ExtractionJob.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return [
        _ingestion_document(job, attachment, extraction) for job, attachment, extraction in rows
    ]


@router.get("/ingestion/jobs/{job_id}", response_model=IngestionDocumentDetailResponse)
async def get_ingestion_document(
    job_id: str,
    auth: InternalLogViewer,
    session: DatabaseSession,
    chunk_limit: int = Query(default=100, ge=1, le=200),
    chunk_offset: int = Query(default=0, ge=0, le=10_000),
) -> IngestionDocumentDetailResponse:
    row = (
        await session.execute(
            select(ExtractionJob, Attachment, ContentExtraction)
            .join(Attachment, Attachment.id == ExtractionJob.attachment_id)
            .outerjoin(
                ContentExtraction,
                and_(
                    ContentExtraction.attachment_id == ExtractionJob.attachment_id,
                    ContentExtraction.source_revision_id == ExtractionJob.source_revision_id,
                ),
            )
            .where(
                ExtractionJob.workspace_id == auth.workspace.id,
                ExtractionJob.id == job_id,
            )
            .order_by(ExtractionJob.created_at.desc(), ExtractionJob.id.desc())
        )
    ).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion document not found."
        )
    job, attachment, extraction = row
    document = _ingestion_document(job, attachment, extraction)
    if extraction is None:
        return IngestionDocumentDetailResponse(
            **document.model_dump(), chunk_count=0, embedding_count=0, chunks=[]
        )
    chunk_count = await session.scalar(
        select(func.count())
        .select_from(ContentChunk)
        .where(ContentChunk.content_extraction_id == extraction.id)
    )
    embedding_count = await session.scalar(
        select(func.count())
        .select_from(ContentEmbedding)
        .join(ContentChunk, ContentChunk.id == ContentEmbedding.content_chunk_id)
        .where(ContentChunk.content_extraction_id == extraction.id)
    )
    chunks = list(
        await session.scalars(
            select(ContentChunk)
            .where(ContentChunk.content_extraction_id == extraction.id)
            .order_by(ContentChunk.ordinal)
            .limit(chunk_limit)
            .offset(chunk_offset)
        )
    )
    chunk_ids = [chunk.id for chunk in chunks]
    embeddings = list(
        await session.scalars(
            select(ContentEmbedding).where(ContentEmbedding.content_chunk_id.in_(chunk_ids))
        )
        if chunk_ids
        else []
    )
    embeddings_by_chunk = {embedding.content_chunk_id: embedding for embedding in embeddings}
    cards = list(
        await session.scalars(select(ChunkCard).where(ChunkCard.content_chunk_id.in_(chunk_ids)))
        if chunk_ids
        else []
    )
    cards_by_chunk = {card.content_chunk_id: card for card in cards}
    return IngestionDocumentDetailResponse(
        **document.model_dump(),
        chunk_count=chunk_count or 0,
        embedding_count=embedding_count or 0,
        chunks=[
            IngestionChunkResponse(
                id=chunk.id,
                ordinal=chunk.ordinal,
                section_path=chunk.section_path or [],
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                line_start=chunk.line_start,
                line_end=chunk.line_end,
                character_start=chunk.character_start,
                character_end=chunk.character_end,
                character_count=len(chunk.text),
                text_preview=chunk.text[:500],
                embedding=(
                    IngestionEmbeddingResponse(
                        status=embedding.status,
                        error_code=embedding.error_code,
                        model_name=embedding.model_name,
                        model_revision=embedding.model_revision,
                        vector_dimensions=len(embedding.vector_data)
                        if embedding.vector_data is not None
                        else None,
                    )
                    if (embedding := embeddings_by_chunk.get(chunk.id))
                    else None
                ),
                card_description=(
                    card.description if (card := cards_by_chunk.get(chunk.id)) else None
                ),
                card_importance=(card.importance if card else None),
            )
            for chunk in chunks
        ],
    )
