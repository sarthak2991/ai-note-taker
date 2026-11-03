from datetime import datetime

from fastapi import APIRouter, Query
from pydantic import BaseModel
from sqlalchemy import Select, distinct, select

from ai_notes.api.dependencies import DatabaseSession, InternalLogViewer
from ai_notes.db.models import OperationalEvent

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
