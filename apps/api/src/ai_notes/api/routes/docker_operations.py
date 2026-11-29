"""Allowlisted deployment queue, controller protocol, and live status stream."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select, update
from sqlalchemy.exc import SQLAlchemyError

from ai_notes.api.dependencies import DatabaseSession, DeploymentController, DockerOperator
from ai_notes.core.config import get_settings
from ai_notes.db.models import DeploymentOperation, DeploymentOperationEvent, utc_now
from ai_notes.db.session import session_factory

router = APIRouter(tags=["internal"])
logger = logging.getLogger(__name__)
Action = Literal["build", "restart"]
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


class DockerOperationRequest(BaseModel):
    service: str
    action: Action


class DockerOperationResponse(BaseModel):
    id: str
    service: str
    action: Action
    status: str
    message: str
    created_at: datetime


class ControllerUpdateRequest(BaseModel):
    status: Literal["completed", "failed", "cancelled"]
    message: str = "Operation finished"


def _response(operation: DeploymentOperation) -> DockerOperationResponse:
    return DockerOperationResponse.model_validate(operation, from_attributes=True)


def _assert_allowed(service: str) -> None:
    if service not in get_settings().docker_allowed_services:
        raise HTTPException(
            status_code=404, detail="Docker service is not enabled for this console."
        )


async def _event(session: DatabaseSession, operation: DeploymentOperation, message: str) -> None:
    session.add(
        DeploymentOperationEvent(
            operation_id=operation.id, status=operation.status, message=message
        )
    )


@router.get("/docker/services", response_model=list[str])
async def list_docker_services(_: DockerOperator) -> list[str]:
    return sorted(get_settings().docker_allowed_services)


@router.post(
    "/docker/operations",
    response_model=DockerOperationResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def queue_docker_operation(
    request: DockerOperationRequest, auth: DockerOperator, session: DatabaseSession
) -> DockerOperationResponse:
    _assert_allowed(request.service)
    actor_email = auth.user.email.strip().casefold()
    operation = DeploymentOperation(
        service=request.service,
        action=request.action,
        requested_by_email=actor_email,
        message="Operation queued",
    )
    session.add(operation)
    await session.flush()
    await _event(session, operation, operation.message)
    await session.commit()
    logger.info(
        "Deployment operation queued household_id=%s actor_email=%s service=%s action=%s",
        auth.workspace.id,
        actor_email,
        request.service,
        request.action,
    )
    return _response(operation)


@router.post("/docker/controller/claim", response_model=DockerOperationResponse | None)
async def claim_docker_operation(
    _: DeploymentController, session: DatabaseSession
) -> DockerOperationResponse | None:
    operation = await session.scalar(
        select(DeploymentOperation)
        .where(DeploymentOperation.status == "queued")
        .order_by(DeploymentOperation.created_at.desc(), DeploymentOperation.id.desc())
        .with_for_update(skip_locked=True)
    )
    if operation is None:
        return None
    await session.execute(
        update(DeploymentOperation)
        .where(DeploymentOperation.status == "queued", DeploymentOperation.id != operation.id)
        .values(
            status="cancelled",
            completed_at=utc_now(),
            message="Superseded by a newer operation",
        )
    )
    operation.status = "running"
    operation.started_at = utc_now()
    operation.message = "Operation started"
    await _event(session, operation, operation.message)
    await session.commit()
    logger.info("Deployment operation claimed scope=system operation_id=%s", operation.id)
    return _response(operation)


@router.get("/docker/controller/pending")
async def has_pending_docker_operation(
    _: DeploymentController, session: DatabaseSession
) -> dict[str, bool]:
    """Let the controller interrupt its child process for a newer request."""
    pending = await session.scalar(
        select(DeploymentOperation.id).where(DeploymentOperation.status == "queued").limit(1)
    )
    return {"pending": pending is not None}


@router.post("/docker/controller/operations/{operation_id}", response_model=DockerOperationResponse)
async def finish_docker_operation(
    operation_id: str,
    update_request: ControllerUpdateRequest,
    _: DeploymentController,
    session: DatabaseSession,
) -> DockerOperationResponse:
    operation = await session.get(DeploymentOperation, operation_id)
    if operation is None:
        raise HTTPException(status_code=404, detail="Operation not found.")
    if operation.status in TERMINAL_STATUSES:
        return _response(operation)
    operation.status = update_request.status
    operation.completed_at = utc_now()
    operation.message = update_request.message[:255]
    await _event(session, operation, operation.message)
    await session.commit()
    logger.info(
        "Deployment operation finished scope=system operation_id=%s status=%s",
        operation.id,
        operation.status,
    )
    return _response(operation)


@router.get("/docker/operations/{operation_id}/events")
async def stream_docker_operation_events(
    operation_id: str, _: DockerOperator, request: Request
) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        last_created: datetime | None = None
        last_id = ""
        correlation_id = request.headers.get("x-request-id") or str(uuid4())
        while not await request.is_disconnected():
            try:
                async with session_factory() as session:
                    statement = select(DeploymentOperationEvent).where(
                        DeploymentOperationEvent.operation_id == operation_id
                    )
                    if last_created is not None:
                        statement = statement.where(
                            (DeploymentOperationEvent.created_at > last_created)
                            | (
                                (DeploymentOperationEvent.created_at == last_created)
                                & (DeploymentOperationEvent.id > last_id)
                            )
                        )
                    rows = (
                        await session.scalars(
                            statement.order_by(
                                DeploymentOperationEvent.created_at, DeploymentOperationEvent.id
                            )
                        )
                    ).all()
            except asyncio.CancelledError:
                raise
            except SQLAlchemyError as error:
                logger.exception(
                    "Deployment event stream failed scope=system operation_id=%s error_type=%s",
                    correlation_id,
                    type(error).__name__,
                )
                yield (
                    "event: error\n"
                    "data: "
                    f"{json.dumps({'code': 'stream_unavailable', 'request_id': correlation_id})}\n\n"
                )
                return
            except Exception as error:
                logger.exception(
                    "Deployment event stream unexpected failure scope=system operation_id=%s "
                    "error_type=%s",
                    correlation_id,
                    type(error).__name__,
                )
                yield (
                    "event: error\n"
                    "data: "
                    f"{json.dumps({'code': 'stream_unavailable', 'request_id': correlation_id})}\n\n"
                )
                return
            for event in rows:
                last_created, last_id = event.created_at, event.id
                data = json.dumps({"status": event.status, "message": event.message})
                yield f"id: {event.id}\nevent: operation\ndata: {data}\n\n"
                if event.status in TERMINAL_STATUSES:
                    return
            yield ": keep-alive\n\n"
            await asyncio.sleep(1)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
