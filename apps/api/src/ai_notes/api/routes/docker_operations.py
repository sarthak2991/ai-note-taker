import logging
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from ai_notes.api.dependencies import DockerOperations, DockerOperator
from ai_notes.services.docker_operations import (
    DockerOperationFailedError,
    DockerOperationsUnavailableError,
)

router = APIRouter(tags=["internal"])
logger = logging.getLogger(__name__)


class DockerOperationRequest(BaseModel):
    service: str
    action: Literal["build", "restart"]


class DockerOperationResponse(BaseModel):
    service: str
    action: Literal["build", "restart"]


@router.get("/docker/services", response_model=list[str])
async def list_docker_services(
    _: DockerOperator,
    operations: DockerOperations,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0, le=10_000),
) -> list[str]:
    try:
        operations.compose_command()
    except DockerOperationsUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return sorted(operations.allowed_services)[offset : offset + limit]


@router.post("/docker/operations", response_model=DockerOperationResponse)
async def run_docker_operation(
    request: DockerOperationRequest,
    auth: DockerOperator,
    operations: DockerOperations,
) -> DockerOperationResponse:
    actor_email = auth.user.email.strip().casefold()
    try:
        result = await operations.perform(service=request.service, action=request.action)
    except DockerOperationsUnavailableError as error:
        logger.warning(
            "Docker operation unavailable household_id=%s actor_email=%s service=%s action=%s",
            auth.workspace.id, actor_email, request.service, request.action,
        )
        raise HTTPException(status_code=503, detail=str(error)) from error
    except DockerOperationFailedError as error:
        logger.warning(
            "Docker operation failed household_id=%s actor_email=%s service=%s action=%s",
            auth.workspace.id, actor_email, request.service, request.action,
        )
        raise HTTPException(status_code=502, detail=str(error)) from error
    logger.info(
        "Docker operation completed household_id=%s actor_email=%s service=%s action=%s",
        auth.workspace.id, actor_email, result.service, result.action,
    )
    return DockerOperationResponse(service=result.service, action=result.action)
