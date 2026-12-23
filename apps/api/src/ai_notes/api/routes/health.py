import logging
from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel

from ai_notes.core.config import Settings, get_settings

router = APIRouter(tags=["system"])
logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    environment: str
    mcp_url: str | None = None


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    settings: Settings = get_settings()
    logger.info(
        "Health check completed scope=system request_id=%s",
        request.state.request_id,
    )
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        environment=settings.environment,
        mcp_url=(
            settings.mcp_canonical_url
            if settings.mcp_enabled and settings.mcp_is_configured
            else None
        ),
    )
