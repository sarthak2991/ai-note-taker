import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from ai_notes.api.routes.assistant import router as assistant_router
from ai_notes.api.routes.auth import router as auth_router
from ai_notes.api.routes.drive import router as drive_router
from ai_notes.api.routes.health import router as health_router
from ai_notes.api.routes.notes import router as notes_router
from ai_notes.api.routes.organization import router as organization_router
from ai_notes.core.config import get_settings
from ai_notes.core.logging import configure_logging
from ai_notes.db.models import Base
from ai_notes.db.session import engine

settings = get_settings()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    configure_logging(settings.log_level)
    if settings.auto_create_schema:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        logger.info("Database schema prepared scope=system operation_id=startup")
    logger.info("API startup completed scope=system operation_id=startup")
    yield
    logger.info("API shutdown completed scope=system operation_id=shutdown")
    await engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_request_context(request: Request, call_next) -> Response:
        request_id = request.headers.get("x-request-id") or str(uuid4())
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["x-request-id"] = request_id
        logger.info(
            "Request handling completed scope=system request_id=%s method=%s path=%s status=%s",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
        )
        return response

    app.include_router(health_router, prefix="/api/v1")
    app.include_router(auth_router, prefix="/api/v1/auth")
    app.include_router(drive_router, prefix="/api/v1/drive")
    app.include_router(notes_router, prefix="/api/v1/notes")
    app.include_router(organization_router, prefix="/api/v1")
    app.include_router(assistant_router, prefix="/api/v1/assistant")
    return app


app = create_app()
