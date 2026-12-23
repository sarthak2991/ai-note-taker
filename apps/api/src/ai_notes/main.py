import asyncio
import logging
import os
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from mcp.server.auth.routes import create_protected_resource_routes
from mcp.server.fastmcp import FastMCP
from pydantic import AnyHttpUrl
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ai_notes.api.errors import (
    public_http_exception_handler,
    public_unhandled_exception_handler,
    public_validation_exception_handler,
)
from ai_notes.api.routes.assistant import router as assistant_router
from ai_notes.api.routes.auth import router as auth_router
from ai_notes.api.routes.docker_operations import router as docker_operations_router
from ai_notes.api.routes.drive import router as drive_router
from ai_notes.api.routes.health import router as health_router
from ai_notes.api.routes.internal_logs import router as internal_logs_router
from ai_notes.api.routes.mcp_connections import router as mcp_connections_router
from ai_notes.api.routes.mcp_review import router as mcp_review_router
from ai_notes.api.routes.notes import router as notes_router
from ai_notes.api.routes.organization import router as organization_router
from ai_notes.core.config import get_settings
from ai_notes.core.logging import (
    RequestLogCapture,
    activate_request_capture,
    configure_logging,
    reset_request_capture,
    request_id_context,
)
from ai_notes.core.request_alerts import REQUEST_ALERT_STATUS_CODES, send_request_error_email
from ai_notes.db.models import Base, OperationalEvent
from ai_notes.db.session import engine, session_factory
from ai_notes.mcp.server import create_mcp_server

settings = get_settings()
logger = logging.getLogger(__name__)


class RequestCompletionCapture:
    """Keep request logs alive until the final ASGI response body is handed off."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = str(uuid4())
        scope.setdefault("state", {})["request_id"] = request_id
        descriptor, log_path = tempfile.mkstemp(prefix=f"ai-notes-{request_id}-", suffix=".log")
        capture = RequestLogCapture(log_path, os.fdopen(descriptor, "w", encoding="utf-8"))
        request_token = request_id_context.set(request_id)
        capture_token = activate_request_capture(capture)
        started_at = perf_counter()
        method = scope["method"]
        path = scope["path"]
        status_code: int | None = None
        finalized = False

        async def send_and_record(message: Message) -> None:
            nonlocal status_code, finalized
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                finalized = True
                state = scope["state"]
                household_id = state.get("household_id")
                actor_email = state.get("actor_email")
                scope_fields = (
                    f"household_id={household_id} actor_email={actor_email}"
                    if household_id and actor_email else "scope=system"
                )
                logger.info(
                    "Request response body sent %s request_id=%s method=%s path=%s status=%s duration_ms=%s",
                    scope_fields, request_id, method, path, status_code,
                    round((perf_counter() - started_at) * 1000),
                )
                if status_code in REQUEST_ALERT_STATUS_CODES:
                    try:
                        outcome = await asyncio.to_thread(
                            send_request_error_email, settings, request_id=request_id,
                            status_code=status_code, method=method, path=path,
                            log_file_path=capture.path, scope_fields=scope_fields,
                        )
                        logger.info(
                            "Request alert attempt finished %s request_id=%s outcome=%s",
                            scope_fields, request_id, outcome,
                        )
                    except Exception:
                        logger.exception(
                            "Request alert delivery failed %s request_id=%s", scope_fields, request_id
                        )

        try:
            await self.app(scope, receive, send_and_record)
        finally:
            if not finalized:
                state = scope["state"]
                household_id = state.get("household_id")
                actor_email = state.get("actor_email")
                scope_fields = (
                    f"household_id={household_id} actor_email={actor_email}"
                    if household_id and actor_email else "scope=system"
                )
                logger.warning(
                    "Request response body incomplete %s request_id=%s method=%s path=%s status=%s",
                    scope_fields, request_id, method, path, status_code,
                )
            reset_request_capture(capture_token)
            request_id_context.reset(request_token)
            capture.close()
            try:
                capture.path.unlink(missing_ok=True)
            except OSError:
                logger.exception("Request log cleanup failed scope=system request_id=%s", request_id)


def create_lifespan(mcp_server: FastMCP | None):
    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level)
        if settings.auto_create_schema:
            async with engine.begin() as connection:
                await connection.run_sync(Base.metadata.create_all)
            logger.info("Database schema prepared scope=system operation_id=startup")
        if mcp_server is not None:
            async with mcp_server.session_manager.run():
                logger.info("MCP session manager started scope=system operation_id=startup")
                logger.info("API startup completed scope=system operation_id=startup")
                yield
        else:
            logger.info("API startup completed scope=system operation_id=startup")
            yield
        logger.info("API shutdown completed scope=system operation_id=shutdown")
        await engine.dispose()

    return lifespan


def create_app() -> FastAPI:
    mcp_server = None
    if settings.mcp_enabled:
        if not settings.mcp_is_configured:
            raise RuntimeError("MCP is enabled without complete Auth0 configuration.")
        mcp_server = create_mcp_server(settings)
    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        lifespan=create_lifespan(mcp_server),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_exception_handler(StarletteHTTPException, public_http_exception_handler)
    app.add_exception_handler(RequestValidationError, public_validation_exception_handler)
    app.add_exception_handler(Exception, public_unhandled_exception_handler)

    @app.middleware("http")
    async def add_request_context(request: Request, call_next) -> Response:
        request_id = request.state.request_id
        started_at = perf_counter()
        logger.info(
            "Request handling started scope=system request_id=%s method=%s path=%s",
            request_id, request.method, request.url.path,
        )
        try:
            try:
                response = await call_next(request)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                # ExceptionMiddleware normally handles endpoint failures inside this
                # middleware. Keep a fallback here so the operational event is still
                # persisted when an exception escapes that boundary.
                response = await public_unhandled_exception_handler(request, error)
            response.headers["x-request-id"] = request_id
            status_code = response.status_code
            level = "ERROR" if status_code >= 500 else "WARNING" if status_code >= 400 else "INFO"
            operational_message = getattr(request.state, "operational_message", None)
            error_code = getattr(request.state, "public_error_code", None)
            error_message = getattr(request.state, "public_error_message", None)
            event_message = (
                operational_message
                if status_code >= 400 and operational_message
                else f"HTTP request failed: {error_code} — {error_message}"
                if status_code >= 400 and error_code and error_message
                else "HTTP request completed"
            )
            try:
                async with session_factory() as session:
                    session.add(
                        OperationalEvent(
                            service="api",
                            level=level,
                            message=event_message,
                            api_path=request.url.path,
                            method=request.method,
                            status_code=status_code,
                            duration_ms=round((perf_counter() - started_at) * 1000),
                            request_id=request_id,
                            actor_email=getattr(request.state, "actor_email", None),
                        )
                    )
                    await session.commit()
            except Exception:
                logger.exception(
                    "Operational event persistence failed scope=system request_id=%s", request_id
                )
            completion_log = (
                logger.error if status_code >= 500 else logger.warning if status_code >= 400 else logger.info
            )
            household_id = getattr(request.state, "household_id", None)
            actor_email = getattr(request.state, "actor_email", None)
            scope_fields = (
                f"household_id={household_id} actor_email={actor_email}"
                if household_id and actor_email else "scope=system"
            )
            completion_log(
                "Request response prepared %s request_id=%s method=%s path=%s status=%s duration_ms=%s",
                scope_fields,
                request_id,
                request.method,
                request.url.path,
                response.status_code,
                round((perf_counter() - started_at) * 1000),
            )
            return response
        finally:
            logger.debug("Request preparation exited scope=system request_id=%s", request_id)

    app.include_router(health_router, prefix="/api/v1")
    app.include_router(auth_router, prefix="/api/v1/auth")
    app.include_router(drive_router, prefix="/api/v1/drive")
    app.include_router(notes_router, prefix="/api/v1/notes")
    app.include_router(organization_router, prefix="/api/v1")
    app.include_router(assistant_router, prefix="/api/v1/assistant")
    app.include_router(mcp_connections_router, prefix="/api/v1/mcp")
    app.include_router(mcp_review_router, prefix="/api/v1/mcp")
    app.include_router(internal_logs_router, prefix="/api/v1/internal")
    app.include_router(docker_operations_router, prefix="/api/v1/internal")
    if mcp_server is not None:
        # FastMCP's mounted metadata only knows about required_scopes. Publish
        # the complete scope set supported by tools from the hosting FastAPI app.
        app.router.routes.extend(
            create_protected_resource_routes(
                resource_url=AnyHttpUrl(settings.mcp_canonical_url),
                authorization_servers=[AnyHttpUrl(settings.mcp_auth0_issuer)],
                scopes_supported=[settings.mcp_required_scope, "notes:propose"],
            )
        )
        app.mount("/", mcp_server.streamable_http_app())
    app.add_middleware(RequestCompletionCapture)
    return app


app = create_app()
