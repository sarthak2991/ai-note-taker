"""Public HTTP error responses without diagnostic exception details."""

import logging
from uuid import uuid4

from fastapi import Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

logger = logging.getLogger(__name__)


_PUBLIC_ERRORS: dict[int, tuple[str, str]] = {
    status.HTTP_400_BAD_REQUEST: ("invalid_request", "We could not complete that request."),
    status.HTTP_401_UNAUTHORIZED: ("sign_in_required", "Please sign in and try again."),
    status.HTTP_403_FORBIDDEN: ("access_denied", "You do not have access to this action."),
    status.HTTP_404_NOT_FOUND: ("not_found", "The requested item is unavailable."),
    status.HTTP_405_METHOD_NOT_ALLOWED: ("method_not_allowed", "This action is unavailable."),
    status.HTTP_409_CONFLICT: ("conflict", "This item changed. Refresh and try again."),
    status.HTTP_413_CONTENT_TOO_LARGE: (
        "payload_too_large",
        "The uploaded file is too large.",
    ),
    status.HTTP_422_UNPROCESSABLE_CONTENT: (
        "validation_failed",
        "Check the request and try again.",
    ),
    status.HTTP_429_TOO_MANY_REQUESTS: ("rate_limited", "Please wait a moment and try again."),
    status.HTTP_502_BAD_GATEWAY: (
        "upstream_unavailable",
        "A connected service is unavailable. Try again shortly.",
    ),
    status.HTTP_503_SERVICE_UNAVAILABLE: (
        "service_unavailable",
        "This service is temporarily unavailable.",
    ),
}
_UNEXPECTED_ERROR = ("internal_error", "Something went wrong. Please try again shortly.")
_SAFE_CUSTOM_ERRORS: dict[str, tuple[str, str]] = {
    "no_matching_evidence": (
        "no_matching_evidence",
        "No matching indexed evidence was found. Re-index the source or select different sources.",
    ),
    "no_workspace_evidence": (
        "no_workspace_evidence",
        "No indexed workspace evidence was found. Index a note or select a source first.",
    ),
    "source_indexing": (
        "source_indexing",
        "The selected source is still indexing. Wait for indexing to finish, then try again.",
    ),
    "assistant_context_too_large": (
        "assistant_context_too_large",
        "The selected evidence is too large for this request. Select fewer sources or narrow the request.",
    ),
    "provider_capacity": (
        "provider_capacity",
        "The configured AI providers cannot fit this request. Select fewer sources or try again with a shorter request.",
    ),
    "unsupported_action": (
        "unsupported_action",
        "That assistant action is not supported. Choose a supported action and try again.",
    ),
    "missing_supporting_citations": (
        "missing_supporting_citations",
        "The note was not changed because this update could not be verified. Retry the update.",
    ),
}


def _request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or request.headers.get("x-request-id") or str(
        uuid4()
    )


def _exception_origin(error: Exception) -> str:
    """Identify the last frame that raised a handled HTTP error."""
    from pathlib import Path

    trace = error.__traceback__
    if trace is None:
        return "unknown"
    while trace.tb_next is not None:
        trace = trace.tb_next
    return f"{Path(trace.tb_frame.f_code.co_filename).name}:{trace.tb_lineno}"


def _scope_fields(request: Request) -> str:
    household_id = getattr(request.state, "household_id", None)
    actor_email = getattr(request.state, "actor_email", None)
    if household_id and actor_email:
        return f"household_id={household_id} actor_email={actor_email}"
    return "scope=system"


def _response(request: Request, status_code: int, code: str, message: str) -> JSONResponse:
    request_id = _request_id(request)
    request.state.public_error_code = code
    request.state.public_error_message = message
    return JSONResponse(
        status_code=status_code,
        content={"code": code, "message": message, "request_id": request_id},
        headers={"x-request-id": request_id},
    )


async def public_http_exception_handler(request: Request, error: HTTPException) -> JSONResponse:
    code, message = _PUBLIC_ERRORS.get(error.status_code, _UNEXPECTED_ERROR)
    if isinstance(error.detail, dict):
        custom_code = error.detail.get("code")
        if isinstance(custom_code, str) and custom_code in _SAFE_CUSTOM_ERRORS:
            code, message = _SAFE_CUSTOM_ERRORS[custom_code]
    logger.warning(
        "Request rejected safely %s request_id=%s status=%s code=%s exception_origin=%s",
        _scope_fields(request),
        _request_id(request),
        error.status_code,
        code,
        _exception_origin(error),
    )
    return _response(request, error.status_code, code, message)


async def public_validation_exception_handler(
    request: Request, _: RequestValidationError
) -> JSONResponse:
    code, message = _PUBLIC_ERRORS[status.HTTP_422_UNPROCESSABLE_CONTENT]
    logger.warning(
        "Request validation failed %s request_id=%s code=%s",
        _scope_fields(request),
        _request_id(request),
        code,
    )
    return _response(request, status.HTTP_422_UNPROCESSABLE_CONTENT, code, message)


async def public_unhandled_exception_handler(request: Request, error: Exception) -> JSONResponse:
    request_id = _request_id(request)
    logger.exception(
        "Unhandled request failed %s request_id=%s", _scope_fields(request), request_id, exc_info=error
    )
    code, message = _UNEXPECTED_ERROR
    return _response(request, status.HTTP_500_INTERNAL_SERVER_ERROR, code, message)
