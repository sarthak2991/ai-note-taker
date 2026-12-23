import httpx
import pytest
from fastapi import HTTPException

from ai_notes.api import dependencies
from ai_notes.api.routes import auth as auth_routes
from ai_notes.api.routes import health as health_routes
from ai_notes.core.config import Settings
from ai_notes.main import app, create_app


def test_missing_credential_key_is_a_service_error(monkeypatch: pytest.MonkeyPatch) -> None:
    dependencies.get_ai_credential_service.cache_clear()
    monkeypatch.setattr(dependencies, "get_settings", lambda: Settings(token_encryption_key=None))
    try:
        with pytest.raises(HTTPException) as raised:
            dependencies.get_ai_credential_service()
        assert raised.value.status_code == 503
    finally:
        dependencies.get_ai_credential_service.cache_clear()


@pytest.mark.anyio
async def test_health_returns_service_readiness() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/health", headers={"x-request-id": "test-request"})

    assert response.status_code == 200
    assert response.headers["x-request-id"]
    assert response.headers["x-request-id"] != "test-request"
    assert response.json() == {
        "status": "ok",
        "service": "AI Notes API",
        "environment": "development",
        "mcp_url": None,
    }


@pytest.mark.anyio
async def test_health_exposes_only_the_enabled_canonical_mcp_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        mcp_enabled=True,
        mcp_canonical_url="https://notes.example.test/mcp/",
        mcp_auth0_issuer="https://auth.example.test/",
        mcp_auth0_audience="notes-api",
        mcp_auth0_jwks_url="https://auth.example.test/.well-known/jwks.json",
        mcp_auth0_domain="auth-secret.example.test",
    )
    monkeypatch.setattr(health_routes, "get_settings", lambda: settings)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "AI Notes API",
        "environment": "development",
        "mcp_url": "https://notes.example.test/mcp/",
    }
    assert "auth-secret.example.test" not in response.text
    assert "notes-api" not in response.text


@pytest.mark.anyio
async def test_health_hides_canonical_mcp_url_when_mcp_is_incomplete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        mcp_enabled=True,
        mcp_canonical_url="https://notes.example.test/mcp",
        mcp_auth0_issuer="https://auth.example.test/",
        mcp_auth0_audience="notes-api",
        mcp_auth0_jwks_url=None,
    )
    monkeypatch.setattr(health_routes, "get_settings", lambda: settings)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["mcp_url"] is None


@pytest.mark.anyio
async def test_health_generates_request_id_when_missing() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.headers["x-request-id"]


@pytest.mark.anyio
async def test_validation_errors_use_the_safe_public_error_contract() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/auth/google/config?platform=desktop")

    assert response.status_code == 422
    assert response.json() == {
        "code": "validation_failed",
        "message": "Check the request and try again.",
        "request_id": response.headers["x-request-id"],
    }


@pytest.mark.anyio
async def test_http_errors_do_not_expose_their_detail() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/auth/google/config?platform=web")

    assert response.status_code == 503
    assert response.json()["code"] == "service_unavailable"
    assert response.json()["message"] == "This service is temporarily unavailable."
    assert "Google OAuth" not in response.text


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("method", "path", "expected_status", "expected_code", "expected_message"),
    [
        ("GET", "/api/v1/unknown-route", 404, "not_found", "The requested item is unavailable."),
        ("POST", "/api/v1/auth/me", 405, "method_not_allowed", "This action is unavailable."),
    ],
)
async def test_router_errors_use_safe_public_contract(
    method: str, path: str, expected_status: int, expected_code: str, expected_message: str
) -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.request(method, path)

    assert response.status_code == expected_status
    assert response.json() == {
        "code": expected_code,
        "message": expected_message,
        "request_id": response.headers["x-request-id"],
    }


@pytest.mark.anyio
async def test_unhandled_errors_use_the_safe_public_error_contract() -> None:
    isolated_app = create_app()

    @isolated_app.get("/test-unhandled-error")
    async def raise_unhandled_error() -> None:
        raise RuntimeError("configured provider unavailable")

    transport = httpx.ASGITransport(app=isolated_app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/test-unhandled-error")

    assert response.status_code == 500
    assert response.json()["code"] == "internal_error"
    assert response.json()["message"] == "Something went wrong. Please try again shortly."
    assert "AI_NOTES" not in response.text
    assert response.headers["x-request-id"] == response.json()["request_id"]


def test_workspace_feature_routes_are_registered() -> None:
    paths = app.openapi()["paths"]

    assert {
        "/api/v1/notes",
        "/api/v1/notes/{note_id}",
        "/api/v1/notes/files/upload",
        "/api/v1/notes/sync/manual",
        "/api/v1/folders",
        "/api/v1/workspace/ai-settings",
        "/api/v1/notes/{note_id}/links",
        "/api/v1/internal/logs",
        "/api/v1/internal/logs/filters",
        "/api/v1/internal/ingestion/documents",
        "/api/v1/internal/ingestion/jobs/{job_id}",
    } <= set(paths)
    assert "get" in paths["/api/v1/notes/{note_id}"]
    assert "post" not in paths["/api/v1/folders"]
    if "/api/v1/folders/{folder_id}" in paths:
        assert "patch" not in paths["/api/v1/folders/{folder_id}"]
    assert "/api/v1/notes/{note_id}/revisions" not in paths
    assert "/api/v1/notes/{note_id}/restore" not in paths


@pytest.mark.anyio
async def test_google_oauth_public_config_comes_from_api_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        google_oauth_clients={
            "ios": {
                "client_id": "ios-client.apps.googleusercontent.com",
                "redirect_uri": "ai-notes://oauth/google",
            }
        },
    )
    monkeypatch.setattr(auth_routes, "get_settings", lambda: settings)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/auth/google/config?platform=ios")
        missing = await client.get("/api/v1/auth/google/config?platform=web")

    assert response.status_code == 200
    assert response.json() == {
        "client_id": "ios-client.apps.googleusercontent.com",
        "redirect_uri": "ai-notes://oauth/google",
    }
    assert missing.status_code == 503
