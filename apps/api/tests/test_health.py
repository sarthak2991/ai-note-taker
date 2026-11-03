import httpx
import pytest

from ai_notes.api.routes import auth as auth_routes
from ai_notes.core.config import Settings
from ai_notes.main import app


@pytest.mark.anyio
async def test_health_returns_service_readiness() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/health", headers={"x-request-id": "test-request"})

    assert response.status_code == 200
    assert response.headers["x-request-id"] == "test-request"
    assert response.json() == {
        "status": "ok",
        "service": "AI Notes API",
        "environment": "development",
    }


@pytest.mark.anyio
async def test_health_generates_request_id_when_missing() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.headers["x-request-id"]


def test_workspace_feature_routes_are_registered() -> None:
    paths = set(app.openapi()["paths"])

    assert {
        "/api/v1/notes",
        "/api/v1/notes/{note_id}",
        "/api/v1/notes/files/upload",
        "/api/v1/notes/sync/manual",
        "/api/v1/folders",
        "/api/v1/topics",
        "/api/v1/tags",
        "/api/v1/rules",
        "/api/v1/workspace/ai-settings",
        "/api/v1/notes/{note_id}/links",
        "/api/v1/notes/{note_id}/rules/{operation}",
        "/api/v1/internal/logs",
        "/api/v1/internal/logs/filters",
    } <= paths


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
