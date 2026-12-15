from types import SimpleNamespace

import httpx
import pytest

from ai_notes.api.dependencies import AuthContext, get_ai_credential_service, get_auth_context, get_session
from ai_notes.api.routes import notes as notes_routes
from ai_notes.main import create_app


class FakeCredentials:
    async def llama_parse_key(self, session, *, user):
        return "test-llamaparse-key"


def _app_with_dependencies() -> object:
    application = create_app()
    application.dependency_overrides[get_session] = lambda: None
    application.dependency_overrides[get_auth_context] = lambda: AuthContext(
        user=SimpleNamespace(
            id="user-1",
            email=" PERSON@EXAMPLE.COM ",
            ai_preferences=None,
        ),
        workspace=SimpleNamespace(id="household-1"),
    )
    application.dependency_overrides[get_ai_credential_service] = FakeCredentials
    return application


@pytest.mark.anyio
async def test_extract_preview_returns_markdown_without_creating_a_drive_record() -> None:
    application = _app_with_dependencies()
    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/notes/files/extract-preview",
            content=b"# Draft title\n\nDraft body",
            headers={
                "content-type": "text/markdown; charset=utf-8",
                "x-file-name": "folder/draft.md",
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "name": "draft.md",
        "mime_type": "text/markdown",
        "content": "# Draft title\n\nDraft body",
    }
    assert application.dependency_overrides.get(get_ai_credential_service) is FakeCredentials


@pytest.mark.anyio
async def test_extract_preview_rejects_unsupported_file_types() -> None:
    application = _app_with_dependencies()
    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/notes/files/extract-preview",
            content=b"image bytes",
            headers={"content-type": "image/png", "x-file-name": "image.png"},
        )

    assert response.status_code == 400


@pytest.mark.anyio
async def test_extract_preview_rejects_pdf() -> None:
    application = _app_with_dependencies()
    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/notes/files/extract-preview",
            content=b"pdf bytes",
            headers={"content-type": "application/pdf", "x-file-name": "draft.pdf"},
        )
    assert response.status_code == 400
