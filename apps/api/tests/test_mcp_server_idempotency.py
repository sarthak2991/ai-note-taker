from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet
from mcp.server.auth.provider import AccessToken

from ai_notes.core.config import Settings
from ai_notes.mcp import server as mcp_server
from ai_notes.mcp.server import AddToNotesContentItem
from ai_notes.services.assistant import AssistantIndexingError


def test_add_to_notes_content_item_accepts_more_than_twenty_thousand_characters() -> None:
    item = AddToNotesContentItem(
        source_label="long conversation",
        content="x" * 20_001,
        role="user",
        origin="host_conversation",
    )

    assert len(item.content) == 20_001


@pytest.mark.anyio
async def test_add_to_notes_uses_fresh_idempotency_key_for_same_request_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys: list[str] = []
    user = SimpleNamespace(id="user-1", email="owner@example.test")
    workspace = SimpleNamespace(id="workspace-1")
    principal = SimpleNamespace(user=user, workspace=workspace)
    async def commit():
        return None

    db_session = SimpleNamespace(commit=commit, scalars=_empty_scalars)

    @asynccontextmanager
    async def session_factory():
        yield db_session

    class PrincipalService:
        def __init__(self, *, settings):
            pass

        async def from_auth0_claims(self, session, claims):
            return principal

    class AnswerMarkers:
        async def filter_selected_content(self, session, **kwargs):
            return kwargs["selected_content"], 0

    class AddSessions:
        def __init__(self, *, cipher):
            pass

        async def create(self, session, *, idempotency_key, **kwargs):
            keys.append(idempotency_key)
            return SimpleNamespace(
                reused=True,
                session=SimpleNamespace(id=f"session-{len(keys)}"),
                browser_state="opaque-capability",
            )

    def authorized():
        return AccessToken(
            token="access-token",
            client_id="test-client",
            scopes=["notes:propose"],
            claims={"sub": "auth0|owner"},
        )

    monkeypatch.setattr(mcp_server, "get_access_token", authorized)
    monkeypatch.setattr(mcp_server, "session_factory", session_factory)
    monkeypatch.setattr(mcp_server, "McpPrincipalService", PrincipalService)
    monkeypatch.setattr(mcp_server, "McpKnowledgeAnswerMarkerService", AnswerMarkers)
    monkeypatch.setattr(mcp_server, "McpAddSessionService", AddSessions)

    server = mcp_server.create_mcp_server(
        Settings(
            mcp_canonical_url="https://notes.example.test/mcp/",
            mcp_auth0_issuer="https://tenant.example.test/",
            mcp_auth0_audience="https://notes.example.test/mcp",
            mcp_auth0_jwks_url="https://tenant.example.test/.well-known/jwks.json",
            token_encryption_key=Fernet.generate_key().decode(),
        )
    )
    handler = server._tool_manager.get_tool("add_to_notes").fn
    content = [
        AddToNotesContentItem(
            source_label="conversation",
            content="Remember the project deadline is Friday.",
            role="user",
            origin="host_conversation",
        )
    ]
    context = SimpleNamespace(request_id="same-mcp-request")

    first = await handler(selected_content=content, ctx=context)
    second = await handler(selected_content=content, ctx=context)

    assert first["status"] == second["status"] == "proposal_ready"
    assert first["request_id"] == second["request_id"] == "same-mcp-request"
    expected_review_url = "https://notes.example.test/api/v1/mcp/reviews/opaque-capability/page"
    assert first["browser_url"] == expected_review_url
    assert first["review"]["browser_url"] == expected_review_url
    assert len(keys) == 2
    assert keys[0] != keys[1]


@pytest.mark.anyio
async def test_add_to_notes_returns_nonapproval_source_indexing_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user = SimpleNamespace(id="user-1", email="owner@example.test")
    workspace = SimpleNamespace(id="workspace-1")
    principal = SimpleNamespace(user=user, workspace=workspace)

    async def commit():
        return None

    db_session = SimpleNamespace(commit=commit, scalars=_empty_scalars)

    @asynccontextmanager
    async def session_factory():
        yield db_session

    class PrincipalService:
        def __init__(self, *, settings):
            pass

        async def from_auth0_claims(self, session, claims):
            return principal

    class AnswerMarkers:
        async def filter_selected_content(self, session, **kwargs):
            return kwargs["selected_content"], 0

    class AddSessions:
        def __init__(self, *, cipher):
            pass

        async def create(self, session, **kwargs):
            return SimpleNamespace(
                reused=False,
                session=SimpleNamespace(id="session-1"),
                browser_state="opaque-capability",
            )

    class AddService:
        def __init__(self, *, sessions, assistant):
            pass

        async def propose(self, *_args, **_kwargs):
            raise AssistantIndexingError("Plan.md is being refreshed. Wait and retry this request.")

    def authorized():
        return AccessToken(
            token="access-token", client_id="test-client", scopes=["notes:propose"],
            claims={"sub": "auth0|owner"},
        )

    monkeypatch.setattr(mcp_server, "get_access_token", authorized)
    monkeypatch.setattr(mcp_server, "session_factory", session_factory)
    monkeypatch.setattr(mcp_server, "McpPrincipalService", PrincipalService)
    monkeypatch.setattr(mcp_server, "McpKnowledgeAnswerMarkerService", AnswerMarkers)
    monkeypatch.setattr(mcp_server, "McpAddSessionService", AddSessions)
    monkeypatch.setattr(mcp_server, "AddToNotesService", AddService)
    monkeypatch.setattr(mcp_server, "get_assistant_service", lambda: object())

    server = mcp_server.create_mcp_server(
        Settings(
            mcp_canonical_url="https://notes.example.test/mcp/",
            mcp_auth0_issuer="https://tenant.example.test/",
            mcp_auth0_audience="https://notes.example.test/mcp",
            mcp_auth0_jwks_url="https://tenant.example.test/.well-known/jwks.json",
            token_encryption_key=Fernet.generate_key().decode(),
        )
    )
    handler = server._tool_manager.get_tool("add_to_notes").fn
    result = await handler(
        selected_content=[AddToNotesContentItem(
            source_label="conversation", content="Use PostgreSQL.", role="user", origin="host_conversation",
        )],
        ctx=SimpleNamespace(request_id="req-indexing"),
    )

    assert result == {
        "status": "source_indexing",
        "origin": "ai_notes.add_to_notes",
        "error": "Plan.md is being refreshed. Wait and retry this request.",
        "approval_required": False,
        "request_id": "req-indexing",
    }
    assert "browser_url" not in result
    assert "proposals" not in result


async def _empty_scalars(_statement):
    return []
