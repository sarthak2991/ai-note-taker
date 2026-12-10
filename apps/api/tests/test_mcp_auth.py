import json
import logging
from datetime import UTC, datetime, timedelta

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jwt.algorithms import RSAAlgorithm
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes import main as main_module
from ai_notes.core.config import Settings
from ai_notes.db.models import Base, User, Workspace, WorkspaceMember
from ai_notes.mcp.server import McpTokenVerifier, create_mcp_server
from ai_notes.services.mcp_auth import (
    Auth0JwksVerifier,
    McpAuthenticationError,
    McpPrincipalService,
)

MCP_CLAIM_NAMESPACE = "https://ai-notes.example.com/mcp"


@pytest.fixture
async def db_session():
    engine = create_async_engine(
        "sqlite+aiosqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


async def _principal_owner(session: AsyncSession) -> tuple[User, Workspace]:
    user = User(google_subject="google-subject", email="owner@example.test")
    workspace = Workspace(name="Workspace")
    session.add_all([user, workspace])
    await session.flush()
    session.add(WorkspaceMember(user_id=user.id, workspace_id=workspace.id, role="owner"))
    await session.flush()
    return user, workspace


def _settings() -> Settings:
    return Settings(
        mcp_canonical_url="https://notes.example.test/mcp",
        mcp_auth0_issuer="https://tenant.example.test/",
        mcp_auth0_audience="https://notes.example.test/mcp",
        mcp_auth0_jwks_url="https://tenant.example.test/.well-known/jwks.json",
    )


@pytest.mark.anyio
async def test_auth0_claims_map_only_verified_matching_user_and_workspace(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _principal_owner(db_session)
    service = McpPrincipalService(settings=_settings())

    principal = await service.from_auth0_claims(
        db_session,
        {
            "sub": "auth0|subject",
            f"{MCP_CLAIM_NAMESPACE}/email": "OWNER@EXAMPLE.TEST",
            f"{MCP_CLAIM_NAMESPACE}/email_verified": True,
            "scope": "notes:read",
        },
    )

    assert principal.user.id == user.id
    assert principal.workspace.id == workspace.id
    with pytest.raises(McpAuthenticationError, match="mcp_verified_email_required"):
        await service.from_auth0_claims(
            db_session,
            {
                "sub": "auth0|subject",
                f"{MCP_CLAIM_NAMESPACE}/email": user.email,
                "scope": "notes:read",
            },
        )


@pytest.mark.anyio
async def test_personal_token_is_one_time_revealed_hash_only_and_revocable(
    db_session: AsyncSession,
) -> None:
    user, workspace = await _principal_owner(db_session)
    service = McpPrincipalService(settings=_settings())
    record, token = await service.issue_personal_token(
        db_session,
        user=user,
        workspace=workspace,
        label="Cursor",
        expires_in_days=1,
    )
    await db_session.commit()

    assert token not in record.token_hash
    assert token.startswith(f"{record.token_prefix}.")
    principal = await service.from_personal_token(db_session, token)
    assert principal.user.id == user.id
    record.revoked_at = datetime.now(UTC)
    with pytest.raises(McpAuthenticationError, match="mcp_personal_token_invalid"):
        await service.from_personal_token(db_session, token)


@pytest.mark.anyio
async def test_personal_token_rejects_expired_or_wrong_scope(db_session: AsyncSession) -> None:
    user, workspace = await _principal_owner(db_session)
    service = McpPrincipalService(settings=_settings())
    record, token = await service.issue_personal_token(
        db_session, user=user, workspace=workspace, label="Claude", expires_in_days=1
    )
    record.expires_at = datetime.now(UTC) - timedelta(seconds=1)
    with pytest.raises(McpAuthenticationError, match="mcp_personal_token_invalid"):
        await service.from_personal_token(db_session, token)
    record.expires_at = None
    record.scopes = "notes:propose"
    with pytest.raises(McpAuthenticationError, match="mcp_scope_missing"):
        await service.from_personal_token(db_session, token)


@pytest.mark.anyio
async def test_auth0_jwks_validation_rejects_wrong_audience_and_rotated_key() -> None:
    first = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    second = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    keys = []
    for key, key_id in ((first, "first"), (second, "second")):
        jwk = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
        jwk.update({"kid": key_id, "alg": "RS256", "use": "sig"})
        keys.append(jwk)
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"keys": keys}))
    )
    verifier = Auth0JwksVerifier(settings=_settings(), client=client)
    now = datetime.now(UTC)
    valid = jwt.encode(
        {
            "sub": "auth0|subject",
            f"{MCP_CLAIM_NAMESPACE}/email": "owner@example.test",
            f"{MCP_CLAIM_NAMESPACE}/email_verified": True,
            "scope": "notes:read",
            "iss": "https://tenant.example.test/",
            "aud": "https://notes.example.test/mcp",
            "exp": now + timedelta(minutes=5),
        },
        second,
        algorithm="RS256",
        headers={"kid": "second"},
    )
    assert (await verifier.verify(valid))["sub"] == "auth0|subject"
    wrong_audience = jwt.encode(
        {
            "sub": "auth0|subject",
            f"{MCP_CLAIM_NAMESPACE}/email": "owner@example.test",
            f"{MCP_CLAIM_NAMESPACE}/email_verified": True,
            "scope": "notes:read",
            "iss": "https://tenant.example.test/",
            "aud": "https://other.example.test/mcp",
            "exp": now + timedelta(minutes=5),
        },
        first,
        algorithm="RS256",
        headers={"kid": "first"},
    )
    with pytest.raises(McpAuthenticationError, match="mcp_token_invalid"):
        await verifier.verify(wrong_audience)
    await client.aclose()


@pytest.mark.anyio
async def test_auth0_jwks_validation_logs_redacted_missing_identity_claim_diagnostics(
    caplog: pytest.LogCaptureFixture,
) -> None:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(RSAAlgorithm.to_jwk(private_key.public_key()))
    jwk.update({"kid": "first", "alg": "RS256", "use": "sig"})
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"keys": [jwk]}))
    )
    verifier = Auth0JwksVerifier(settings=_settings(), client=client)
    token = jwt.encode(
        {
            "sub": "auth0|subject",
            "scope": "notes:read",
            "iss": "https://tenant.example.test/",
            "aud": "https://notes.example.test/mcp",
            "exp": datetime.now(UTC) + timedelta(minutes=5),
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "first"},
    )

    caplog.set_level(logging.INFO, logger="ai_notes.services.mcp_auth")
    with pytest.raises(McpAuthenticationError, match="mcp_verified_email_required"):
        await verifier.verify(token)

    assert "MCP claims inspected scope=system operation_id=mcp_claim_diagnostic" in caplog.text
    assert "has_email=False" in caplog.text
    assert "email_verified=False" in caplog.text
    assert "email_verified_type=NoneType" in caplog.text
    assert token not in caplog.text
    await client.aclose()


def test_mcp_server_publishes_protected_resource_and_challenges_without_token() -> None:
    app = FastAPI()
    server = create_mcp_server(_settings())
    assert server.settings.transport_security is not None
    assert server.settings.transport_security.allowed_hosts == [
        "notes.example.test",
        "notes.example.test:*",
    ]
    app.mount("/", server.streamable_http_app())

    with TestClient(app) as client:
        metadata = client.get("/.well-known/oauth-protected-resource/mcp")
        assert metadata.status_code == 200
        assert metadata.json()["resource"] == "https://notes.example.test/mcp"
        denied = client.post("/mcp", json={}, headers={"host": "notes.example.test"})
        assert denied.status_code == 401
        assert "resource_metadata" in denied.headers["www-authenticate"]


@pytest.mark.anyio
async def test_host_metadata_advertises_read_and_propose_scopes(monkeypatch) -> None:
    settings = _settings()
    settings.mcp_enabled = True
    monkeypatch.setattr(main_module, "settings", settings)
    app = main_module.create_app()
    server = create_mcp_server(settings)

    assert server.settings.auth is not None
    assert server.settings.auth.required_scopes == ["notes:read"]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://notes.example.test") as client:
        response = await client.get("/.well-known/oauth-protected-resource/mcp")

    assert response.status_code == 200
    metadata = response.json()
    assert metadata["resource"] == settings.mcp_canonical_url
    assert metadata["authorization_servers"] == [settings.mcp_auth0_issuer]
    assert metadata["scopes_supported"] == ["notes:read", "notes:propose"]


@pytest.mark.anyio
async def test_mcp_server_advertises_proposal_only_add_to_notes() -> None:
    server = create_mcp_server(_settings())
    tools = await server.list_tools()
    by_name = {tool.name: tool for tool in tools}

    assert set(by_name) == {
        "ask_knowledge", "add_to_notes", "review_add_to_notes", "confirm_add_to_notes",
    }
    descriptions = {
        name: (tool.description or "").casefold()
        for name, tool in by_name.items()
    }
    assert "authorized" in descriptions["ask_knowledge"]
    assert "evidence" in descriptions["ask_knowledge"]
    assert "verified citations" in descriptions["ask_knowledge"]
    assert "qa_hybrid for ordinary questions" in descriptions["ask_knowledge"]
    assert "topic_hybrid for a specific topic or section" in descriptions["ask_knowledge"]
    assert "broad_document for broad coverage" in descriptions["ask_knowledge"]
    assert "not eligible" in descriptions["ask_knowledge"]
    assert "exact content supplied" in descriptions["add_to_notes"]
    assert "host tool call" in descriptions["add_to_notes"]
    assert "non-writing" in descriptions["add_to_notes"]
    assert "does not" in descriptions["add_to_notes"]
    assert "drive write" in descriptions["add_to_notes"]
    assert "filters out" in descriptions["add_to_notes"]
    assert "ai_notes.ask_knowledge" in descriptions["add_to_notes"]
    assert "review" in descriptions["add_to_notes"]
    assert "confirmation token" in descriptions["add_to_notes"]
    assert "proposal_ready" in descriptions["add_to_notes"]
    assert "exact url" in descriptions["add_to_notes"]
    assert "use browser_url verbatim as the link target" in descriptions["add_to_notes"]
    assert "clickable review link" in descriptions["add_to_notes"]
    assert "choose one destination method per call" in descriptions["add_to_notes"]
    assert "if the user's instruction names a note to update" in descriptions["add_to_notes"]
    assert "pass that instruction and omit target_note_ids" in descriptions["add_to_notes"]
    assert "only when the instruction has no named destination" in descriptions["add_to_notes"]
    assert "those ids apply to every supplied item" in descriptions["add_to_notes"]
    assert "combining target_note_ids with named destinations returns" in descriptions["add_to_notes"]
    assert "add_to_notes_destination_conflict" in descriptions["add_to_notes"]
    assert "never infer a destination from selected content" in descriptions["add_to_notes"]
    assert "proposal edit" in descriptions["review_add_to_notes"]
    assert "single-use" in descriptions["review_add_to_notes"]
    assert "confirmation token" in descriptions["review_add_to_notes"]
    assert "reviewed and selected approval ids" in descriptions["review_add_to_notes"]
    assert "does not execute proposals" in descriptions["review_add_to_notes"]
    assert "single-use token" in descriptions["confirm_add_to_notes"]
    assert "reviewed and selected stored approval ids" in descriptions["confirm_add_to_notes"]
    assert "selected proposals are applied" in descriptions["confirm_add_to_notes"]
    assert "reviewed unchecked proposals are rejected" in descriptions["confirm_add_to_notes"]
    annotations = by_name["add_to_notes"].annotations
    assert annotations is not None
    assert annotations.readOnlyHint is False
    assert annotations.destructiveHint is False
    assert by_name["add_to_notes"].meta == {
        "ui": {"resourceUri": "ui://ai-notes/add-to-notes-review.html"},
        "openai/outputTemplate": "ui://ai-notes/add-to-notes-review.html",
    }
    assert by_name["confirm_add_to_notes"].annotations is not None
    resources = await server.list_resources()
    assert [str(resource.uri) for resource in resources] == [
        "ui://ai-notes/add-to-notes-review.html"
    ]
    contents = list(await server.read_resource("ui://ai-notes/add-to-notes-review.html"))
    assert "window.openai.toolOutput" in contents[0].content
    assert "transcript" not in contents[0].content
    assert contents[0].mime_type == "text/html;profile=mcp-app"


@pytest.mark.anyio
async def test_mcp_token_verifier_logs_only_rejection_category(
    caplog: pytest.LogCaptureFixture,
) -> None:
    verifier = McpTokenVerifier(settings=_settings())

    assert await verifier.verify_token("not-a-real-bearer-token") is None

    assert "MCP token rejected scope=system operation_id=mcp_token_verification" in caplog.text
    assert "reason=mcp_token_invalid" in caplog.text
    assert "not-a-real-bearer-token" not in caplog.text
