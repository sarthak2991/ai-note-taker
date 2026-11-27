"""Read-only MCP adapter mounted only after explicit configuration."""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlsplit

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import Context, FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations

from ai_notes.api.dependencies import get_assistant_service
from ai_notes.core.config import Settings
from ai_notes.db.session import session_factory
from ai_notes.services.mcp_auth import (
    Auth0JwksVerifier,
    McpAuthenticationError,
    McpPrincipalService,
)
from ai_notes.services.mcp_knowledge import McpKnowledgeService
from ai_notes.services.retrieval_strategy import RetrievalStrategy

logger = logging.getLogger(__name__)


class McpTokenVerifier:
    def __init__(self, *, settings: Settings) -> None:
        self._settings = settings
        self._auth0 = Auth0JwksVerifier(settings=settings)
        self._principals = McpPrincipalService(settings=settings)

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            if token.count(".") == 1:
                async with session_factory() as session:
                    principal = await self._principals.from_personal_token(session, token)
                    await session.commit()
                return AccessToken(
                    token=token,
                    client_id="personal-access-token",
                    scopes=list(principal.scopes),
                    subject=principal.subject,
                    resource=self._settings.mcp_canonical_url,
                    claims={"auth_type": "personal", "user_id": principal.user.id},
                )
            claims = await self._auth0.verify(token)
            return AccessToken(
                token=token,
                client_id=str(claims.get("azp", "auth0-client")),
                scopes=list(str(claims.get("scope", "")).split()),
                expires_at=int(claims["exp"]),
                subject=str(claims["sub"]),
                resource=self._settings.mcp_auth0_audience,
                claims=claims,
            )
        except McpAuthenticationError as error:
            logger.warning(
                "MCP token rejected scope=system operation_id=mcp_token_verification reason=%s",
                error,
            )
            return None


def create_mcp_server(settings: Settings) -> FastMCP:
    if not settings.mcp_is_configured:
        raise ValueError("mcp_configuration_required")
    canonical_url = urlsplit(settings.mcp_canonical_url or "")
    if not canonical_url.hostname:
        raise ValueError("mcp_canonical_url_host_required")
    canonical_host = canonical_url.netloc
    allowed_hosts = [canonical_host]
    if canonical_url.port is None:
        allowed_hosts.append(f"{canonical_host}:*")
    allowed_origins = [f"{canonical_url.scheme}://{canonical_host}"]
    allowed_origins.extend(settings.mcp_allowed_host_origins)
    server = FastMCP(
        "AI Notes MCP",
        instructions="Answer from the authenticated user's AI Notes evidence only.",
        token_verifier=McpTokenVerifier(settings=settings),
        auth=AuthSettings(
            issuer_url=settings.mcp_auth0_issuer,
            resource_server_url=settings.mcp_canonical_url,
            required_scopes=[settings.mcp_required_scope],
            validate_token_resource=True,
        ),
        streamable_http_path="/mcp",
        stateless_http=True,
        transport_security=TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=allowed_hosts,
            allowed_origins=allowed_origins,
        ),
    )

    @server.tool(
        description=(
            "Answer a question using only authorized AI Notes evidence and verified citations."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    async def ask_knowledge(
        question: str,
        note_ids: list[str] | None = None,
        attachment_ids: list[str] | None = None,
        retrieval_strategy: RetrievalStrategy = RetrievalStrategy.QA_HYBRID,
        ctx: Context | None = None,
    ) -> dict[str, Any]:
        if not question.strip() or len(question) > 8_000:
            return {"status": "invalid_request", "origin": "ai_notes.ask_knowledge"}
        access_token = get_access_token()
        if access_token is None:
            return {"status": "authentication_required", "origin": "ai_notes.ask_knowledge"}
        async with session_factory() as session:
            principals = McpPrincipalService(settings=settings)
            if access_token.claims and access_token.claims.get("auth_type") == "personal":
                principal = await principals.from_personal_token(session, access_token.token)
            else:
                principal = await principals.from_auth0_claims(session, access_token.claims or {})
            answer = await McpKnowledgeService(assistant=get_assistant_service()).answer(
                session,
                user=principal.user,
                workspace=principal.workspace,
                question=question,
                note_ids=note_ids,
                attachment_ids=attachment_ids,
                retrieval_strategy=retrieval_strategy,
            )
        return {
            "status": answer.status,
            "origin": answer.origin,
            "answer_id": answer.answer_id,
            "answer": answer.answer,
            "retrieval_strategy": answer.retrieval_strategy,
            "citations": [citation.__dict__ for citation in answer.citations],
            "request_id": ctx.request_id if ctx else None,
        }

    return server
