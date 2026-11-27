"""Auth0 JWT and hash-only personal-token validation for MCP."""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import jwt
from jwt.algorithms import RSAAlgorithm
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.core.config import Settings
from ai_notes.db.models import McpPersonalAccessToken, User, Workspace, WorkspaceMember

logger = logging.getLogger(__name__)


class McpAuthenticationError(ValueError):
    pass


@dataclass(frozen=True)
class McpPrincipal:
    user: User
    workspace: Workspace
    scopes: tuple[str, ...]
    subject: str


class Auth0JwksVerifier:
    def __init__(self, *, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._client = client
        self._keys: dict[str, dict[str, Any]] = {}

    async def verify(self, token: str) -> dict[str, Any]:
        if not self._settings.mcp_is_configured:
            raise McpAuthenticationError("mcp_auth_not_configured")
        try:
            header = jwt.get_unverified_header(token)
            key_id = header.get("kid")
            if not isinstance(key_id, str) or header.get("alg") != "RS256":
                raise McpAuthenticationError("mcp_token_header_invalid")
            key = await self._key(key_id)
            claims = jwt.decode(
                token,
                RSAAlgorithm.from_jwk(key),
                algorithms=["RS256"],
                audience=self._settings.mcp_auth0_audience,
                issuer=self._settings.mcp_auth0_issuer,
                options={"require": ["exp", "iss", "aud", "sub"]},
            )
        except (jwt.PyJWTError, ValueError, TypeError) as error:
            raise McpAuthenticationError("mcp_token_invalid") from error
        scopes = _scopes(claims)
        if self._settings.mcp_required_scope not in scopes:
            raise McpAuthenticationError("mcp_scope_missing")
        email, email_verified = _mcp_identity_claims(claims, self._settings)
        if email_verified is not True or not isinstance(email, str):
            logger.info(
                "MCP claims inspected scope=system operation_id=mcp_claim_diagnostic "
                "has_email=%s email_verified=%s email_verified_type=%s",
                isinstance(email, str),
                email_verified is True,
                type(email_verified).__name__,
            )
            raise McpAuthenticationError("mcp_verified_email_required")
        return claims

    async def _key(self, key_id: str) -> dict[str, Any]:
        if key_id not in self._keys:
            client = self._client or httpx.AsyncClient(timeout=5.0)
            try:
                response = await client.get(str(self._settings.mcp_auth0_jwks_url))
                response.raise_for_status()
                payload = response.json()
            except (httpx.HTTPError, ValueError) as error:
                raise McpAuthenticationError("mcp_jwks_unavailable") from error
            finally:
                if self._client is None:
                    await client.aclose()
            self._keys = {
                value["kid"]: value
                for value in payload.get("keys", [])
                if isinstance(value, dict) and isinstance(value.get("kid"), str)
            }
        key = self._keys.get(key_id)
        if key is None:
            raise McpAuthenticationError("mcp_token_key_unknown")
        return key


class McpPrincipalService:
    def __init__(self, *, settings: Settings) -> None:
        self._settings = settings

    async def from_auth0_claims(
        self, session: AsyncSession, claims: dict[str, Any]
    ) -> McpPrincipal:
        email, email_verified = _mcp_identity_claims(claims, self._settings)
        if email_verified is not True or not isinstance(email, str):
            raise McpAuthenticationError("mcp_verified_email_required")
        normalized_email = email.strip().casefold()
        user = await session.scalar(select(User).where(User.email == normalized_email))
        if user is None:
            raise McpAuthenticationError("mcp_user_not_linked")
        return await self._principal_for_user(session, user, _scopes(claims), str(claims["sub"]))

    async def from_personal_token(self, session: AsyncSession, token: str) -> McpPrincipal:
        prefix, _, secret = token.partition(".")
        if not prefix or not secret:
            raise McpAuthenticationError("mcp_personal_token_invalid")
        record = await session.scalar(
            select(McpPersonalAccessToken).where(McpPersonalAccessToken.token_prefix == prefix)
        )
        if record is None or record.revoked_at is not None or (
            record.expires_at is not None and record.expires_at <= datetime.now(UTC)
        ):
            raise McpAuthenticationError("mcp_personal_token_invalid")
        if not hmac.compare_digest(record.token_hash, _digest(token)):
            raise McpAuthenticationError("mcp_personal_token_invalid")
        user = await session.get(User, record.requested_by_user_id)
        if user is None:
            raise McpAuthenticationError("mcp_personal_token_invalid")
        record.last_used_at = datetime.now(UTC)
        return await self._principal_for_user(session, user, tuple(record.scopes.split()), user.id)

    async def issue_personal_token(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        label: str,
        expires_in_days: int | None,
    ) -> tuple[McpPersonalAccessToken, str]:
        if not label.strip():
            raise McpAuthenticationError("mcp_personal_token_label_required")
        prefix = secrets.token_hex(6)
        token = f"{prefix}.{secrets.token_urlsafe(48)}"
        record = McpPersonalAccessToken(
            workspace_id=workspace.id,
            requested_by_user_id=user.id,
            label=label.strip(),
            token_prefix=prefix,
            token_hash=_digest(token),
            scopes=self._settings.mcp_required_scope,
            expires_at=(
                datetime.now(UTC) + timedelta(days=expires_in_days) if expires_in_days else None
            ),
        )
        session.add(record)
        await session.flush()
        return record, token

    async def _principal_for_user(
        self, session: AsyncSession, user: User, scopes: tuple[str, ...], subject: str
    ) -> McpPrincipal:
        if self._settings.mcp_required_scope not in scopes:
            raise McpAuthenticationError("mcp_scope_missing")
        workspace = await session.scalar(
            select(Workspace)
            .join(WorkspaceMember, WorkspaceMember.workspace_id == Workspace.id)
            .where(WorkspaceMember.user_id == user.id)
        )
        if workspace is None:
            raise McpAuthenticationError("mcp_workspace_not_found")
        return McpPrincipal(user=user, workspace=workspace, scopes=scopes, subject=subject)


def _scopes(claims: dict[str, Any]) -> tuple[str, ...]:
    scope = claims.get("scope", "")
    return tuple(value for value in scope.split() if value) if isinstance(scope, str) else ()


def _mcp_identity_claims(claims: dict[str, Any], settings: Settings) -> tuple[Any, Any]:
    """Read identity claims issued by the Auth0 MCP Post-Login Action."""
    namespace = settings.mcp_auth0_claim_namespace.rstrip("/")
    return claims.get(f"{namespace}/email"), claims.get(f"{namespace}/email_verified")


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()
