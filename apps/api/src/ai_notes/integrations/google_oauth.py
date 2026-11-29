import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import httpx
from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import Request as GoogleRequest
from google.oauth2 import id_token

TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
REVOCATION_ENDPOINT = "https://oauth2.googleapis.com/revoke"


class GoogleOAuthError(RuntimeError):
    pass


def _json_object(response: httpx.Response, *, operation: str) -> dict[str, object]:
    try:
        payload = response.json()
    except (ValueError, TypeError) as error:
        raise GoogleOAuthError(f"Google returned malformed {operation} data.") from error
    if not isinstance(payload, dict):
        raise GoogleOAuthError(f"Google returned malformed {operation} data.")
    return payload


@dataclass(frozen=True)
class GoogleTokens:
    access_token: str
    refresh_token: str | None
    expires_at: datetime
    scopes: frozenset[str]
    id_token: str | None = None


@dataclass(frozen=True)
class GoogleIdentity:
    subject: str
    email: str
    display_name: str | None


class GoogleOAuthGateway:
    async def exchange_code(
        self,
        *,
        authorization_code: str,
        code_verifier: str,
        redirect_uri: str,
        client_id: str,
        client_secret: str | None = None,
    ) -> GoogleTokens:
        token_request = {
            "code": authorization_code,
            "client_id": client_id,
            "code_verifier": code_verifier,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        }
        if client_secret:
            token_request["client_secret"] = client_secret
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                response = await client.post(TOKEN_ENDPOINT, data=token_request)
        except httpx.HTTPError as error:
            raise GoogleOAuthError("Google token service is unavailable.") from error
        if response.status_code != 200:
            raise GoogleOAuthError("Google rejected the authorization code exchange.")
        return self._parse_tokens(_json_object(response, operation="token"))

    async def refresh(
        self, *, refresh_token: str, client_id: str, client_secret: str | None = None
    ) -> GoogleTokens:
        token_request = {
            "client_id": client_id,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }
        if client_secret:
            token_request["client_secret"] = client_secret
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                response = await client.post(TOKEN_ENDPOINT, data=token_request)
        except httpx.HTTPError as error:
            raise GoogleOAuthError("Google token service is unavailable.") from error
        if response.status_code != 200:
            raise GoogleOAuthError("Google rejected the refresh token.")
        tokens = self._parse_tokens(_json_object(response, operation="refresh token"))
        return GoogleTokens(
            access_token=tokens.access_token,
            refresh_token=refresh_token,
            expires_at=tokens.expires_at,
            scopes=tokens.scopes,
            id_token=tokens.id_token,
        )

    async def verify_identity(self, raw_id_token: str, audience: str) -> GoogleIdentity:
        try:
            claims = await asyncio.to_thread(
                id_token.verify_oauth2_token,
                raw_id_token,
                GoogleRequest(),
                audience,
            )
        except (GoogleAuthError, ValueError) as error:
            raise GoogleOAuthError("Google identity token validation failed.") from error

        if not claims.get("email_verified"):
            raise GoogleOAuthError("Google account email is not verified.")
        subject = claims.get("sub")
        email = claims.get("email")
        if not subject or not email:
            raise GoogleOAuthError("Google identity token is missing required claims.")
        return GoogleIdentity(
            subject=str(subject),
            email=str(email).strip().lower(),
            display_name=str(claims["name"]) if claims.get("name") else None,
        )

    async def revoke(self, token: str) -> None:
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.post(REVOCATION_ENDPOINT, params={"token": token})
        except httpx.HTTPError as error:
            raise GoogleOAuthError("Google revocation service is unavailable.") from error
        if response.status_code not in {200, 400}:
            raise GoogleOAuthError("Google token revocation failed.")

    @staticmethod
    def _parse_tokens(payload: dict[str, object]) -> GoogleTokens:
        access_token = payload.get("access_token")
        if not isinstance(access_token, str) or not access_token:
            raise GoogleOAuthError("Google token response is missing an access token.")
        expires_in = payload.get("expires_in", 3600)
        if not isinstance(expires_in, (int, float)):
            raise GoogleOAuthError("Google token response has an invalid expiry.")
        raw_scopes = payload.get("scope", "")
        scopes = frozenset(str(raw_scopes).split())
        refresh_token = payload.get("refresh_token")
        raw_id_token = payload.get("id_token")
        return GoogleTokens(
            access_token=access_token,
            refresh_token=refresh_token if isinstance(refresh_token, str) else None,
            expires_at=datetime.now(UTC) + timedelta(seconds=float(expires_in)),
            scopes=scopes,
            id_token=raw_id_token if isinstance(raw_id_token, str) else None,
        )
