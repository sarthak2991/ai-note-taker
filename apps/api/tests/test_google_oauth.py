import httpx
import pytest

from ai_notes.integrations.google_oauth import GoogleOAuthError, GoogleOAuthGateway


@pytest.mark.anyio
async def test_oauth_malformed_json_is_typed_as_gateway_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeClient:
        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def post(self, *_: object, **__: object) -> httpx.Response:
            return httpx.Response(
                200,
                content=b"not-json",
                request=httpx.Request("POST", "https://example.test/token"),
            )

    monkeypatch.setattr(
        "ai_notes.integrations.google_oauth.httpx.AsyncClient", lambda **_: FakeClient()
    )

    with pytest.raises(GoogleOAuthError, match="malformed token"):
        await GoogleOAuthGateway().exchange_code(
            authorization_code="code",
            code_verifier="verifier",
            redirect_uri="https://example.test/callback",
            client_id="client",
        )
