import httpx
import pytest

from ai_notes.integrations.google_drive import GoogleDriveError, GoogleDriveGateway


@pytest.mark.anyio
async def test_safe_drive_read_retries_transient_provider_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = [
        httpx.Response(503, request=httpx.Request("GET", "https://example.test/files")),
        httpx.Response(
            200,
            json={"files": []},
            request=httpx.Request("GET", "https://example.test/files"),
        ),
    ]
    calls = 0

    class FakeClient:
        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def request(self, *_: object, **__: object) -> httpx.Response:
            nonlocal calls
            calls += 1
            return responses.pop(0)

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(
        "ai_notes.integrations.google_drive.httpx.AsyncClient", lambda **_: FakeClient()
    )
    monkeypatch.setattr("ai_notes.integrations.google_drive.asyncio.sleep", no_sleep)

    items = await GoogleDriveGateway().list_children("token", "root")

    assert items == []
    assert calls == 2


@pytest.mark.anyio
async def test_drive_list_children_reads_all_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_params: list[dict[str, object]] = []
    responses = [
        {"files": [{"id": "first", "name": "First"}], "nextPageToken": "next"},
        {"files": [{"id": "second", "name": "Second"}]},
    ]

    async def fake_request(self, method, url, token, *, params):
        seen_params.append(params)
        return httpx.Response(
            200, json=responses.pop(0),
            request=httpx.Request("GET", "https://example.test/files"),
        )

    monkeypatch.setattr(GoogleDriveGateway, "_request", fake_request)
    items = await GoogleDriveGateway().list_children("token", "root")

    assert [item.id for item in items] == ["first", "second"]
    assert "pageToken" not in seen_params[0]
    assert seen_params[1]["pageToken"] == "next"


@pytest.mark.anyio
async def test_drive_malformed_json_is_typed_as_gateway_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeClient:
        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def request(self, *_: object, **__: object) -> httpx.Response:
            return httpx.Response(
                200,
                content=b"not-json",
                request=httpx.Request("GET", "https://example.test/files"),
            )

    monkeypatch.setattr(
        "ai_notes.integrations.google_drive.httpx.AsyncClient", lambda **_: FakeClient()
    )

    with pytest.raises(GoogleDriveError, match="malformed file list"):
        await GoogleDriveGateway().list_children("token", "root")
@pytest.mark.anyio
async def test_drive_malformed_list_member_is_not_silently_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeClient:
        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def request(self, *_: object, **__: object) -> httpx.Response:
            return httpx.Response(
                200,
                json={"files": [{"id": "good", "name": "Good"}, "malformed"]},
                request=httpx.Request("GET", "https://example.test/files"),
            )

    monkeypatch.setattr(
        "ai_notes.integrations.google_drive.httpx.AsyncClient", lambda **_: FakeClient()
    )

    with pytest.raises(GoogleDriveError, match="malformed file list"):
        await GoogleDriveGateway().list_children("token", "root")
