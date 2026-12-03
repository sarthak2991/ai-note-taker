import httpx
import pytest

from ai_notes.integrations.google_drive import (
    DRIVE_FILES_ENDPOINT,
    GOOGLE_DOCUMENT_MIME_TYPE,
    GoogleDriveGateway,
    _markdown_for_google_docs,
    _markdown_from_google_docs,
)


class RecordingGoogleGateway(GoogleDriveGateway):
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, object]]] = []
        item = {
            "id": "doc-1",
            "name": "Plan",
            "mimeType": GOOGLE_DOCUMENT_MIME_TYPE,
            "parents": ["root"],
            "trashed": False,
            "modifiedTime": "2026-10-24T00:00:00Z",
            "headRevisionId": "revision-1",
        }
        self.responses = [
            item,
            {"body": {"content": [{"endIndex": 1}]}},
            {},
            item,
        ]

    async def _request(  # type: ignore[override]
        self, method: str, url: str, _: str, **kwargs: object
    ) -> httpx.Response:
        self.calls.append((method, url, kwargs))
        return httpx.Response(
            200,
            json=self.responses.pop(0),
            request=httpx.Request(method, url),
        )


class RevisionGoogleGateway(GoogleDriveGateway):
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict[str, object]]] = []
        self.responses = [
            {"revisions": [{"id": "revision-1", "modifiedTime": "2026-10-24T00:00:00Z"}]},
            {"exportLinks": {"text/markdown": "https://download.example/revision-1"}},
            b"# Earlier version\n",
        ]

    async def _request(  # type: ignore[override]
        self, method: str, url: str, _: str, **kwargs: object
    ) -> httpx.Response:
        self.calls.append((method, url, kwargs))
        payload = self.responses.pop(0)
        if isinstance(payload, bytes):
            return httpx.Response(200, content=payload, request=httpx.Request(method, url))
        return httpx.Response(200, json=payload, request=httpx.Request(method, url))


class BlankDocumentGoogleGateway(RecordingGoogleGateway):
    def __init__(self) -> None:
        super().__init__()
        self.responses[1] = {"body": {"content": [{"endIndex": 2}]}}


def test_markdown_headings_become_google_docs_outline_styles() -> None:
    rendered, headings = _markdown_for_google_docs("# Overview\nIntro\n## Details")

    assert rendered == "Overview\nIntro\nDetails\n"
    assert headings == [(1, 10, "HEADING_1"), (16, 24, "HEADING_2")]


def test_google_docs_headings_round_trip_to_editable_markdown() -> None:
    document = {
        "body": {
            "content": [
                {
                    "paragraph": {
                        "paragraphStyle": {"namedStyleType": "HEADING_1"},
                        "elements": [{"textRun": {"content": "Overview\n"}}],
                    }
                },
                {
                    "paragraph": {
                        "paragraphStyle": {"namedStyleType": "NORMAL_TEXT"},
                        "elements": [{"textRun": {"content": "Intro\n"}}],
                    }
                },
            ]
        }
    }

    assert _markdown_from_google_docs(document) == "# Overview\nIntro"


@pytest.mark.anyio
async def test_native_google_doc_creation_applies_outline_heading_styles() -> None:
    gateway = RecordingGoogleGateway()

    item = await gateway.create_google_document(
        "access-token", parent_id="root", name="Plan", content="# Overview\nDetails"
    )

    assert item.mime_type == GOOGLE_DOCUMENT_MIME_TYPE
    create_payload = gateway.calls[0][2]["json"]
    assert isinstance(create_payload, dict)
    assert create_payload["mimeType"] == GOOGLE_DOCUMENT_MIME_TYPE
    batch_payload = gateway.calls[2][2]["json"]
    assert isinstance(batch_payload, dict)
    assert batch_payload["requests"] == [
        {"insertText": {"location": {"index": 1}, "text": "Overview\nDetails\n"}},
        {
            "updateParagraphStyle": {
                "range": {"startIndex": 1, "endIndex": 10},
                "paragraphStyle": {"namedStyleType": "HEADING_1"},
                "fields": "namedStyleType",
            }
        }
    ]
    assert gateway.calls[0][1] == DRIVE_FILES_ENDPOINT


@pytest.mark.anyio
async def test_native_google_doc_creation_does_not_delete_blank_document_body() -> None:
    gateway = BlankDocumentGoogleGateway()

    await gateway.create_google_document(
        "access-token", parent_id="root", name="Plan", content="# Overview"
    )

    batch_payload = gateway.calls[2][2]["json"]
    assert isinstance(batch_payload, dict)
    assert batch_payload["requests"][0] == {
        "insertText": {"location": {"index": 1}, "text": "Overview\n"}
    }


@pytest.mark.anyio
async def test_google_doc_revision_history_uses_drive_markdown_export() -> None:
    gateway = RevisionGoogleGateway()

    revisions = await gateway.list_revisions("access-token", "doc-1")
    content = await gateway.download_revision(
        "access-token", "doc-1", "revision-1", mime_type=GOOGLE_DOCUMENT_MIME_TYPE
    )

    assert [revision.id for revision in revisions] == ["revision-1"]
    assert content == b"# Earlier version\n"
    assert gateway.calls[0][1] == f"{DRIVE_FILES_ENDPOINT}/doc-1/revisions"
    assert gateway.calls[1][2]["params"] == {"fields": "exportLinks"}
