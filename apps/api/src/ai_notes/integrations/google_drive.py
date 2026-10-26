import asyncio
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime

import httpx

DRIVE_FILES_ENDPOINT = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_ENDPOINT = "https://www.googleapis.com/upload/drive/v3/files"
DRIVE_CHANGES_ENDPOINT = "https://www.googleapis.com/drive/v3/changes"
DRIVE_CHANNELS_STOP_ENDPOINT = "https://www.googleapis.com/drive/v3/channels/stop"
GOOGLE_DOCS_ENDPOINT = "https://docs.googleapis.com/v1/documents"
FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"
GOOGLE_DOCUMENT_MIME_TYPE = "application/vnd.google-apps.document"
ITEM_FIELDS = "id,name,mimeType,parents,trashed,modifiedTime,headRevisionId,version,appProperties"
_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


class GoogleDriveError(RuntimeError):
    pass


@dataclass(frozen=True)
class DriveFolder:
    id: str
    name: str
    app_properties: dict[str, str]

    @property
    def is_ai_notes_root(self) -> bool:
        return self.app_properties.get("ai_notes_type") == "root"


@dataclass(frozen=True)
class DriveItem:
    id: str
    name: str
    mime_type: str
    parent_ids: tuple[str, ...]
    trashed: bool
    modified_at: datetime | None
    revision_id: str | None

    @property
    def is_folder(self) -> bool:
        return self.mime_type == FOLDER_MIME_TYPE


@dataclass(frozen=True)
class DriveRevision:
    """A content revision made available by Drive for an editable file."""

    id: str
    modified_at: datetime | None


@dataclass(frozen=True)
class DriveChangeWatch:
    channel_id: str
    resource_id: str
    expiration_at: datetime | None


def _item_from_json(item: dict[str, object]) -> DriveItem:
    modified = item.get("modifiedTime")
    return DriveItem(
        id=str(item["id"]),
        name=str(item["name"]),
        mime_type=str(item.get("mimeType") or "application/octet-stream"),
        parent_ids=tuple(str(value) for value in item.get("parents", []) or []),
        trashed=bool(item.get("trashed", False)),
        modified_at=(
            datetime.fromisoformat(str(modified).replace("Z", "+00:00")) if modified else None
        ),
        # Google Workspace editor files do not always expose headRevisionId, but their
        # monotonically increasing Drive version is sufficient for a stale-write check.
        revision_id=(
            str(item["headRevisionId"])
            if item.get("headRevisionId")
            else (str(item["version"]) if item.get("version") else None)
        ),
    )


def _markdown_for_google_docs(content: str) -> tuple[str, list[tuple[int, int, str]]]:
    """Render ATX Markdown headings as Docs outline headings without persisting markup."""
    lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    rendered: list[str] = []
    headings: list[tuple[int, int, str]] = []
    index = 1
    for line in lines:
        match = _MARKDOWN_HEADING.match(line)
        text = match.group(2) if match else line
        rendered.append(text)
        end_index = index + len(text) + 1
        if match:
            headings.append((index, end_index, f"HEADING_{len(match.group(1))}"))
        index = end_index
    return "\n".join(rendered) + "\n", headings


def _markdown_from_google_docs(document: dict[str, object]) -> str:
    """Return the editable Markdown subset represented by Google Docs paragraphs."""
    body = document.get("body")
    if not isinstance(body, dict):
        raise GoogleDriveError("Google Docs document is malformed.")
    elements = body.get("content")
    if not isinstance(elements, list):
        raise GoogleDriveError("Google Docs document is malformed.")
    lines: list[str] = []
    for element in elements:
        if not isinstance(element, dict):
            continue
        paragraph = element.get("paragraph")
        if not isinstance(paragraph, dict):
            continue
        fragments: list[str] = []
        for child in paragraph.get("elements", []):
            if not isinstance(child, dict):
                continue
            text_run = child.get("textRun")
            if isinstance(text_run, dict):
                fragments.append(str(text_run.get("content") or ""))
        text = "".join(fragments).rstrip("\n")
        style = paragraph.get("paragraphStyle")
        named_style = style.get("namedStyleType") if isinstance(style, dict) else None
        if isinstance(named_style, str) and named_style.startswith("HEADING_"):
            try:
                level = int(named_style.rsplit("_", 1)[1])
            except ValueError:
                level = 0
            if 1 <= level <= 6:
                text = f"{'#' * level} {text}".rstrip()
        lines.append(text)
    return "\n".join(lines).rstrip()


class GoogleDriveGateway:
    _RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
    _SAFE_RETRY_METHODS = {"GET", "PATCH", "PUT", "DELETE"}

    async def _request(
        self,
        method: str,
        url: str,
        access_token: str,
        *,
        expected: tuple[int, ...] = (200,),
        **kwargs: object,
    ) -> httpx.Response:
        headers = {"Authorization": f"Bearer {access_token}"}
        extra_headers = kwargs.pop("headers", None)
        if isinstance(extra_headers, dict):
            headers.update({str(key): str(value) for key, value in extra_headers.items()})
        retryable_method = method.upper() in self._SAFE_RETRY_METHODS
        for attempt in range(3):
            try:
                async with httpx.AsyncClient(timeout=30) as client:
                    response = await client.request(
                        method,
                        url,
                        headers=headers,
                        **kwargs,
                    )
            except httpx.HTTPError as error:
                if retryable_method and attempt < 2:
                    await asyncio.sleep(0.25 * (2**attempt))
                    continue
                raise GoogleDriveError("Google Drive is unavailable.") from error
            if response.status_code in expected:
                return response
            if (
                retryable_method
                and response.status_code in self._RETRYABLE_STATUS_CODES
                and attempt < 2
            ):
                await asyncio.sleep(self._retry_delay(response, attempt))
                continue
            raise GoogleDriveError(f"Google Drive operation failed ({response.status_code}).")
        raise GoogleDriveError("Google Drive is unavailable.")

    @staticmethod
    def _retry_delay(response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return min(max(float(retry_after), 0), 30)
            except ValueError:
                pass
        return 0.25 * (2**attempt)

    async def find_root_candidates(self, access_token: str) -> list[DriveFolder]:
        query = f"name = 'AI Notes' and mimeType = '{FOLDER_MIME_TYPE}' and trashed = false"
        response = await self._request(
            "GET",
            DRIVE_FILES_ENDPOINT,
            access_token,
            params={
                "q": query,
                "spaces": "drive",
                "fields": "files(id,name,appProperties)",
                "pageSize": 100,
            },
        )
        files = response.json().get("files", [])
        return [
            DriveFolder(
                id=str(item["id"]),
                name=str(item["name"]),
                app_properties={
                    str(key): str(value) for key, value in (item.get("appProperties") or {}).items()
                },
            )
            for item in files
            if item.get("id") and item.get("name")
        ]

    async def get_start_change_token(self, access_token: str) -> str:
        response = await self._request(
            "GET", f"{DRIVE_CHANGES_ENDPOINT}/startPageToken", access_token
        )
        token = response.json().get("startPageToken")
        if not token:
            raise GoogleDriveError("Google Drive did not return a change token.")
        return str(token)

    async def watch_changes(
        self,
        access_token: str,
        *,
        page_token: str,
        channel_id: str,
        callback_url: str,
        channel_token: str,
        expiration_at: datetime,
    ) -> DriveChangeWatch:
        response = await self._request(
            "POST",
            f"{DRIVE_CHANGES_ENDPOINT}/watch",
            access_token,
            json={
                "id": channel_id,
                "type": "web_hook",
                "address": callback_url,
                "token": channel_token,
                "expiration": str(int(expiration_at.timestamp() * 1000)),
            },
            params={"pageToken": page_token},
        )
        payload = response.json()
        resource_id = payload.get("resourceId")
        if not resource_id:
            raise GoogleDriveError("Google Drive did not return a watch resource.")
        expiration = payload.get("expiration")
        return DriveChangeWatch(
            channel_id=str(payload.get("id") or channel_id),
            resource_id=str(resource_id),
            expiration_at=(
                datetime.fromtimestamp(int(str(expiration)) / 1000, tz=UTC) if expiration else None
            ),
        )

    async def stop_channel(
        self, access_token: str, *, channel_id: str, resource_id: str
    ) -> None:
        await self._request(
            "POST",
            DRIVE_CHANNELS_STOP_ENDPOINT,
            access_token,
            expected=(200, 204),
            json={"id": channel_id, "resourceId": resource_id},
        )

    async def create_root(self, access_token: str) -> DriveFolder:
        response = await self._request(
            "POST",
            DRIVE_FILES_ENDPOINT,
            access_token,
            params={"fields": "id,name,appProperties"},
            json={
                "name": "AI Notes",
                "mimeType": FOLDER_MIME_TYPE,
                "appProperties": {"ai_notes_type": "root", "schema_version": "1"},
            },
        )
        item = response.json()
        return DriveFolder(
            id=str(item["id"]),
            name=str(item["name"]),
            app_properties={
                str(key): str(value) for key, value in item.get("appProperties", {}).items()
            },
        )

    async def list_children(
        self, access_token: str, parent_id: str, *, include_trashed: bool = False
    ) -> list[DriveItem]:
        query = f"'{parent_id}' in parents"
        if not include_trashed:
            query += " and trashed = false"
        response = await self._request(
            "GET",
            DRIVE_FILES_ENDPOINT,
            access_token,
            params={
                "q": query,
                "spaces": "drive",
                "fields": f"files({ITEM_FIELDS})",
                "orderBy": "folder,name_natural",
                "pageSize": 1000,
            },
        )
        return [_item_from_json(item) for item in response.json().get("files", [])]

    async def get_item(self, access_token: str, file_id: str) -> DriveItem:
        response = await self._request(
            "GET",
            f"{DRIVE_FILES_ENDPOINT}/{file_id}",
            access_token,
            params={"fields": ITEM_FIELDS},
        )
        return _item_from_json(response.json())

    async def download(self, access_token: str, file_id: str) -> bytes:
        response = await self._request(
            "GET",
            f"{DRIVE_FILES_ENDPOINT}/{file_id}",
            access_token,
            params={"alt": "media"},
        )
        return response.content

    async def list_revisions(self, access_token: str, file_id: str) -> list[DriveRevision]:
        """List Drive's available content revisions, newest first."""
        response = await self._request(
            "GET",
            f"{DRIVE_FILES_ENDPOINT}/{file_id}/revisions",
            access_token,
            params={"fields": "revisions(id,modifiedTime)", "pageSize": 1000},
        )
        revisions: list[DriveRevision] = []
        for value in response.json().get("revisions", []):
            if not isinstance(value, dict) or not value.get("id"):
                continue
            modified = value.get("modifiedTime")
            revisions.append(
                DriveRevision(
                    id=str(value["id"]),
                    modified_at=(
                        datetime.fromisoformat(str(modified).replace("Z", "+00:00"))
                        if modified
                        else None
                    ),
                )
            )
        return sorted(
            revisions,
            key=lambda revision: revision.modified_at or datetime.min.replace(tzinfo=UTC),
            reverse=True,
        )

    async def download_revision(
        self, access_token: str, file_id: str, revision_id: str, *, mime_type: str
    ) -> bytes:
        """Fetch a historical editable revision without storing a second copy in the app."""
        revision_url = f"{DRIVE_FILES_ENDPOINT}/{file_id}/revisions/{revision_id}"
        if mime_type == GOOGLE_DOCUMENT_MIME_TYPE:
            metadata = await self._request(
                "GET",
                revision_url,
                access_token,
                params={"fields": "exportLinks"},
            )
            export_links = metadata.json().get("exportLinks", {})
            export_url = (
                export_links.get("text/markdown") if isinstance(export_links, dict) else None
            )
            if not export_url:
                raise GoogleDriveError("This Drive revision cannot be exported as editable text.")
            response = await self._request("GET", str(export_url), access_token)
            return response.content
        response = await self._request("GET", revision_url, access_token, params={"alt": "media"})
        return response.content

    async def create_file(
        self,
        access_token: str,
        *,
        parent_id: str,
        name: str,
        mime_type: str,
        content: bytes,
    ) -> DriveItem:
        response = await self._request(
            "POST",
            DRIVE_UPLOAD_ENDPOINT,
            access_token,
            params={"uploadType": "multipart", "fields": ITEM_FIELDS},
            files={
                "metadata": (
                    None,
                    json.dumps({"name": name, "parents": [parent_id]}),
                    "application/json",
                ),
                "file": (name, content, mime_type),
            },
        )
        return _item_from_json(response.json())

    async def create_google_document(
        self, access_token: str, *, parent_id: str, name: str, content: str
    ) -> DriveItem:
        """Create a native Doc, then style Markdown headings for the Docs outline."""
        response = await self._request(
            "POST",
            DRIVE_FILES_ENDPOINT,
            access_token,
            params={"fields": ITEM_FIELDS},
            json={
                "name": name,
                "mimeType": GOOGLE_DOCUMENT_MIME_TYPE,
                "parents": [parent_id],
            },
        )
        item = _item_from_json(response.json())
        return await self.update_google_document(access_token, item.id, content=content)

    async def get_google_document_markdown(self, access_token: str, file_id: str) -> str:
        response = await self._request("GET", f"{GOOGLE_DOCS_ENDPOINT}/{file_id}", access_token)
        return _markdown_from_google_docs(response.json())

    async def update_google_document(
        self, access_token: str, file_id: str, *, content: str
    ) -> DriveItem:
        """Replace editable document text and apply native heading styles atomically per phase."""
        document = await self._request("GET", f"{GOOGLE_DOCS_ENDPOINT}/{file_id}", access_token)
        body = document.json().get("body", {})
        elements = body.get("content", []) if isinstance(body, dict) else []
        end_index = max(
            (
                int(element.get("endIndex", 1))
                for element in elements
                if isinstance(element, dict) and isinstance(element.get("endIndex"), int)
            ),
            default=1,
        )
        rendered, headings = _markdown_for_google_docs(content)
        requests: list[dict[str, object]] = []
        if end_index > 1:
            requests.append(
                {
                    "deleteContentRange": {
                        "range": {"startIndex": 1, "endIndex": end_index - 1}
                    }
                }
            )
        if rendered:
            requests.append({"insertText": {"location": {"index": 1}, "text": rendered}})
        if requests:
            await self._request(
                "POST",
                f"{GOOGLE_DOCS_ENDPOINT}/{file_id}:batchUpdate",
                access_token,
                json={"requests": requests},
            )
        if headings:
            await self._request(
                "POST",
                f"{GOOGLE_DOCS_ENDPOINT}/{file_id}:batchUpdate",
                access_token,
                json={
                    "requests": [
                        {
                            "updateParagraphStyle": {
                                "range": {"startIndex": start, "endIndex": end},
                                "paragraphStyle": {"namedStyleType": style},
                                "fields": "namedStyleType",
                            }
                        }
                        for start, end, style in headings
                    ]
                },
            )
        return await self.get_item(access_token, file_id)

    async def update_content(
        self,
        access_token: str,
        file_id: str,
        *,
        content: bytes,
        mime_type: str,
    ) -> DriveItem:
        response = await self._request(
            "PATCH",
            f"{DRIVE_UPLOAD_ENDPOINT}/{file_id}",
            access_token,
            params={"uploadType": "media", "fields": ITEM_FIELDS},
            content=content,
            headers={"Content-Type": mime_type},
        )
        return _item_from_json(response.json())

    async def update_metadata(
        self,
        access_token: str,
        file_id: str,
        *,
        name: str | None = None,
        parent_id: str | None = None,
        previous_parent_ids: tuple[str, ...] = (),
        trashed: bool | None = None,
    ) -> DriveItem:
        body: dict[str, object] = {}
        if name is not None:
            body["name"] = name
        if trashed is not None:
            body["trashed"] = trashed
        params: dict[str, str] = {"fields": ITEM_FIELDS}
        if parent_id is not None:
            params["addParents"] = parent_id
            if previous_parent_ids:
                params["removeParents"] = ",".join(previous_parent_ids)
        response = await self._request(
            "PATCH",
            f"{DRIVE_FILES_ENDPOINT}/{file_id}",
            access_token,
            params=params,
            json=body,
        )
        return _item_from_json(response.json())

    async def create_folder(
        self, access_token: str, *, parent_id: str, name: str
    ) -> DriveItem:
        response = await self._request(
            "POST",
            DRIVE_FILES_ENDPOINT,
            access_token,
            params={"fields": ITEM_FIELDS},
            json={"name": name, "mimeType": FOLDER_MIME_TYPE, "parents": [parent_id]},
        )
        return _item_from_json(response.json())
