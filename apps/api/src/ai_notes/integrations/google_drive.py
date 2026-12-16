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


def _json_object(response: httpx.Response, *, operation: str) -> dict[str, object]:
    """Decode a Drive response without leaking parser errors across the adapter boundary."""
    try:
        payload = response.json()
    except (ValueError, TypeError) as error:
        raise GoogleDriveError(f"Google Drive returned malformed {operation} data.") from error
    if not isinstance(payload, dict):
        raise GoogleDriveError(f"Google Drive returned malformed {operation} data.")
    return payload


def _object_list(
    payload: dict[str, object], *, key: str, operation: str
) -> list[dict[str, object]]:
    values = payload.get(key, [])
    if not isinstance(values, list) or any(not isinstance(value, dict) for value in values):
        raise GoogleDriveError(f"Google Drive returned malformed {operation} data.")
    return values


def _timestamp(value: object, *, operation: str) -> datetime:
    if not isinstance(value, str):
        raise GoogleDriveError(f"Google Drive returned malformed {operation} data.")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise GoogleDriveError(f"Google Drive returned malformed {operation} data.") from error


def _milliseconds_timestamp(value: object, *, operation: str) -> datetime:
    if not isinstance(value, (int, str)) or isinstance(value, bool):
        raise GoogleDriveError(f"Google Drive returned malformed {operation} data.")
    try:
        return datetime.fromtimestamp(int(value) / 1000, tz=UTC)
    except (OverflowError, TypeError, ValueError) as error:
        raise GoogleDriveError(f"Google Drive returned malformed {operation} data.") from error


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
    app_properties: dict[str, str] | None = None

    @property
    def is_folder(self) -> bool:
        return self.mime_type == FOLDER_MIME_TYPE


@dataclass(frozen=True)
class DriveChangeWatch:
    channel_id: str
    resource_id: str
    expiration_at: datetime | None


def _item_from_json(item: dict[str, object]) -> DriveItem:
    try:
        modified = item.get("modifiedTime")
        return DriveItem(
            id=str(item["id"]),
            name=str(item["name"]),
            mime_type=str(item.get("mimeType") or "application/octet-stream"),
            parent_ids=tuple(str(value) for value in item.get("parents", []) or []),
            trashed=bool(item.get("trashed", False)),
            modified_at=_timestamp(modified, operation="file") if modified else None,
            # Google Workspace editor files do not always expose headRevisionId, but their
            # monotonically increasing Drive version is sufficient for a stale-write check.
            revision_id=(
                str(item["headRevisionId"])
                if item.get("headRevisionId")
                else (str(item["version"]) if item.get("version") else None)
            ),
            app_properties={
                str(key): str(value)
                for key, value in (item.get("appProperties") or {}).items()
            },
        )
    except (KeyError, TypeError, ValueError) as error:
        raise GoogleDriveError("Google Drive returned a malformed file.") from error


def _folder_from_json(item: dict[str, object]) -> DriveFolder:
    try:
        return DriveFolder(
            id=str(item["id"]),
            name=str(item["name"]),
            app_properties={
                str(key): str(value) for key, value in (item.get("appProperties") or {}).items()
            },
        )
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise GoogleDriveError("Google Drive returned a malformed folder.") from error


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
        files = _object_list(
            _json_object(response, operation="folder list"),
            key="files",
            operation="folder list",
        )
        return [_folder_from_json(item) for item in files]

    async def get_start_change_token(self, access_token: str) -> str:
        response = await self._request(
            "GET", f"{DRIVE_CHANGES_ENDPOINT}/startPageToken", access_token
        )
        token = _json_object(response, operation="change token").get("startPageToken")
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
        payload = _json_object(response, operation="watch")
        resource_id = payload.get("resourceId")
        if not resource_id:
            raise GoogleDriveError("Google Drive did not return a watch resource.")
        expiration = payload.get("expiration")
        return DriveChangeWatch(
            channel_id=str(payload.get("id") or channel_id),
            resource_id=str(resource_id),
            expiration_at=(
                _milliseconds_timestamp(expiration, operation="watch") if expiration else None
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
        item = _json_object(response, operation="folder creation")
        return _folder_from_json(item)

    async def list_children(
        self, access_token: str, parent_id: str, *, include_trashed: bool = False
    ) -> list[DriveItem]:
        query = f"'{parent_id}' in parents"
        if not include_trashed:
            query += " and trashed = false"
        items: list[DriveItem] = []
        page_token: str | None = None
        seen_tokens: set[str] = set()
        while True:
            params = {
                "q": query,
                "spaces": "drive",
                "fields": f"nextPageToken,files({ITEM_FIELDS})",
                "orderBy": "folder,name_natural",
                "pageSize": 1000,
            }
            if page_token is not None:
                params["pageToken"] = page_token
            response = await self._request(
                "GET", DRIVE_FILES_ENDPOINT, access_token, params=params
            )
            payload = _json_object(response, operation="file list")
            files = _object_list(payload, key="files", operation="file list")
            items.extend(_item_from_json(item) for item in files)
            next_token = payload.get("nextPageToken")
            if next_token is None:
                return items
            if not isinstance(next_token, str) or not next_token or next_token in seen_tokens:
                raise GoogleDriveError("Google Drive returned an invalid file page token.")
            seen_tokens.add(next_token)
            page_token = next_token

    async def get_item(self, access_token: str, file_id: str) -> DriveItem:
        response = await self._request(
            "GET",
            f"{DRIVE_FILES_ENDPOINT}/{file_id}",
            access_token,
            params={"fields": ITEM_FIELDS},
        )
        return _item_from_json(_json_object(response, operation="file metadata"))

    async def find_operation_item(self, access_token: str, operation_id: str) -> DriveItem | None:
        """Find a file carrying the durable approval operation marker."""
        escaped = operation_id.replace("\\", "\\\\").replace("'", "\\'")
        response = await self._request(
            "GET",
            DRIVE_FILES_ENDPOINT,
            access_token,
            params={
                "q": f"appProperties has {{ key='ai_notes_operation_id' and value='{escaped}' }} and trashed = false",
                "spaces": "drive",
                "fields": f"files({ITEM_FIELDS})",
                "pageSize": 10,
            },
        )
        files = _object_list(_json_object(response, operation="operation marker search"), key="files", operation="operation marker search")
        if len(files) > 1:
            raise GoogleDriveError("Google Drive returned duplicate approval operation markers.")
        return _item_from_json(files[0]) if files else None

    async def download(self, access_token: str, file_id: str) -> bytes:
        response = await self._request(
            "GET",
            f"{DRIVE_FILES_ENDPOINT}/{file_id}",
            access_token,
            params={"alt": "media"},
        )
        return response.content

    async def create_file(
        self,
        access_token: str,
        *,
        parent_id: str,
        name: str,
        mime_type: str,
        content: bytes,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem:
        response = await self._request(
            "POST",
            DRIVE_UPLOAD_ENDPOINT,
            access_token,
            params={"uploadType": "multipart", "fields": ITEM_FIELDS},
            files={
                "metadata": (
                    None,
                    json.dumps(
                        {
                            "name": name,
                            "parents": [parent_id],
                            **({"appProperties": app_properties} if app_properties else {}),
                        }
                    ),
                    "application/json",
                ),
                "file": (name, content, mime_type),
            },
        )
        return _item_from_json(_json_object(response, operation="file creation"))

    async def create_google_document(
        self,
        access_token: str,
        *,
        parent_id: str,
        name: str,
        content: str,
        operation_id: str | None = None,
    ) -> DriveItem:
        """Create a native Doc, then style Markdown headings for the Docs outline."""
        if operation_id:
            existing = await self.find_operation_item(access_token, operation_id)
            if existing:
                existing_content = await self.get_google_document_markdown(access_token, existing.id)
                if existing_content.rstrip() == content.rstrip():
                    return existing
                return await self.update_google_document(
                    access_token, existing.id, content=content, operation_id=operation_id
                )
        response = await self._request(
            "POST",
            DRIVE_FILES_ENDPOINT,
            access_token,
            params={"fields": ITEM_FIELDS},
            json={
                "name": name,
                "mimeType": GOOGLE_DOCUMENT_MIME_TYPE,
                "parents": [parent_id],
                **({"appProperties": {"ai_notes_operation_id": operation_id}} if operation_id else {}),
            },
        )
        item = _item_from_json(_json_object(response, operation="document creation"))
        return await self.update_google_document(
            access_token, item.id, content=content, operation_id=operation_id
        )

    async def get_google_document_markdown(self, access_token: str, file_id: str) -> str:
        response = await self._request("GET", f"{GOOGLE_DOCS_ENDPOINT}/{file_id}", access_token)
        return _markdown_from_google_docs(_json_object(response, operation="document export"))

    async def update_google_document(
        self,
        access_token: str,
        file_id: str,
        *,
        content: str,
        operation_id: str | None = None,
    ) -> DriveItem:
        """Replace editable document text and apply native heading styles atomically per phase."""
        if operation_id:
            item = await self.get_item(access_token, file_id)
            properties = dict(item.app_properties or {})
            properties["ai_notes_operation_id"] = operation_id
            item = await self.update_metadata(access_token, file_id, app_properties=properties)
            existing_content = await self.get_google_document_markdown(access_token, file_id)
            if existing_content.rstrip() == content.rstrip():
                return item
        document = await self._request("GET", f"{GOOGLE_DOCS_ENDPOINT}/{file_id}", access_token)
        body = _json_object(document, operation="document metadata").get("body", {})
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
        # A blank Google Doc has only its required trailing newline (endIndex=2).
        # Deleting the range [1, 1] is invalid, so only clear documents with
        # editable content before inserting the replacement text.
        if end_index > 2:
            requests.append(
                {
                    "deleteContentRange": {
                        "range": {"startIndex": 1, "endIndex": end_index - 1}
                    }
                }
            )
        if rendered:
            requests.append({"insertText": {"location": {"index": 1}, "text": rendered}})
        if headings:
            requests.extend(
                {
                    "updateParagraphStyle": {
                        "range": {"startIndex": start, "endIndex": end},
                        "paragraphStyle": {"namedStyleType": style},
                        "fields": "namedStyleType",
                    }
                }
                for start, end, style in headings
            )
        if requests:
            await self._request(
                "POST",
                f"{GOOGLE_DOCS_ENDPOINT}/{file_id}:batchUpdate",
                access_token,
                json={"requests": requests},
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
        return _item_from_json(_json_object(response, operation="content update"))

    async def update_metadata(
        self,
        access_token: str,
        file_id: str,
        *,
        name: str | None = None,
        trashed: bool | None = None,
        app_properties: dict[str, str] | None = None,
    ) -> DriveItem:
        body: dict[str, object] = {}
        if name is not None:
            body["name"] = name
        if trashed is not None:
            body["trashed"] = trashed
        if app_properties is not None:
            body["appProperties"] = app_properties
        params: dict[str, str] = {"fields": ITEM_FIELDS}
        response = await self._request(
            "PATCH",
            f"{DRIVE_FILES_ENDPOINT}/{file_id}",
            access_token,
            params=params,
            json=body,
        )
        return _item_from_json(_json_object(response, operation="metadata update"))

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
        return _item_from_json(_json_object(response, operation="folder creation"))
