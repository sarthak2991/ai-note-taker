import json
from dataclasses import dataclass
from datetime import datetime

import httpx

DRIVE_FILES_ENDPOINT = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_ENDPOINT = "https://www.googleapis.com/upload/drive/v3/files"
FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"
ITEM_FIELDS = "id,name,mimeType,parents,trashed,modifiedTime,headRevisionId,appProperties"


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
        revision_id=str(item["headRevisionId"]) if item.get("headRevisionId") else None,
    )


class GoogleDriveGateway:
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
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.request(
                    method,
                    url,
                    headers=headers,
                    **kwargs,
                )
        except httpx.HTTPError as error:
            raise GoogleDriveError("Google Drive is unavailable.") from error
        if response.status_code not in expected:
            raise GoogleDriveError(f"Google Drive operation failed ({response.status_code}).")
        return response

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
