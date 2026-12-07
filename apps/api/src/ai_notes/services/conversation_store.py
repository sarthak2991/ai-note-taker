"""Drive-backed assistant conversation files and their safe codec."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from ai_notes.integrations.google_drive import DriveItem, GoogleDriveGateway

CONVERSATION_FILE_MIME_TYPE = "application/vnd.ai-notes.conversations+json"
CONVERSATION_FILE_MARKER = "note_conversations"
TRANSIENT_FILE_MARKER = "conversation_transcript"
CONVERSATION_SCHEMA_VERSION = "1"


def is_conversation_file(item: DriveItem) -> bool:
    """Identify private app conversation artifacts independently of their filename."""
    return (item.app_properties or {}).get("ai_notes_type") in {
        CONVERSATION_FILE_MARKER,
        TRANSIENT_FILE_MARKER,
    }


def decode_conversations(raw: bytes) -> list[dict[str, Any]]:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Conversation file is malformed.") from error
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != CONVERSATION_SCHEMA_VERSION
    ):
        raise ValueError("Conversation file has an unsupported schema.")
    conversations = payload.get("conversations")
    if not isinstance(conversations, list) or any(
        not isinstance(item, dict) for item in conversations
    ):
        raise ValueError("Conversation file is malformed.")
    return conversations


def encode_conversations(conversations: list[dict[str, Any]]) -> bytes:
    return json.dumps(
        {"schema_version": CONVERSATION_SCHEMA_VERSION, "conversations": conversations},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


class DriveConversationStore:
    def __init__(self, drive: GoogleDriveGateway) -> None:
        self.drive = drive

    async def read_file(
        self, token: str, parent_id: str, *, marker: str, target_id: str
    ) -> tuple[DriveItem | None, list[dict[str, Any]]]:
        property_name = "note_id" if marker == CONVERSATION_FILE_MARKER else "conversation_id"
        for item in await self.drive.list_children(token, parent_id, include_trashed=False):
            properties = item.app_properties or {}
            if (
                properties.get("ai_notes_type") == marker
                and properties.get(property_name) == target_id
            ):
                return item, decode_conversations(await self.drive.download(token, item.id))
        return None, []

    async def write_file(
        self,
        token: str,
        parent_id: str,
        *,
        marker: str,
        target_id: str,
        conversations: list[dict[str, Any]],
    ) -> DriveItem:
        property_name = "note_id" if marker == CONVERSATION_FILE_MARKER else "conversation_id"
        item, _ = await self.read_file(token, parent_id, marker=marker, target_id=target_id)
        content = encode_conversations(conversations)
        if item is None:
            return await self.drive.create_file(
                token,
                parent_id=parent_id,
                name=f".ai-notes-conversations-{target_id}.json",
                mime_type=CONVERSATION_FILE_MIME_TYPE,
                content=content,
                app_properties={
                    "ai_notes_type": marker,
                    property_name: target_id,
                    "schema_version": CONVERSATION_SCHEMA_VERSION,
                },
            )
        return await self.drive.update_content(
            token, item.id, content=content, mime_type=CONVERSATION_FILE_MIME_TYPE
        )


def utc_iso(value: datetime | None = None) -> str:
    return (value or datetime.now(UTC)).isoformat()
