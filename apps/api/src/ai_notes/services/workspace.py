import logging
import re
import secrets
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from ai_kit.documents import checksum
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import (
    Attachment,
    AiConversation,
    AiRun,
    ApprovalRequest,
    ContentExtraction,
    DriveChangeSubscription,
    DriveRoot,
    ExtractionJob,
    KnowledgeScopeFolder,
    LegacyNoteAttachmentReference,
    Note,
    NoteConversationLink,
    NoteLink,
    NoteVersion,
    WorkspaceItemConversationLink,
    WorkspaceItemLink,
    User,
    Workspace,
    WorkspaceMember,
)
from ai_notes.integrations.google_drive import (
    GOOGLE_DOCUMENT_MIME_TYPE,
    DriveItem,
    GoogleDriveError,
    GoogleDriveGateway,
)
from ai_notes.services.ingestion import (
    IngestionService,
    supports_ingestion_mime_type,
)
from ai_notes.services.conversation_store import (
    CONVERSATION_FILE_MARKER,
    TRANSIENT_FILE_MARKER,
    DriveConversationStore,
    is_conversation_file,
    utc_iso,
)
from ai_notes.services.onboarding import OnboardingService
from ai_notes.services.user_ai_preferences import DEFAULT_OCR_TIER, parse_user_ai_preferences

logger = logging.getLogger(__name__)
KNOWLEDGE_SCOPES = {"personal", "folder", "global"}
RULES_FILE_NAME = "RULES.md"
_GENERATED_SOURCE_CITATION = re.compile(
    r"(?i)(?<![\w])Sources:[ \t]*"
    r"chunk-[a-z0-9_-]+(?:[ \t]*,[ \t]*chunk-[a-z0-9_-]+)*[ \t]*(?=\n|$)"
)


def _user_ocr_tier(user: User) -> str:
    return parse_user_ai_preferences(user.ai_preferences).ocr.tier or DEFAULT_OCR_TIER


def _strip_generated_source_citations(content: str) -> str:
    """Keep source provenance out of the user-visible Google Doc body."""
    cleaned = _GENERATED_SOURCE_CITATION.sub("", content)
    return re.sub(r"[ \t]+(?=\n|$)", "", cleaned)


class WorkspaceContentError(RuntimeError):
    pass


class WorkspaceItemNotFoundError(WorkspaceContentError):
    pass


class WorkspaceConflictError(WorkspaceContentError):
    pass


@dataclass(frozen=True)
class NoteView:
    id: str
    drive_file_id: str
    name: str
    mime_type: str
    parent_ids: tuple[str, ...]
    trashed: bool
    modified_at: datetime | None
    revision_id: str | None
    knowledge_scope: str = "personal"
    scope_folder_id: str | None = None
    content: str | None = None
    extraction_status: str | None = None
    extraction_error_code: str | None = None
    section_sources: dict[str, list[str]] | None = None


@dataclass(frozen=True)
class AttachmentView:
    id: str
    drive_file_id: str
    name: str
    mime_type: str
    trashed: bool
    modified_at: datetime | None
    revision_id: str | None
    parent_ids: tuple[str, ...] = ()
    knowledge_scope: str = "personal"
    scope_folder_id: str | None = None
    extraction_status: str | None = None
    extraction_error_code: str | None = None


@dataclass(frozen=True)
class AttachmentContentView:
    id: str
    drive_file_id: str
    name: str
    mime_type: str
    trashed: bool
    modified_at: datetime | None
    revision_id: str | None
    knowledge_scope: str
    scope_folder_id: str | None
    extraction_status: str | None
    extraction_error_code: str | None
    content: str | None


@dataclass(frozen=True)
class ConversationMessageView:
    id: str
    role: str
    content: str
    created_at: datetime


@dataclass(frozen=True)
class NoteConversationView:
    id: str
    title: str | None
    created_at: datetime
    updated_at: datetime
    messages: tuple[ConversationMessageView, ...]


@dataclass(frozen=True)
class SyncResult:
    notes_added: int
    attachments_added: int
    notes_updated: int
    attachments_updated: int
    items_seen: int


@dataclass(frozen=True)
class OperationMetrics:
    total_jobs: int
    indexed_jobs: int
    pending_jobs: int
    extracting_jobs: int
    retryable_failures: int
    permanent_failures: int
    unsupported_jobs: int
    total_attempts: int


class WorkspaceService:
    def __init__(
        self,
        *,
        onboarding: OnboardingService,
        drive_gateway: GoogleDriveGateway | None = None,
        ingestion: IngestionService | None = None,
    ) -> None:
        self.onboarding = onboarding
        self.drive = drive_gateway or onboarding.drive_gateway
        self.ingestion = ingestion or IngestionService()
        self.conversations = DriveConversationStore(self.drive)

    async def create_note(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        name: str,
        content: str,
        knowledge_scope: str | None = None,
        section_sources: dict[str, list[str]] | None = None,
        operation_id: str | None = None,
    ) -> NoteView:
        token, root = await self._drive_context(session, user, workspace)
        destination, resolved_scope = await self._scope_destination(
            session,
            token=token,
            root=root,
            user=user,
            workspace=workspace,
            requested_scope=knowledge_scope,
        )
        content = _strip_generated_source_citations(content)
        item = await self.drive.create_google_document(
            token,
            parent_id=destination,
            name=self._google_document_name(name),
            content=content,
            operation_id=operation_id,
        )
        note = Note(
            workspace_id=workspace.id,
            drive_file_id=item.id,
            created_by_user_id=user.id,
            is_app_created=True,
            knowledge_scope=resolved_scope,
            scope_folder_id=destination,
        )
        self._cache_drive_item(note, item)
        session.add(note)
        await session.flush()
        version = self._record_version(session, note, item, section_sources=section_sources)
        await session.flush()
        await self._verify_note_source(
            session, user=user, note=note, version=version, item=item,
            raw=await self._drive_item_content(token, item),
        )
        await session.commit()
        self._log("Note creation completed", workspace, user, note.id)
        return self._note_view(note, item, content)

    async def upload_file(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        name: str,
        mime_type: str,
        content: bytes,
        knowledge_scope: str | None = None,
    ) -> DriveItem:
        if not supports_ingestion_mime_type(mime_type):
            logger.info(
                "Unsupported file upload rejected workspace_id=%s actor_email=%s source_mime=%s",
                workspace.id,
                user.email.strip().casefold(),
                mime_type,
            )
            raise WorkspaceContentError("This file type does not support extraction.")
        token, root = await self._drive_context(session, user, workspace)
        destination, resolved_scope = await self._scope_destination(
            session,
            token=token,
            root=root,
            user=user,
            workspace=workspace,
            requested_scope=knowledge_scope,
        )
        item = await self.drive.create_file(
            token,
            parent_id=destination,
            name=self._clean_name(name, "Upload"),
            mime_type=mime_type or "application/octet-stream",
            content=content,
        )
        attachment = Attachment(
            workspace_id=workspace.id,
            drive_file_id=item.id,
            created_by_user_id=user.id,
            knowledge_scope=resolved_scope,
            scope_folder_id=destination,
        )
        self._cache_drive_item(attachment, item)
        session.add(attachment)
        await session.flush()
        await self._verify_attachment_source(
            session, user=user, attachment=attachment, item=item, raw=content,
        )
        await session.commit()
        self._log("File upload completed", workspace, user, item.id)
        return item

    async def import_drive_file(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        drive_file_id: str,
        knowledge_scope: str | None = None,
    ) -> AttachmentView:
        """Register one file explicitly selected through the Google Picker."""
        token, root = await self._drive_context(session, user, workspace)
        destination, resolved_scope = await self._scope_destination(
            session,
            token=token,
            root=root,
            user=user,
            workspace=workspace,
            requested_scope=knowledge_scope,
        )
        item = await self.drive.get_item(token, drive_file_id)
        if is_conversation_file(item):
            raise WorkspaceContentError("Conversation files cannot be imported for extraction.")
        if item.is_folder:
            raise WorkspaceContentError("Drive folders cannot be imported for extraction.")
        if item.trashed:
            raise WorkspaceItemNotFoundError("Drive file is trashed.")
        if not supports_ingestion_mime_type(item.mime_type):
            raise WorkspaceContentError("This Drive file type does not support extraction.")

        attachment = await session.scalar(
            select(Attachment).where(
                Attachment.workspace_id == workspace.id,
                Attachment.drive_file_id == item.id,
            )
        )
        if attachment is None:
            attachment = Attachment(
                workspace_id=workspace.id,
                drive_file_id=item.id,
                created_by_user_id=user.id,
                knowledge_scope=resolved_scope,
                scope_folder_id=destination,
            )
            session.add(attachment)
            await session.flush()
        elif attachment.knowledge_scope == "personal" and attachment.created_by_user_id != user.id:
            raise WorkspaceItemNotFoundError(
                "Drive file is not available in your personal knowledge."
            )
        self._cache_drive_item(attachment, item)

        await self._verify_attachment_source(
            session, user=user, attachment=attachment, item=item,
            raw=await self._drive_item_content(token, item),
        )
        await session.commit()
        self._log("Drive file import queued", workspace, user, attachment.id)
        return await self._attachment_with_extraction_status(session, attachment, item)

    async def list_notes(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        include_trashed: bool = False,
    ) -> list[NoteView]:
        notes = list(
            await session.scalars(
                select(Note)
                .where(
                    Note.workspace_id == workspace.id,
                    Note.is_app_created.is_(True),
                    or_(Note.knowledge_scope != "personal", Note.created_by_user_id == user.id),
                )
                .order_by(Note.updated_at.desc())
            )
        )
        result: list[NoteView] = []
        queued = False
        for note in notes:
            item = self._cached_drive_item(note, default_mime_type="text/markdown")
            if include_trashed or not item.trashed:
                view, enqueued = await self._note_with_extraction_status(
                    session, note, item, enqueue_mismatch=True, user=user
                )
                queued = queued or enqueued
                result.append(view)
        if queued:
            await session.commit()
        return result

    async def list_attachments(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        include_trashed: bool = False,
    ) -> list[AttachmentView]:
        attachments = list(
            await session.scalars(
                select(Attachment)
                .where(
                    Attachment.workspace_id == workspace.id,
                    or_(
                        Attachment.knowledge_scope != "personal",
                        Attachment.created_by_user_id == user.id,
                    ),
                )
                .order_by(Attachment.created_at.desc())
            )
        )
        result: list[AttachmentView] = []
        for attachment in attachments:
            item = self._cached_drive_item(
                attachment, default_mime_type="application/octet-stream"
            )
            if include_trashed or not item.trashed:
                result.append(
                    await self._attachment_with_extraction_status(session, attachment, item)
                )
        return result

    async def get_attachment(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        attachment_id: str,
    ) -> AttachmentView:
        attachment = await session.scalar(
            select(Attachment)
            .outerjoin(
                LegacyNoteAttachmentReference,
                LegacyNoteAttachmentReference.attachment_id == Attachment.id,
            )
            .where(
                Attachment.workspace_id == workspace.id,
                or_(
                    Attachment.id == attachment_id,
                    LegacyNoteAttachmentReference.legacy_note_id == attachment_id,
                ),
                or_(
                    Attachment.knowledge_scope != "personal",
                    Attachment.created_by_user_id == user.id,
                ),
            )
        )
        if attachment is None:
            raise WorkspaceItemNotFoundError("Attachment not found.")
        token, _ = await self._drive_context(session, user, workspace)
        item = await self.drive.get_item(token, attachment.drive_file_id)
        self._cache_drive_item(attachment, item)
        if item.trashed:
            raise WorkspaceItemNotFoundError("Attachment is trashed.")
        if supports_ingestion_mime_type(item.mime_type):
            await self._verify_attachment_source(
                session, user=user, attachment=attachment, item=item,
                raw=await self._drive_item_content(token, item),
            )
        await session.commit()
        return await self._attachment_with_extraction_status(session, attachment, item)

    async def get_attachment_content(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        attachment_id: str,
    ) -> AttachmentContentView:
        """Return extracted text only when it matches verified source bytes."""
        attachment = await self.get_attachment(
            session, user=user, workspace=workspace, attachment_id=attachment_id
        )
        attachment_record = await session.get(Attachment, attachment.id)
        if attachment_record is None:
            raise WorkspaceItemNotFoundError("Attachment not found.")
        current_revision = attachment.revision_id or (
            attachment.modified_at.isoformat()
            if attachment.modified_at is not None
            else attachment.drive_file_id
        )
        extraction = None
        if attachment.extraction_status == "indexed":
            extraction = await self._indexed_attachment_extraction(
                session, attachment_record, current_revision
            )
        self._log("Attachment content viewed", workspace, user, attachment.id)
        return AttachmentContentView(
            id=attachment.id,
            drive_file_id=attachment.drive_file_id,
            name=attachment.name,
            mime_type=attachment.mime_type,
            trashed=attachment.trashed,
            modified_at=attachment.modified_at,
            revision_id=attachment.revision_id,
            knowledge_scope=attachment.knowledge_scope,
            scope_folder_id=attachment.scope_folder_id,
            extraction_status=(
                attachment.extraction_status
                if extraction is not None or attachment.extraction_status != "indexed"
                else "pending"
            ),
            extraction_error_code=attachment.extraction_error_code,
            content=extraction.extracted_text if extraction is not None else None,
        )

    async def get_attachment_bytes(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        attachment_id: str,
    ) -> tuple[AttachmentView, bytes]:
        """Return a user-authorized attachment only for an in-flight provider request."""
        attachment = await self.get_attachment(
            session, user=user, workspace=workspace, attachment_id=attachment_id
        )
        token, _ = await self._drive_context(session, user, workspace)
        return attachment, await self.drive.download(token, attachment.drive_file_id)

    async def get_rules_file(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        source_parent_ids: list[tuple[str, ...]],
        use_workspace_root: bool = False,
    ) -> str | None:
        """Read one direct RULES.md file without inheriting or merging folder policy."""
        token, root = await self._drive_context(session, user, workspace)
        parent_ids = [parents for parents in source_parent_ids if parents]
        direct_parents = {
            parents[0]
            for parents in parent_ids
            if len(parents) == 1
        }
        target_folder_id = (
            next(iter(direct_parents))
            if not use_workspace_root
            and parent_ids
            and len(parent_ids) == len(source_parent_ids)
            and all(len(parents) == 1 for parents in parent_ids)
            and len(direct_parents) == 1
            else root.drive_file_id
        )
        children = await self.drive.list_children(token, target_folder_id)
        rules_item = next(
            (
                item
                for item in children
                if item.name == RULES_FILE_NAME and not item.is_folder and not item.trashed
            ),
            None,
        )
        if rules_item is None:
            return None
        if rules_item.mime_type == GOOGLE_DOCUMENT_MIME_TYPE:
            content = await self.drive.get_google_document_markdown(token, rules_item.id)
        else:
            try:
                content = (await self.drive.download(token, rules_item.id)).decode("utf-8")
            except UnicodeDecodeError as error:
                raise WorkspaceContentError("RULES.md must be a UTF-8 text file.") from error
        logger.info(
            "Rules file loaded workspace_id=%s actor_email=%s folder_id=%s",
            workspace.id,
            user.email.strip().casefold(),
            target_folder_id,
        )
        return content.strip() or None

    async def get_note(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_id: str,
    ) -> NoteView:
        note = await self._note(session, workspace.id, note_id, user_id=user.id)
        token, _ = await self._drive_context(session, user, workspace)
        item = await self.drive.get_item(token, note.drive_file_id)
        self._cache_drive_item(note, item)
        if item.trashed:
            raise WorkspaceItemNotFoundError("Note not found.")
        if item.mime_type == GOOGLE_DOCUMENT_MIME_TYPE:
            content = await self.drive.get_google_document_markdown(token, note.drive_file_id)
        else:
            raw = await self.drive.download(token, note.drive_file_id)
            try:
                content = raw.decode("utf-8")
            except UnicodeDecodeError as error:
                raise WorkspaceContentError("This file is not editable text.") from error
        view, queued = await self._note_with_extraction_status(
            session, note, item, content, enqueue_mismatch=True, user=user
        )
        if queued:
            await session.commit()
        return view

    async def list_note_conversations(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_id: str,
    ) -> list[NoteConversationView]:
        """Return conversations through the note's authorization and owner Drive connection."""
        note = await self._note_for_conversation_viewer(
            session, user=user, workspace=workspace, note_id=note_id
        )
        owner = await session.get(User, note.created_by_user_id)
        if owner is None:
            raise WorkspaceItemNotFoundError("Note not found.")
        token = await self.onboarding.get_drive_access_token(session, user=owner)
        links = list(
            await session.scalars(
                select(NoteConversationLink)
                .where(
                    NoteConversationLink.note_id == note_id,
                )
            )
        )
        legacy_links = list(
            await session.scalars(
                select(WorkspaceItemConversationLink).where(
                    WorkspaceItemConversationLink.note_id == note_id
                )
            )
        )
        parent_id = note.scope_folder_id or (
            note.drive_parent_ids[0] if note.drive_parent_ids else None
        )
        if parent_id is None:
            return []
        item, transcripts = await self.conversations.read_file(
            token,
            parent_id,
            marker=CONVERSATION_FILE_MARKER,
            target_id=note.id,
        )
        if item is None:
            return []
        linked_ids = {link.conversation_id for link in (*links, *legacy_links)}
        return self._conversation_views(transcripts, linked_ids)

    async def list_attachment_conversations(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        attachment_id: str,
    ) -> list[NoteConversationView]:
        attachment = await self.get_attachment(
            session, user=user, workspace=workspace, attachment_id=attachment_id
        )
        owner = await session.get(User, attachment.created_by_user_id)
        if owner is None:
            raise WorkspaceItemNotFoundError("Attachment not found.")
        token = await self.onboarding.get_drive_access_token(session, user=owner)
        links = list(
            await session.scalars(
                select(WorkspaceItemConversationLink).where(
                    WorkspaceItemConversationLink.attachment_id == attachment.id
                )
            )
        )
        parent_id = attachment.scope_folder_id or (
            attachment.drive_parent_ids[0] if attachment.drive_parent_ids else None
        )
        if parent_id is None:
            return []
        item, transcripts = await self.conversations.read_file(
            token,
            parent_id,
            marker=CONVERSATION_FILE_MARKER,
            target_id=attachment.id,
        )
        if item is None:
            return []
        linked_ids = {link.conversation_id for link in links}
        return self._conversation_views(transcripts, linked_ids)

    @staticmethod
    def _conversation_views(
        transcripts: list[dict[str, object]], linked_ids: set[str]
    ) -> list[NoteConversationView]:
        result = []
        for transcript in transcripts:
            if transcript.get("id") not in linked_ids:
                continue
            try:
                created = datetime.fromisoformat(str(transcript["created_at"]))
                updated = datetime.fromisoformat(str(transcript["updated_at"]))
                messages = tuple(
                    ConversationMessageView(
                        id=str(message["id"]),
                        role=str(message["role"]),
                        content=str(message["content"]),
                        created_at=datetime.fromisoformat(str(message["created_at"])),
                    )
                    for message in transcript["messages"]
                )
            except (KeyError, TypeError, ValueError) as error:
                raise WorkspaceContentError("Conversation file is malformed.") from error
            result.append(
                NoteConversationView(
                    id=str(transcript["id"]),
                    title=(
                        str(transcript["title"])
                        if isinstance(transcript.get("title"), str)
                        else None
                    ),
                    created_at=created,
                    updated_at=updated,
                    messages=messages,
                )
            )
        return sorted(result, key=lambda conversation: conversation.updated_at, reverse=True)

    async def _note_for_conversation_viewer(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_id: str,
    ) -> Note:
        """Authorize by app scope, or by existing Drive access for a direct share."""
        note = await self._note(session, workspace.id, note_id)
        if note.knowledge_scope != "personal" or note.created_by_user_id == user.id:
            return note
        token = await self.onboarding.get_drive_access_token(session, user=user)
        try:
            await self.drive.get_item(token, note.drive_file_id)
        except GoogleDriveError as error:
            raise WorkspaceItemNotFoundError("Note not found.") from error
        return note

    async def record_conversation_message(
        self, session: AsyncSession, *, user: User, workspace: Workspace,
        conversation_id: str, role: str, content: str,
    ) -> None:
        """Persist a turn to an owner-scoped Drive file, never to a message row."""
        linked_notes = list(
            await session.scalars(
                select(Note)
                .join(NoteConversationLink, NoteConversationLink.note_id == Note.id)
                .where(
                    NoteConversationLink.conversation_id == conversation_id,
                    Note.workspace_id == workspace.id,
                )
            )
        )
        now = utc_iso()
        if not linked_notes:
            root = await session.scalar(
                select(DriveRoot).where(DriveRoot.workspace_id == workspace.id)
            )
            if root is None:
                raise WorkspaceContentError("Google Drive root is not provisioned.")
            token = await self.onboarding.get_drive_access_token(session, user=user)
            item, transcripts = await self.conversations.read_file(
                token, root.drive_file_id, marker=TRANSIENT_FILE_MARKER, target_id=conversation_id
            )
            await self._append_conversation_message(
                token,
                root.drive_file_id,
                marker=TRANSIENT_FILE_MARKER,
                target_id=conversation_id,
                transcripts=transcripts,
                item=item,
                role=role,
                content=content,
                now=now,
            )
            return
        for note in linked_notes:
            owner = await session.get(User, note.created_by_user_id)
            if owner is None:
                raise WorkspaceItemNotFoundError("Note owner not found.")
            parent_id = note.scope_folder_id or (
                note.drive_parent_ids[0] if note.drive_parent_ids else None
            )
            if parent_id is None:
                raise WorkspaceContentError("Note conversation location is unavailable.")
            token = await self.onboarding.get_drive_access_token(session, user=owner)
            item, transcripts = await self.conversations.read_file(
                token, parent_id, marker=CONVERSATION_FILE_MARKER, target_id=note.id
            )
            await self._append_conversation_message(
                token,
                parent_id,
                marker=CONVERSATION_FILE_MARKER,
                target_id=note.id,
                transcripts=transcripts,
                item=item,
                role=role,
                content=content,
                now=now,
                conversation_id=conversation_id,
            )

    async def _append_conversation_message(
        self,
        token: str,
        parent_id: str,
        *,
        marker: str,
        target_id: str,
        transcripts: list[dict[str, object]],
        item: DriveItem | None,
        role: str,
        content: str,
        now: str,
        conversation_id: str | None = None,
    ) -> None:
        conversation_id = conversation_id or target_id
        transcript = next(
            (entry for entry in transcripts if entry.get("id") == conversation_id), None
        )
        if transcript is None:
            transcript = {
                "id": conversation_id,
                "created_at": now,
                "updated_at": now,
                "messages": [],
            }
            transcripts.append(transcript)
        if role == "user" and not transcript.get("title"):
            transcript["title"] = content.strip()[:100] or "Assistant conversation"
        messages = transcript.setdefault("messages", [])
        if not isinstance(messages, list):
            raise WorkspaceContentError("Conversation file is malformed.")
        messages.append(
            {"id": str(uuid4()), "role": role, "content": content, "created_at": now}
        )
        transcript["updated_at"] = now
        await self.conversations.write_file(
            token,
            parent_id,
            marker=marker,
            target_id=target_id,
            conversations=transcripts,
            item=item,
        )

    async def read_conversation_context(
        self, session: AsyncSession, *, user: User, workspace: Workspace,
        conversation_id: str, message_limit: int,
    ) -> list[str]:
        linked = await session.execute(
            select(Note, NoteConversationLink)
            .join(NoteConversationLink, NoteConversationLink.note_id == Note.id)
            .where(
                NoteConversationLink.conversation_id == conversation_id,
                Note.workspace_id == workspace.id,
            )
            .limit(1)
        )
        linked_row = linked.first()
        token: str | None = None
        drive_parent_id: str | None = None
        drive_marker = TRANSIENT_FILE_MARKER
        if linked_row is not None:
            note = linked_row[0]
            owner = await session.get(User, note.created_by_user_id)
            if owner is None:
                return []
            token = await self.onboarding.get_drive_access_token(session, user=owner)
            drive_parent_id = note.scope_folder_id or (
                note.drive_parent_ids[0] if note.drive_parent_ids else None
            )
            drive_marker = CONVERSATION_FILE_MARKER
            drive_target_id = note.id
        else:
            root = await session.scalar(
                select(DriveRoot).where(DriveRoot.workspace_id == workspace.id)
            )
            if root is not None:
                drive_parent_id = root.drive_file_id
                drive_target_id = conversation_id
                token = await self.onboarding.get_drive_access_token(session, user=user)
            else:
                drive_target_id = conversation_id
        transcripts: list[dict[str, object]] = []
        if token is not None and drive_parent_id is not None:
            _, transcripts = await self.conversations.read_file(
                token, drive_parent_id, marker=drive_marker, target_id=drive_target_id,
            )
        transcript = next(
            (entry for entry in transcripts if entry.get("id") == conversation_id), None
        )
        ordered: list[tuple[str, str, int, str]] = []
        if transcript is not None:
            messages = transcript.get("messages", [])
            if isinstance(messages, list):
                ordered.extend(
                    (
                        str(message.get("created_at", "")),
                        str(message.get("id", "")),
                        index,
                        f"{message['role']}: {message['content']}",
                    )
                    for index, message in enumerate(messages)
                    if isinstance(message, dict)
                    and isinstance(message.get("role"), str)
                    and isinstance(message.get("content"), str)
                )
        conversation = await session.scalar(
            select(AiConversation).where(
                AiConversation.id == conversation_id,
                AiConversation.workspace_id == workspace.id,
                AiConversation.deleted_at.is_(None),
            )
        )
        if conversation is not None:
            for approval_id, pending in sorted((conversation.pending_transcript or {}).items()):
                for index, message in enumerate(pending):
                    ordered.append(
                        (
                            str(message.get("created_at", "")),
                            approval_id,
                            index,
                            f"{message['role']}: {message['content']}",
                        )
                    )
        ordered.sort(key=lambda item: (item[0], item[1], item[2]))
        return [item[3] for item in ordered[-message_limit:]]

    async def link_conversation_to_note(
        self, session: AsyncSession, *, user: User, workspace: Workspace,
        note_id: str, conversation_id: str, approval_id: str | None = None,
    ) -> None:
        note = await self._note(session, workspace.id, note_id, user_id=user.id)
        owner = await session.get(User, note.created_by_user_id)
        if owner is None:
            raise WorkspaceItemNotFoundError("Note not found.")
        token = await self.onboarding.get_drive_access_token(session, user=owner)
        root = await session.scalar(select(DriveRoot).where(DriveRoot.workspace_id == workspace.id))
        if root is None:
            raise WorkspaceContentError("Google Drive root is not provisioned.")
        transient_item, transient = await self.conversations.read_file(
            token, root.drive_file_id, marker=TRANSIENT_FILE_MARKER, target_id=conversation_id
        )
        parent_id = note.scope_folder_id or (
            note.drive_parent_ids[0] if note.drive_parent_ids else None
        )
        if parent_id is None:
            raise WorkspaceContentError("Note conversation location is unavailable.")
        linked_item, linked = await self.conversations.read_file(
            token, parent_id, marker=CONVERSATION_FILE_MARKER, target_id=note.id
        )
        source = next((entry for entry in transient if entry.get("id") == conversation_id), None)
        if source is None:
            existing_links = list(
                await session.scalars(
                    select(Note)
                    .join(NoteConversationLink, NoteConversationLink.note_id == Note.id)
                    .where(
                        NoteConversationLink.conversation_id == conversation_id,
                        Note.id != note.id,
                        Note.workspace_id == workspace.id,
                    )
                )
            )
            for source_note in existing_links:
                source_owner = await session.get(User, source_note.created_by_user_id)
                source_parent = source_note.scope_folder_id or (
                    source_note.drive_parent_ids[0] if source_note.drive_parent_ids else None
                )
                if source_owner is None or source_parent is None:
                    continue
                source_token = await self.onboarding.get_drive_access_token(
                    session, user=source_owner
                )
                _, source_transcripts = await self.conversations.read_file(
                    source_token,
                    source_parent,
                    marker=CONVERSATION_FILE_MARKER,
                    target_id=source_note.id,
                )
                source = next(
                    (entry for entry in source_transcripts if entry.get("id") == conversation_id),
                    None,
                )
                if source is not None:
                    break
        destination = next((entry for entry in linked if entry.get("id") == conversation_id), None)
        conversation = await session.get(AiConversation, conversation_id)
        pending_by_approval = (
            dict(conversation.pending_transcript or {})
            if conversation is not None
            else None
        )
        pending = (
            pending_by_approval.get(approval_id)
            if pending_by_approval is not None and approval_id is not None
            else None
        )
        if pending:
            if destination is None:
                first_user_message = next(
                    (
                        entry.get("content", "")
                        for entry in pending
                        if isinstance(entry, dict) and entry.get("role") == "user"
                    ),
                    "",
                )
                destination = source or {
                    "id": conversation_id,
                    "title": str(first_user_message).strip()[:100]
                    or "Assistant conversation",
                    "created_at": utc_iso(conversation.created_at),
                    "updated_at": utc_iso(),
                    "messages": [],
                }
                linked.append(destination)
            messages = destination.setdefault("messages", [])
            if not isinstance(messages, list):
                raise WorkspaceContentError("Conversation transcript is malformed.")
            if not destination.get("title"):
                first_user_message = next(
                    (
                        entry.get("content", "")
                        for entry in pending
                        if isinstance(entry, dict) and entry.get("role") == "user"
                    ),
                    "",
                )
                destination["title"] = str(first_user_message).strip()[:100] or "Assistant conversation"
            staged = [
                {
                    "id": entry.get("id") or str(uuid4()),
                    "role": entry["role"],
                    "content": entry["content"],
                    "created_at": entry.get("created_at") or utc_iso(),
                }
                for entry in pending
                if isinstance(entry, dict)
                and isinstance(entry.get("role"), str)
                and isinstance(entry.get("content"), str)
            ]
            if staged:
                existing_ids = {
                    entry.get("id")
                    for entry in messages
                    if isinstance(entry, dict)
                }
                messages.extend(
                    entry for entry in staged if entry["id"] not in existing_ids
                )
                destination["updated_at"] = utc_iso()
                await self.conversations.write_file(
                    token, parent_id, marker=CONVERSATION_FILE_MARKER,
                    target_id=note.id, conversations=linked, item=linked_item,
                )
        if source is not None and destination is None:
            linked.append(source)
            await self.conversations.write_file(
                token, parent_id, marker=CONVERSATION_FILE_MARKER,
                target_id=note.id, conversations=linked, item=linked_item,
            )
            destination = source
        if source is not None and transient and destination is not None:
            transient = [entry for entry in transient if entry.get("id") != conversation_id]
            await self.conversations.write_file(
                token, root.drive_file_id, marker=TRANSIENT_FILE_MARKER,
                target_id=conversation_id, conversations=transient, item=transient_item,
            )
        link = await session.scalar(
            select(NoteConversationLink).where(
                NoteConversationLink.note_id == note.id,
                NoteConversationLink.conversation_id == conversation_id,
            )
        )
        if link is None:
            session.add(NoteConversationLink(note_id=note.id, conversation_id=conversation_id))
            await session.flush()
        if conversation is not None and pending_by_approval:
            settled_rejected_ids = set(
                await session.scalars(
                    select(ApprovalRequest.id)
                    .join(AiRun, AiRun.id == ApprovalRequest.ai_run_id)
                    .where(
                        AiRun.conversation_id == conversation_id,
                        ApprovalRequest.status == "rejected",
                    )
                )
            )
            if approval_id is not None:
                settled_rejected_ids.add(approval_id)
            for settled_id in settled_rejected_ids:
                pending_by_approval.pop(settled_id, None)
            conversation.pending_transcript = pending_by_approval or None

    async def get_note_update_grounding(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_id: str,
    ) -> NoteView:
        """Return the live raw note text for its latest indexed Drive revision."""
        note = await self._note(session, workspace.id, note_id, user_id=user.id)
        token, _ = await self._drive_context(session, user, workspace)
        item = await self.drive.get_item(token, note.drive_file_id)
        self._cache_drive_item(note, item)
        if item.trashed:
            raise WorkspaceItemNotFoundError("Note not found.")
        version = await session.scalar(
            select(NoteVersion)
            .where(NoteVersion.note_id == note.id)
            .order_by(NoteVersion.created_at.desc())
            .limit(1)
        )
        if version is None:
            raise WorkspaceContentError("This note has not been indexed yet.")
        extraction = await self._indexed_note_extraction(session, version)
        if extraction is None or extraction.extracted_text is None:
            raise WorkspaceContentError("This note has not been indexed yet.")
        if not version.drive_revision_id or item.revision_id != version.drive_revision_id:
            raise WorkspaceConflictError(
                "This note changed after its latest indexed revision. Wait for indexing to finish."
            )
        if item.mime_type == GOOGLE_DOCUMENT_MIME_TYPE:
            content = await self.drive.get_google_document_markdown(token, note.drive_file_id)
        else:
            raw = await self.drive.download(token, note.drive_file_id)
            try:
                content = raw.decode("utf-8")
            except UnicodeDecodeError as error:
                raise WorkspaceContentError("This file is not editable text.") from error
        logger.info(
            "Update grounding loaded raw note workspace_id=%s actor_email=%s note_id=%s",
            workspace.id,
            user.email.strip().casefold(),
            note.id,
        )
        return NoteView(
            id=note.id,
            drive_file_id=note.drive_file_id,
            name=item.name,
            mime_type=item.mime_type,
            parent_ids=item.parent_ids,
            trashed=item.trashed,
            modified_at=item.modified_at,
            revision_id=version.drive_revision_id,
            knowledge_scope=note.knowledge_scope,
            scope_folder_id=note.scope_folder_id,
            content=content,
            extraction_status="indexed",
            section_sources=version.section_sources,
        )

    async def update_note(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_id: str,
        content: str | None = None,
        name: str | None = None,
        expected_revision_id: str | None = None,
        section_sources: dict[str, list[str]] | None = None,
        operation_id: str | None = None,
    ) -> NoteView:
        note = await self._note(session, workspace.id, note_id, user_id=user.id)
        token, _ = await self._drive_context(session, user, workspace)
        item = await self.drive.get_item(token, note.drive_file_id)
        if item.trashed:
            raise WorkspaceItemNotFoundError("Note not found.")
        if expected_revision_id is not None and item.revision_id != expected_revision_id:
            raise WorkspaceConflictError(
                "The note changed; refresh it before updating."
            )
        if name is not None:
            item = await self.drive.update_metadata(
                token,
                item.id,
                name=self._clean_name(name, item.name) if name is not None else None,
            )
        persisted_content = content
        if content is not None:
            if note.is_app_created and item.mime_type == GOOGLE_DOCUMENT_MIME_TYPE:
                persisted_content = _strip_generated_source_citations(content)
            if item.mime_type == GOOGLE_DOCUMENT_MIME_TYPE:
                item = await self.drive.update_google_document(
                    token, item.id, content=persisted_content, operation_id=operation_id
                )
            else:
                if operation_id:
                    properties = dict(item.app_properties or {})
                    properties["ai_notes_operation_id"] = operation_id
                    item = await self.drive.update_metadata(
                        token, item.id, app_properties=properties
                    )
                item = await self.drive.update_content(
                    token,
                    item.id,
                    content=persisted_content.encode("utf-8"),
                    mime_type="text/markdown",
                )
            version = self._record_version(session, note, item, section_sources=section_sources)
            await session.flush()
            await self._verify_note_source(
                session, user=user, note=note, version=version, item=item,
                raw=await self._drive_item_content(token, item),
            )
        self._cache_drive_item(note, item)
        note.updated_at = datetime.now(UTC)
        await session.commit()
        self._log("Note update completed", workspace, user, note.id)
        return self._note_view(note, item, persisted_content)

    async def set_note_trashed(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_id: str,
    ) -> NoteView:
        note = await self._note(session, workspace.id, note_id, user_id=user.id)
        token, _ = await self._drive_context(session, user, workspace)
        item = await self.drive.update_metadata(token, note.drive_file_id, trashed=True)
        self._cache_drive_item(note, item)
        await session.commit()
        self._log("Note trash state changed", workspace, user, note.id)
        return self._note_view(note, item)

    async def sync(self, session: AsyncSession, *, user: User, workspace: Workspace) -> SyncResult:
        token, root = await self._drive_context(session, user, workspace)
        registered_scopes = {
            value.drive_folder_id: value
            for value in await session.scalars(
                select(KnowledgeScopeFolder).where(
                    KnowledgeScopeFolder.workspace_id == workspace.id
                )
            )
        }
        queue: list[tuple[str, str, str, str | None, bool]] = [
            (root.drive_file_id, "global", root.drive_file_id, None, False)
        ]
        items: list[DriveItem] = []
        item_scopes: dict[str, tuple[str, str, str | None]] = {}
        while queue:
            (
                parent_id,
                inherited_scope,
                inherited_folder_id,
                inherited_owner_id,
                parent_trashed,
            ) = queue.pop(0)
            children = await self.drive.list_children(token, parent_id, include_trashed=True)
            for listed_item in children:
                # Drive does not consistently mark descendants of a trashed folder as
                # individually trashed. Carry the ancestor state through the walk.
                item = replace(listed_item, trashed=listed_item.trashed or parent_trashed)
                items.append(item)
                configured = registered_scopes.get(item.id) if item.is_folder else None
                scope = (
                    configured.scope_type
                    if configured
                    else (
                        "folder"
                        if item.is_folder and parent_id == root.drive_file_id
                        else inherited_scope
                    )
                )
                folder_id = (
                    configured.drive_folder_id
                    if configured
                    else (
                        item.id
                        if item.is_folder and parent_id == root.drive_file_id
                        else inherited_folder_id
                    )
                )
                owner_id = configured.owner_user_id if configured else inherited_owner_id
                item_scopes[item.id] = (scope, folder_id, owner_id)
                if item.is_folder:
                    queue.append((item.id, scope, folder_id, owner_id, item.trashed))
        known_notes = {
            note.drive_file_id: note
            for note in await session.scalars(select(Note).where(Note.workspace_id == workspace.id))
        }
        known_attachments = {
            item.drive_file_id: item
            for item in await session.scalars(
                select(Attachment).where(Attachment.workspace_id == workspace.id)
            )
        }
        notes_added = attachments_added = notes_updated = attachments_updated = 0
        notes_to_index: list[tuple[Note, DriveItem, NoteVersion | None]] = []
        attachments_to_index: list[tuple[Attachment, DriveItem, bool]] = []
        for item in items:
            if is_conversation_file(item):
                continue
            if item.is_folder or item.name == RULES_FILE_NAME:
                if item.name == RULES_FILE_NAME:
                    existing_note = known_notes.get(item.id)
                    if existing_note is not None:
                        self._cache_drive_item(existing_note, item)
                    existing_attachment = known_attachments.get(item.id)
                    if existing_attachment is not None:
                        self._cache_drive_item(existing_attachment, item)
                continue
            existing_note = known_notes.get(item.id)
            if existing_note is not None and existing_note.is_app_created:
                scope, folder_id, _ = item_scopes[item.id]
                self._cache_drive_item(existing_note, item)
                existing_note.knowledge_scope = scope
                existing_note.scope_folder_id = folder_id
                existing_note.deleted_at = datetime.now(UTC) if item.trashed else None
                if not item.trashed and supports_ingestion_mime_type(item.mime_type):
                    version = await self._note_version(session, existing_note, item)
                    if version is None:
                        notes_to_index.append((existing_note, item, None))
                    else:
                        notes_to_index.append((existing_note, item, version))
                continue
            existing_attachment = known_attachments.get(item.id)
            if existing_attachment is not None:
                scope, folder_id, _ = item_scopes[item.id]
                self._cache_drive_item(existing_attachment, item)
                existing_attachment.knowledge_scope = scope
                existing_attachment.scope_folder_id = folder_id
                existing_attachment.deleted_at = datetime.now(UTC) if item.trashed else None
                if not item.trashed and supports_ingestion_mime_type(item.mime_type):
                    attachments_to_index.append((existing_attachment, item, False))
                continue
            if item.trashed:
                continue
            scope, folder_id, owner_id = item_scopes[item.id]
            attachment = Attachment(
                workspace_id=workspace.id,
                drive_file_id=item.id,
                created_by_user_id=owner_id or user.id,
                knowledge_scope=scope,
                scope_folder_id=folder_id,
                deleted_at=datetime.now(UTC) if item.trashed else None,
            )
            self._cache_drive_item(attachment, item)
            session.add(attachment)
            if not item.trashed and supports_ingestion_mime_type(item.mime_type):
                attachments_to_index.append((attachment, item, True))
            attachments_added += 1
        await session.flush()
        for note, item, existing_version in notes_to_index:
            previous_version = existing_version or await session.scalar(
                select(NoteVersion)
                .where(NoteVersion.note_id == note.id)
                .order_by(NoteVersion.created_at.desc(), NoteVersion.id.desc())
                .limit(1)
            )
            prior_checksum = previous_version.content_checksum if previous_version else None
            version = existing_version or self._record_version(session, note, item)
            source_raw = await self._drive_item_content(token, item)
            source_checksum = checksum(source_raw)
            await self._verify_note_source(
                session, user=user, note=note, version=version, item=item, raw=source_raw
            )
            if previous_version is not None and prior_checksum != source_checksum:
                notes_updated += 1
        for attachment, item, is_new in attachments_to_index:
            prior_checksum = attachment.content_checksum
            source_raw = await self._drive_item_content(token, item)
            source_checksum = checksum(source_raw)
            await self._verify_attachment_source(
                session, user=user, attachment=attachment, item=item, raw=source_raw
            )
            if not is_new and prior_checksum != source_checksum:
                attachments_updated += 1
        await session.commit()
        self._log("Drive synchronization completed", workspace, user, root.drive_file_id)
        await self.ensure_drive_change_subscription(session, user=user, workspace=workspace)
        return SyncResult(
            notes_added,
            attachments_added,
            notes_updated,
            attachments_updated,
            sum(not item.trashed for item in items),
        )

    async def ensure_drive_change_subscription(
        self, session: AsyncSession, *, user: User, workspace: Workspace
    ) -> bool:
        callback_url = self.onboarding.settings.drive_notification_callback_url
        if not callback_url:
            return False
        existing = await session.scalar(
            select(DriveChangeSubscription).where(
                DriveChangeSubscription.workspace_id == workspace.id
            )
        )
        now = datetime.now(UTC)
        expiration_at = existing.expiration_at if existing else None
        if expiration_at is not None and expiration_at.tzinfo is None:
            expiration_at = expiration_at.replace(tzinfo=UTC)
        if (
            existing
            and expiration_at
            and expiration_at > now + timedelta(hours=1)
        ):
            return True
        token = await self.onboarding.get_drive_access_token(session, user=user)
        requested_expiration = now + timedelta(
            seconds=min(self.onboarding.settings.drive_notification_renewal_seconds, 604_800)
        )
        channel_id = str(uuid4())
        channel_token = secrets.token_urlsafe(32)
        watch = await self.drive.watch_changes(
            token,
            page_token=await self.drive.get_start_change_token(token),
            channel_id=channel_id,
            callback_url=callback_url,
            channel_token=channel_token,
            expiration_at=requested_expiration,
        )
        if existing is None:
            existing = DriveChangeSubscription(
                workspace_id=workspace.id,
                user_id=user.id,
                channel_id=watch.channel_id,
                resource_id=watch.resource_id,
                channel_token=channel_token,
                expiration_at=watch.expiration_at,
            )
            session.add(existing)
        else:
            existing.user_id = user.id
            existing.channel_id = watch.channel_id
            existing.resource_id = watch.resource_id
            existing.channel_token = channel_token
            existing.expiration_at = watch.expiration_at
            # A fresh Drive channel starts its message sequence from scratch.
            # Queue a follow-up to cover changes around the channel handoff.
            coalesce_seconds = getattr(
                self.onboarding.settings, "drive_sync_coalesce_seconds", 300
            )
            existing.last_message_number = 0
            existing.processed_message_number = 0
            existing.next_sync_at = now + timedelta(seconds=coalesce_seconds)
        await session.commit()
        self._log("Drive change watch renewed", workspace, user, existing.id)
        return True

    async def handle_drive_change_notification(
        self,
        session: AsyncSession,
        *,
        channel_id: str | None,
        channel_token: str | None,
        resource_id: str | None,
        message_number: str | None,
    ) -> bool:
        if not channel_id or not channel_token or not resource_id:
            return False
        subscription = await session.scalar(
            select(DriveChangeSubscription)
            .where(DriveChangeSubscription.channel_id == channel_id)
            .with_for_update()
        )
        if (
            subscription is None
            or not secrets.compare_digest(subscription.channel_token, channel_token)
            or not secrets.compare_digest(subscription.resource_id, resource_id)
        ):
            return False
        try:
            message = int(message_number or "0")
        except ValueError:
            return False
        if message <= subscription.last_message_number:
            return True
        user = await session.get(User, subscription.user_id)
        workspace = await session.get(Workspace, subscription.workspace_id)
        if user is None or workspace is None:
            return False
        now = datetime.now(UTC)
        subscription.last_message_number = message
        coalesce_seconds = getattr(
            self.onboarding.settings, "drive_sync_coalesce_seconds", 300
        )
        # Coalesce a burst into a single sync, but do not keep pushing an already
        # pending deadline out when later notifications arrive.
        if subscription.next_sync_at is None:
            subscription.next_sync_at = now + timedelta(seconds=coalesce_seconds)
        await session.commit()
        self._log("Drive sync request queued", workspace, user, subscription.id)
        return True

    async def reindex_note(
        self, session: AsyncSession, *, user: User, workspace: Workspace, note_id: str
    ) -> NoteView:
        note = await self._note(session, workspace.id, note_id, user_id=user.id)
        token, _ = await self._drive_context(session, user, workspace)
        item = await self.drive.get_item(token, note.drive_file_id)
        if is_conversation_file(item):
            raise WorkspaceContentError("Conversation files cannot be reindexed.")
        if item.trashed:
            raise WorkspaceItemNotFoundError("Note is trashed.")
        if not supports_ingestion_mime_type(item.mime_type):
            raise WorkspaceContentError("This note type does not support extraction.")
        self._cache_drive_item(note, item)
        version = await self._note_version(session, note, item)
        if version is None:
            version = self._record_version(session, note, item)
            await session.flush()
        source_checksum = checksum(await self._drive_item_content(token, item))
        version.content_checksum = source_checksum
        job = await self.ingestion.enqueue(
            session,
            workspace_id=workspace.id,
            note_version_id=version.id,
            attachment_id=None,
            source_revision_id=version.drive_revision_id,
            mime_type=item.mime_type,
            source_checksum=source_checksum,
            ocr_tier=_user_ocr_tier(user),
        )
        await self.ingestion.requeue(session, job=job)
        await session.commit()
        self._log("Note reindex completed", workspace, user, note.id)
        view, _ = await self._note_with_extraction_status(session, note, item)
        return view

    async def reindex_attachment(
        self, session: AsyncSession, *, user: User, workspace: Workspace, attachment_id: str
    ) -> AttachmentView:
        attachment = await session.scalar(
            select(Attachment)
            .outerjoin(
                LegacyNoteAttachmentReference,
                LegacyNoteAttachmentReference.attachment_id == Attachment.id,
            )
            .where(
                Attachment.workspace_id == workspace.id,
                or_(
                    Attachment.id == attachment_id,
                    LegacyNoteAttachmentReference.legacy_note_id == attachment_id,
                ),
                or_(
                    Attachment.knowledge_scope != "personal",
                    Attachment.created_by_user_id == user.id,
                ),
            )
        )
        if attachment is None:
            raise WorkspaceItemNotFoundError("Attachment not found.")
        token, _ = await self._drive_context(session, user, workspace)
        item = await self.drive.get_item(token, attachment.drive_file_id)
        if is_conversation_file(item):
            raise WorkspaceContentError("Conversation files cannot be reindexed.")
        if item.trashed:
            raise WorkspaceItemNotFoundError("Attachment is trashed.")
        if not supports_ingestion_mime_type(item.mime_type):
            raise WorkspaceContentError("This attachment type does not support extraction.")
        self._cache_drive_item(attachment, item)
        source_checksum = checksum(await self._drive_item_content(token, item))
        attachment.content_checksum = source_checksum
        attachment.content_extraction_id = None
        attachment.content_revision_id = None
        job = await self.ingestion.enqueue(
            session,
            workspace_id=workspace.id,
            note_version_id=None,
            attachment_id=attachment.id,
            source_revision_id=self._item_revision(item, fallback=item.id),
            mime_type=item.mime_type,
            source_checksum=source_checksum,
            ocr_tier=_user_ocr_tier(user),
        )
        await self.ingestion.requeue(session, job=job)
        await session.commit()
        self._log("Attachment reindex completed", workspace, user, attachment.id)
        return await self._attachment_with_extraction_status(session, attachment, item)

    async def ensure_attachment_ingestion(
        self, session: AsyncSession, *, user: User, workspace: Workspace, attachment_id: str
    ) -> AttachmentView:
        """Ensure the live attachment revision has durable work without restarting active work."""
        view = await self.get_attachment(
            session, user=user, workspace=workspace, attachment_id=attachment_id
        )
        attachment = await session.get(Attachment, view.id)
        if attachment is None:
            raise WorkspaceItemNotFoundError("Attachment not found.")
        revision = self._item_revision(
            self._cached_drive_item(attachment, default_mime_type=view.mime_type),
            fallback=f"unknown:{attachment.drive_file_id}",
        )
        extraction = await self._indexed_attachment_extraction(
            session, attachment, revision, require_text=True
        )
        if extraction is not None:
            return view
        job = await session.scalar(
            select(ExtractionJob).where(
                ExtractionJob.workspace_id == workspace.id,
                ExtractionJob.attachment_id == view.id,
                ExtractionJob.source_revision_id == revision,
            ).order_by(ExtractionJob.created_at.desc()).limit(1)
        )
        if job is None or job.status not in {"pending", "extracting"}:
            return await self.reindex_attachment(
                session, user=user, workspace=workspace, attachment_id=attachment_id
            )
        return view

    async def ensure_note_ingestion(
        self, session: AsyncSession, *, user: User, workspace: Workspace, note_id: str
    ) -> NoteView:
        """Ensure the live note revision has durable work without restarting active work."""
        view = await self.get_note(session, user=user, workspace=workspace, note_id=note_id)
        note = await self._note(session, workspace.id, note_id, user_id=user.id)
        version = await self._note_version(
            session, note, self._cached_drive_item(note, default_mime_type="text/markdown")
        )
        if version is None:
            return await self.reindex_note(
                session, user=user, workspace=workspace, note_id=note_id
            )
        extraction = await self._indexed_note_extraction(
            session, version, require_text=True
        )
        if extraction is not None:
            return view
        job = await session.scalar(
            select(ExtractionJob).where(
                ExtractionJob.workspace_id == workspace.id,
                ExtractionJob.note_version_id == version.id,
                ExtractionJob.source_revision_id == version.drive_revision_id,
            ).order_by(ExtractionJob.created_at.desc()).limit(1)
        )
        if job is None or job.status not in {"pending", "extracting"}:
            return await self.reindex_note(
                session, user=user, workspace=workspace, note_id=note_id
            )
        return view

    async def operation_metrics(
        self, session: AsyncSession, *, user: User, workspace: Workspace
    ) -> OperationMetrics:
        rows = list(
            await session.execute(
                select(
                    ExtractionJob.status,
                    func.count(ExtractionJob.id),
                    func.coalesce(func.sum(ExtractionJob.attempt_count), 0),
                )
                .where(ExtractionJob.workspace_id == workspace.id)
                .group_by(ExtractionJob.status)
            )
        )
        counts = {str(status): int(count) for status, count, _ in rows}
        total_attempts = sum(int(attempts) for _, _, attempts in rows)
        metrics = OperationMetrics(
            total_jobs=sum(counts.values()),
            indexed_jobs=counts.get("indexed", 0),
            pending_jobs=counts.get("pending", 0),
            extracting_jobs=counts.get("extracting", 0),
            retryable_failures=counts.get("failed_retryable", 0),
            permanent_failures=counts.get("failed_permanent", 0),
            unsupported_jobs=counts.get("unsupported", 0),
            total_attempts=total_attempts,
        )
        self._log("Operation metrics inspected", workspace, user, workspace.id)
        return metrics

    async def list_folders(
        self, session: AsyncSession, *, user: User, workspace: Workspace
    ) -> list[DriveItem]:
        token, root = await self._drive_context(session, user, workspace)
        queue = [root.drive_file_id]
        folders: list[DriveItem] = []
        while queue:
            children = await self.drive.list_children(token, queue.pop(0))
            nested = [item for item in children if item.is_folder]
            folders.extend(nested)
            queue.extend(item.id for item in nested)
        return folders

    async def create_link(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        source_note_id: str,
        target_note_id: str,
        link_type: str = "related",
    ) -> NoteLink:
        if source_note_id == target_note_id:
            raise WorkspaceConflictError("A note cannot link to itself.")
        await self._note(session, workspace.id, source_note_id)
        await self._note(session, workspace.id, target_note_id)
        link = NoteLink(
            workspace_id=workspace.id,
            source_note_id=source_note_id,
            target_note_id=target_note_id,
            link_type=link_type,
        )
        session.add(link)
        try:
            await session.commit()
        except Exception as error:
            await session.rollback()
            raise WorkspaceConflictError("This note link already exists.") from error
        self._log("Note link creation completed", workspace, user, link.id)
        return link

    async def list_attachment_links(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        attachment_id: str,
    ) -> list[WorkspaceItemLink]:
        attachment = await session.scalar(
            select(Attachment)
            .outerjoin(
                LegacyNoteAttachmentReference,
                LegacyNoteAttachmentReference.attachment_id == Attachment.id,
            )
            .where(
                Attachment.workspace_id == workspace.id,
                or_(
                    Attachment.id == attachment_id,
                    LegacyNoteAttachmentReference.legacy_note_id == attachment_id,
                ),
                or_(
                    Attachment.knowledge_scope != "personal",
                    Attachment.created_by_user_id == user.id,
                ),
            )
        )
        if attachment is None:
            raise WorkspaceItemNotFoundError("Attachment not found.")
        attachment_id = attachment.id
        return list(
            await session.scalars(
                select(WorkspaceItemLink).where(
                    WorkspaceItemLink.workspace_id == workspace.id,
                    or_(
                        WorkspaceItemLink.source_attachment_id == attachment_id,
                        WorkspaceItemLink.target_attachment_id == attachment_id,
                    ),
                )
            )
        )

    async def list_links(
        self, session: AsyncSession, *, workspace: Workspace, note_id: str
    ) -> list[NoteLink | WorkspaceItemLink]:
        await self._note(session, workspace.id, note_id)
        legacy_links = list(
            await session.scalars(
                select(WorkspaceItemLink).where(
                    WorkspaceItemLink.workspace_id == workspace.id,
                    or_(
                        WorkspaceItemLink.source_note_id == note_id,
                        WorkspaceItemLink.target_note_id == note_id,
                    ),
                )
            )
        )
        return [
            *list(
                await session.scalars(
                    select(NoteLink).where(
                        NoteLink.workspace_id == workspace.id,
                        or_(
                            NoteLink.source_note_id == note_id,
                            NoteLink.target_note_id == note_id,
                        ),
                    )
                )
            ),
            *legacy_links,
        ]

    async def delete_link(
        self, session: AsyncSession, *, user: User, workspace: Workspace, link_id: str
    ) -> None:
        link = await session.scalar(
            select(NoteLink).where(NoteLink.id == link_id, NoteLink.workspace_id == workspace.id)
        )
        if link is None:
            link = await session.scalar(
                select(WorkspaceItemLink).where(
                    WorkspaceItemLink.id == link_id,
                    WorkspaceItemLink.workspace_id == workspace.id,
                )
            )
        if link is None:
            raise WorkspaceItemNotFoundError("Note link not found.")
        await session.delete(link)
        await session.commit()
        self._log("Note link deletion completed", workspace, user, link_id)

    async def _drive_context(
        self, session: AsyncSession, user: User, workspace: Workspace
    ) -> tuple[str, DriveRoot]:
        root = await session.scalar(select(DriveRoot).where(DriveRoot.workspace_id == workspace.id))
        token: str | None = None
        stale_root = False
        if root is None:
            await self.onboarding.provision_drive_root(session, user=user, workspace=workspace)
        else:
            token = await self.onboarding.get_drive_access_token(session, user=user)
            try:
                root_item = await self.drive.get_item(token, root.drive_file_id)
                stale_root = root_item.trashed or not root_item.is_folder
            except GoogleDriveError as error:
                if "(404)" not in str(error):
                    raise
                stale_root = True
            if stale_root:
                # The onboarding helper treats a stored row as authoritative. Delete it in
                # this transaction so that helper can discover or create an active root.
                await session.delete(root)
                await session.flush()
                await self.onboarding.provision_drive_root(
                    session, user=user, workspace=workspace
                )

        root = await session.scalar(select(DriveRoot).where(DriveRoot.workspace_id == workspace.id))
        if root is None:
            raise WorkspaceContentError("Google Drive root is not provisioned.")
        if token is None or stale_root:
            token = await self.onboarding.get_drive_access_token(session, user=user)
            root_item = await self.drive.get_item(token, root.drive_file_id)
            if root_item.trashed or not root_item.is_folder:
                raise WorkspaceContentError("Google Drive root is not available.")
        return token, root

    async def _scope_destination(
        self,
        session: AsyncSession,
        *,
        token: str,
        root: DriveRoot,
        user: User,
        workspace: Workspace,
        requested_scope: str | None,
    ) -> tuple[str, str]:
        if requested_scope is not None and requested_scope not in KNOWLEDGE_SCOPES:
            raise WorkspaceContentError("Knowledge scope must be personal, folder, or global.")
        scope = requested_scope or "personal"
        if scope == "folder":
            raise WorkspaceContentError("Folder-scoped content requires a destination folder.")
        if scope == "global":
            await self._require_global_editor(session, workspace=workspace, user=user)
            key, owner_id, name = "global", None, "Global Knowledge"
        else:
            key, owner_id, name = f"personal:{user.id}", user.id, "My Notes"
        # Approval requests can execute concurrently. Serialize the check/create pair across
        # API workers so two approvals cannot both create the same managed scope folder.
        await session.scalar(
            select(Workspace.id).where(Workspace.id == workspace.id).with_for_update()
        )
        existing = await session.scalar(
            select(KnowledgeScopeFolder).where(
                KnowledgeScopeFolder.workspace_id == workspace.id,
                KnowledgeScopeFolder.scope_key == key,
            )
        )
        if existing is not None:
            try:
                folder = await self.drive.get_item(token, existing.drive_folder_id)
                stale_folder = folder.trashed
            except GoogleDriveError as error:
                if "(404)" not in str(error):
                    raise
                stale_folder = True
            if stale_folder:
                self._log(
                    "Stale scope folder bypassed", workspace, user, existing.drive_folder_id
                )
                return root.drive_file_id, scope
            return existing.drive_folder_id, scope
        matching_folders = [
            item
            for item in await self.drive.list_children(token, root.drive_file_id)
            if item.is_folder and item.name == name and not item.trashed
        ]
        if len(matching_folders) > 1:
            raise WorkspaceConflictError(
                f"Multiple '{name}' folders exist in this workspace. Rename one before continuing."
            )
        if matching_folders:
            folder = matching_folders[0]
            session.add(
                KnowledgeScopeFolder(
                    workspace_id=workspace.id,
                    scope_key=key,
                    scope_type=scope,
                    drive_folder_id=folder.id,
                    owner_user_id=owner_id,
                )
            )
            await session.flush()
            self._log("Knowledge scope folder reused", workspace, user, folder.id)
            return folder.id, scope
        folder = await self.drive.create_folder(
            token, parent_id=root.drive_file_id, name=name
        )
        session.add(
            KnowledgeScopeFolder(
                workspace_id=workspace.id,
                scope_key=key,
                scope_type=scope,
                drive_folder_id=folder.id,
                owner_user_id=owner_id,
            )
        )
        await session.flush()
        self._log("Knowledge scope folder created", workspace, user, folder.id)
        return folder.id, scope

    @staticmethod
    async def _require_global_editor(
        session: AsyncSession, *, workspace: Workspace, user: User
    ) -> None:
        role = await session.scalar(
            select(WorkspaceMember.role).where(
                WorkspaceMember.workspace_id == workspace.id,
                WorkspaceMember.user_id == user.id,
            )
        )
        if role not in {"owner", "editor", "moderator"}:
            raise WorkspaceContentError("Global knowledge requires editor permission.")

    @staticmethod
    async def _note(
        session: AsyncSession,
        workspace_id: str,
        note_id: str,
        *,
        user_id: str | None = None,
    ) -> Note:
        filters = [Note.id == note_id, Note.workspace_id == workspace_id]
        if user_id is not None:
            filters.append(
                or_(Note.knowledge_scope != "personal", Note.created_by_user_id == user_id)
            )
        note = await session.scalar(
            select(Note).where(*filters)
        )
        if note is None:
            raise WorkspaceItemNotFoundError("Note not found.")
        return note

    @staticmethod
    def _record_version(
        session: AsyncSession,
        note: Note,
        item: DriveItem,
        *,
        section_sources: dict[str, list[str]] | None = None,
    ) -> NoteVersion:
        revision = WorkspaceService._item_revision(item, fallback=f"created:{note.id}")
        version = NoteVersion(
            note_id=note.id,
            drive_revision_id=revision,
            section_sources=section_sources,
        )
        session.add(version)
        return version

    @staticmethod
    def _item_revision(item: DriveItem, *, fallback: str) -> str:
        return item.revision_id or (item.modified_at.isoformat() if item.modified_at else fallback)

    @staticmethod
    def _cache_drive_item(note_or_attachment: Note | Attachment, item: DriveItem) -> None:
        note_or_attachment.drive_name = item.name
        note_or_attachment.drive_mime_type = item.mime_type
        note_or_attachment.drive_parent_ids = list(item.parent_ids)
        note_or_attachment.drive_trashed = item.trashed
        note_or_attachment.drive_modified_at = item.modified_at
        note_or_attachment.drive_revision_id = item.revision_id
        note_or_attachment.deleted_at = datetime.now(UTC) if item.trashed else None

    @staticmethod
    def _cached_drive_item(
        note_or_attachment: Note | Attachment, *, default_mime_type: str
    ) -> DriveItem:
        return DriveItem(
            id=note_or_attachment.drive_file_id,
            name=note_or_attachment.drive_name or note_or_attachment.drive_file_id,
            mime_type=note_or_attachment.drive_mime_type or default_mime_type,
            parent_ids=tuple(note_or_attachment.drive_parent_ids or ()),
            trashed=bool(note_or_attachment.drive_trashed or note_or_attachment.deleted_at),
            modified_at=note_or_attachment.drive_modified_at,
            revision_id=note_or_attachment.drive_revision_id,
        )

    async def _note_version(
        self, session: AsyncSession, note: Note, item: DriveItem
    ) -> NoteVersion | None:
        revision = self._item_revision(item, fallback=f"unknown:{note.drive_file_id}")
        return await session.scalar(
            select(NoteVersion).where(
                NoteVersion.note_id == note.id,
                NoteVersion.drive_revision_id == revision,
            )
        )

    @staticmethod
    async def _indexed_note_extraction(
        session: AsyncSession,
        version: NoteVersion,
        *,
        expected_revision: str | None = None,
        require_text: bool = False,
    ) -> ContentExtraction | None:
        revision = expected_revision or version.drive_revision_id
        if revision != version.drive_revision_id:
            return None
        if version.content_extraction_id:
            if version.content_checksum is None:
                return None
            filters = [
                ContentExtraction.id == version.content_extraction_id,
                ContentExtraction.source_checksum == version.content_checksum,
            ]
        elif version.content_checksum is None:
            filters = [
                ContentExtraction.note_version_id == version.id,
                ContentExtraction.source_revision_id == revision,
            ]
        else:
            return None
        filters.append(ContentExtraction.status == "indexed")
        if require_text:
            filters.append(ContentExtraction.extracted_text.is_not(None))
        return await session.scalar(select(ContentExtraction).where(*filters))

    @staticmethod
    async def _indexed_attachment_extraction(
        session: AsyncSession,
        attachment: Attachment,
        expected_revision: str,
        *,
        require_text: bool = False,
    ) -> ContentExtraction | None:
        if attachment.content_extraction_id:
            if (
                attachment.content_checksum is None
                or attachment.content_revision_id != expected_revision
            ):
                return None
            filters = [
                ContentExtraction.id == attachment.content_extraction_id,
                ContentExtraction.source_checksum == attachment.content_checksum,
            ]
        elif attachment.content_checksum is None:
            filters = [
                ContentExtraction.attachment_id == attachment.id,
                ContentExtraction.source_revision_id == expected_revision,
            ]
        else:
            return None
        filters.append(ContentExtraction.status == "indexed")
        if require_text:
            filters.append(ContentExtraction.extracted_text.is_not(None))
        return await session.scalar(select(ContentExtraction).where(*filters))

    @staticmethod
    async def _job_needs_retry(session: AsyncSession, *, note_version_id: str) -> bool:
        job = await session.scalar(
            select(ExtractionJob).where(ExtractionJob.note_version_id == note_version_id)
        )
        return job is None or job.status != "indexed"

    async def _drive_item_content(self, token: str, item: DriveItem) -> bytes:
        if item.mime_type == GOOGLE_DOCUMENT_MIME_TYPE:
            return (await self.drive.get_google_document_markdown(token, item.id)).encode("utf-8")
        return await self.drive.download(token, item.id)

    async def _verify_note_source(
        self, session: AsyncSession, *, user: User, note: Note,
        version: NoteVersion, item: DriveItem, raw: bytes,
    ) -> bool:
        indexed = await self._verify_source_content(
            session,
            user=user,
            source=version,
            workspace_id=note.workspace_id,
            source_revision_id=version.drive_revision_id,
            item=item,
            raw=raw,
        )
        if indexed:
            version.extraction_status = "indexed"
            return True
        version.content_extraction_id = None
        return False

    async def _verify_attachment_source(
        self, session: AsyncSession, *, user: User, attachment: Attachment,
        item: DriveItem, raw: bytes,
    ) -> bool:
        source_revision_id = self._item_revision(item, fallback=item.id)
        indexed = await self._verify_source_content(
            session,
            user=user,
            source=attachment,
            workspace_id=attachment.workspace_id,
            source_revision_id=source_revision_id,
            item=item,
            raw=raw,
        )
        if indexed:
            return True
        attachment.content_extraction_id = None
        attachment.content_revision_id = None

        return False

    async def _verify_source_content(
        self,
        session: AsyncSession,
        *,
        user: User,
        source: NoteVersion | Attachment,
        workspace_id: str,
        source_revision_id: str | None,
        item: DriveItem,
        raw: bytes,
    ) -> bool:
        source_checksum = checksum(raw)
        source.content_checksum = source_checksum
        await session.flush()
        ocr_tier = _user_ocr_tier(user)
        if isinstance(source, NoteVersion):
            note_version_id = source.id
            attachment_id = None
        else:
            note_version_id = None
            attachment_id = source.id
        if await self.ingestion.reuse_verified_content(
            session,
            workspace_id=workspace_id,
            note_version_id=note_version_id,
            attachment_id=attachment_id,
            source_revision_id=source_revision_id,
            mime_type=item.mime_type,
            extractor_version=self.ingestion.extractor_version_for(item.mime_type, ocr_tier),
            raw=raw,
        ):
            return True
        job = await self.ingestion.enqueue(
            session,
            workspace_id=workspace_id,
            note_version_id=note_version_id,
            attachment_id=attachment_id,
            source_revision_id=source_revision_id,
            mime_type=item.mime_type,
            source_checksum=source_checksum,
            ocr_tier=ocr_tier,
        )
        if job.status in {"indexed", "failed_retryable"}:
            await self.ingestion.requeue(session, job=job)
        return False

    async def _note_with_extraction_status(
        self,
        session: AsyncSession,
        note: Note,
        item: DriveItem,
        content: str | None = None,
        *,
        enqueue_mismatch: bool = False,
        user: User | None = None,
    ) -> tuple[NoteView, bool]:
        version = await self._note_version(session, note, item)
        enqueued = False
        if enqueue_mismatch and not item.trashed and supports_ingestion_mime_type(item.mime_type):
            revision = self._item_revision(item, fallback=f"unknown:{note.drive_file_id}")
            if version is None:
                version = self._record_version(session, note, item)
                await session.flush()
            extraction = await self._indexed_note_extraction(session, version, expected_revision=revision)
            if user is not None and (content is not None or extraction is None):
                raw = content.encode("utf-8") if content is not None else await self._drive_item_content(
                    await self.onboarding.get_drive_access_token(session, user=user), item
                )
                indexed = await self._verify_note_source(
                    session, user=user, note=note, version=version, item=item, raw=raw
                )
                enqueued = True
                if not indexed:
                    logger.info(
                        "Note content ingestion queued workspace_id=%s actor_email=%s note_id=%s",
                        note.workspace_id, user.email.strip().casefold(), note.id,
                    )
        job = (
            await session.scalar(
                select(ExtractionJob).where(ExtractionJob.note_version_id == version.id)
            )
            if version is not None
            else None
        )
        extraction = await self._indexed_note_extraction(session, version) if version else None
        return replace(
            self._note_view(note, item, content),
            extraction_status="indexed" if extraction is not None else self._extraction_status(item, job),
            extraction_error_code=job.error_code if job else None,
            section_sources=version.section_sources if version else None,
        ), enqueued

    async def _attachment_with_extraction_status(
        self, session: AsyncSession, attachment: Attachment, item: DriveItem
    ) -> AttachmentView:
        revision = self._item_revision(item, fallback=item.id)
        extraction = await self._indexed_attachment_extraction(session, attachment, revision)
        job = await session.scalar(
            select(ExtractionJob).where(
                ExtractionJob.attachment_id == attachment.id,
                ExtractionJob.source_revision_id == revision,
            )
        )
        return replace(
            self._attachment_view(attachment, item),
            extraction_status="indexed" if extraction is not None else self._extraction_status(item, job),
            extraction_error_code=job.error_code if job else None,
        )

    @staticmethod
    def _extraction_status(item: DriveItem, job: ExtractionJob | None) -> str:
        if item.trashed:
            return "trashed"
        if not supports_ingestion_mime_type(item.mime_type):
            return "unsupported"
        return job.status if job else "pending"

    @staticmethod
    def _note_view(note: Note, item: DriveItem, content: str | None = None) -> NoteView:
        return NoteView(
            id=note.id,
            drive_file_id=note.drive_file_id,
            name=item.name,
            mime_type=item.mime_type,
            parent_ids=item.parent_ids,
            trashed=item.trashed,
            modified_at=item.modified_at,
            revision_id=item.revision_id,
            knowledge_scope=note.knowledge_scope,
            scope_folder_id=note.scope_folder_id,
            content=content,
        )

    @staticmethod
    def _attachment_view(attachment: Attachment, item: DriveItem) -> AttachmentView:
        return AttachmentView(
            id=attachment.id,
            drive_file_id=attachment.drive_file_id,
            name=item.name,
            mime_type=item.mime_type,
            trashed=item.trashed,
            modified_at=item.modified_at,
            revision_id=item.revision_id,
            parent_ids=item.parent_ids,
            knowledge_scope=attachment.knowledge_scope,
            scope_folder_id=attachment.scope_folder_id,
        )

    @staticmethod
    def _clean_name(value: str | None, fallback: str) -> str:
        clean = (value or "").strip()
        if not clean:
            return fallback
        if "/" in clean or "\x00" in clean:
            raise WorkspaceContentError("Name contains unsupported characters.")
        return clean

    @classmethod
    def validate_note_name(cls, value: str | None) -> str:
        """Validate and normalize a proposed Google Docs note title."""
        name = cls._clean_name(value, "Untitled note")
        return name[:-3] if name.casefold().endswith(".md") else name

    @classmethod
    def _google_document_name(cls, value: str) -> str:
        return cls.validate_note_name(value)

    @staticmethod
    def _log(message: str, workspace: Workspace, user: User, item_id: str) -> None:
        logger.info(
            "%s household_id=%s workspace_id=%s actor_email=%s item_id=%s",
            message,
            workspace.id,
            workspace.id,
            user.email.strip().casefold(),
            item_id,
        )
