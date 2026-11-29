import logging
import secrets
import unicodedata
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

from sqlalchemy import delete, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import (
    Attachment,
    ContentExtraction,
    DriveChangeSubscription,
    DriveRoot,
    ExtractionJob,
    KnowledgeScopeFolder,
    Note,
    NoteLink,
    NoteTag,
    NoteTopic,
    NoteVersion,
    Rule,
    Tag,
    Topic,
    User,
    Workspace,
    WorkspaceMember,
)
from ai_notes.integrations.google_drive import (
    GOOGLE_DOCUMENT_MIME_TYPE,
    DriveItem,
    GoogleDriveGateway,
)
from ai_notes.services.ingestion import (
    IngestionService,
    supports_ingestion_mime_type,
)
from ai_notes.services.onboarding import OnboardingService
from ai_notes.services.user_ai_preferences import DEFAULT_OCR_TIER, parse_user_ai_preferences

logger = logging.getLogger(__name__)
TEXT_MIME_TYPES = {"text/plain", "text/markdown", "text/x-markdown", GOOGLE_DOCUMENT_MIME_TYPE}
KNOWLEDGE_SCOPES = {"personal", "folder", "global"}


def _user_ocr_tier(user: User) -> str:
    return parse_user_ai_preferences(user.ai_preferences).ocr.tier or DEFAULT_OCR_TIER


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


@dataclass(frozen=True)
class NoteRevisionView:
    id: str
    modified_at: datetime | None
    expected_revision_id: str | None


@dataclass(frozen=True)
class AttachmentView:
    id: str
    drive_file_id: str
    name: str
    mime_type: str
    trashed: bool
    modified_at: datetime | None
    revision_id: str | None
    knowledge_scope: str = "personal"
    scope_folder_id: str | None = None
    extraction_status: str | None = None
    extraction_error_code: str | None = None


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


def normalize_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).strip().casefold().split())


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

    async def create_note(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        name: str,
        content: str,
        parent_id: str | None = None,
        knowledge_scope: str | None = None,
    ) -> NoteView:
        token, root = await self._drive_context(session, user, workspace)
        destination, resolved_scope = await self._scope_destination(
            session,
            token=token,
            root=root,
            user=user,
            workspace=workspace,
            parent_id=parent_id,
            requested_scope=knowledge_scope,
        )
        item = await self.drive.create_google_document(
            token,
            parent_id=destination,
            name=self._google_document_name(name),
            content=content,
        )
        note = Note(
            workspace_id=workspace.id,
            drive_file_id=item.id,
            created_by_user_id=user.id,
            is_app_created=True,
            knowledge_scope=resolved_scope,
            scope_folder_id=destination,
        )
        session.add(note)
        await session.flush()
        version = self._record_version(session, note, item)
        await session.flush()
        await self.ingestion.enqueue(
            session,
            workspace_id=workspace.id,
            note_version_id=version.id,
            attachment_id=None,
            source_revision_id=version.drive_revision_id,
            mime_type=item.mime_type,
            ocr_tier=_user_ocr_tier(user),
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
        parent_id: str | None = None,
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
            parent_id=parent_id,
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
        session.add(attachment)
        await session.flush()
        await self.ingestion.enqueue(
            session,
            workspace_id=workspace.id,
            note_version_id=None,
            attachment_id=attachment.id,
            source_revision_id=item.revision_id or item.id,
            mime_type=item.mime_type,
            ocr_tier=_user_ocr_tier(user),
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
        parent_id: str | None = None,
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
            parent_id=parent_id,
            requested_scope=knowledge_scope,
        )
        item = await self.drive.get_item(token, drive_file_id)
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

        if await self._attachment_revision_is_new(session, attachment, item):
            await self.ingestion.enqueue(
                session,
                workspace_id=workspace.id,
                note_version_id=None,
                attachment_id=attachment.id,
                source_revision_id=self._item_revision(item, fallback=item.id),
                mime_type=item.mime_type,
                ocr_tier=_user_ocr_tier(user),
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
        token, _ = await self._drive_context(session, user, workspace)
        notes = list(
            await session.scalars(
                select(Note)
                .where(
                    Note.workspace_id == workspace.id,
                    or_(Note.knowledge_scope != "personal", Note.created_by_user_id == user.id),
                )
                .order_by(Note.updated_at.desc())
            )
        )
        result: list[NoteView] = []
        for note in notes:
            item = await self.drive.get_item(token, note.drive_file_id)
            note.deleted_at = datetime.now(UTC) if item.trashed else None
            if include_trashed or not item.trashed:
                result.append(await self._note_with_extraction_status(session, note, item))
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
        token, _ = await self._drive_context(session, user, workspace)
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
            item = await self.drive.get_item(token, attachment.drive_file_id)
            attachment.deleted_at = datetime.now(UTC) if item.trashed else None
            if include_trashed or not item.trashed:
                result.append(
                    await self._attachment_with_extraction_status(session, attachment, item)
                )
        await session.commit()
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
            select(Attachment).where(
                Attachment.id == attachment_id,
                Attachment.workspace_id == workspace.id,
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
        attachment.deleted_at = datetime.now(UTC) if item.trashed else None
        await session.commit()
        if item.trashed:
            raise WorkspaceItemNotFoundError("Attachment is trashed.")
        return await self._attachment_with_extraction_status(session, attachment, item)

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
        if item.mime_type == GOOGLE_DOCUMENT_MIME_TYPE:
            content = await self.drive.get_google_document_markdown(token, note.drive_file_id)
        else:
            raw = await self.drive.download(token, note.drive_file_id)
            try:
                content = raw.decode("utf-8")
            except UnicodeDecodeError as error:
                raise WorkspaceContentError("This file is not editable text.") from error
        return await self._note_with_extraction_status(session, note, item, content)

    async def get_note_update_grounding(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_id: str,
    ) -> NoteView:
        """Return the latest indexed note text without a Drive read for update drafting."""
        note = await self._note(session, workspace.id, note_id, user_id=user.id)
        version = await session.scalar(
            select(NoteVersion)
            .where(NoteVersion.note_id == note.id)
            .order_by(NoteVersion.created_at.desc())
            .limit(1)
        )
        if version is None:
            raise WorkspaceContentError("This note has not been indexed yet.")
        extraction = await session.scalar(
            select(ContentExtraction).where(
                ContentExtraction.note_version_id == version.id,
                ContentExtraction.source_revision_id == version.drive_revision_id,
                ContentExtraction.status == "indexed",
            )
        )
        if extraction is None or extraction.extracted_text is None:
            raise WorkspaceContentError("This note has not been indexed yet.")
        return NoteView(
            id=note.id,
            drive_file_id=note.drive_file_id,
            name=note.drive_file_id,
            mime_type="text/markdown",
            parent_ids=(),
            trashed=False,
            modified_at=note.updated_at,
            revision_id=version.drive_revision_id,
            knowledge_scope=note.knowledge_scope,
            scope_folder_id=note.scope_folder_id,
            content=extraction.extracted_text,
            extraction_status="indexed",
        )

    async def list_note_revisions(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_id: str,
    ) -> list[NoteRevisionView]:
        note = await self._note(session, workspace.id, note_id, user_id=user.id)
        token, _ = await self._drive_context(session, user, workspace)
        item = await self.drive.get_item(token, note.drive_file_id)
        self._require_revertable_note(item)
        revisions = await self.drive.list_revisions(token, note.drive_file_id)
        # Drive returns the current content revision as well. It is not a revert target.
        return [
            NoteRevisionView(
                id=revision.id,
                modified_at=revision.modified_at,
                expected_revision_id=item.revision_id,
            )
            for revision in revisions[1:]
        ]

    async def revert_note_revision(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_id: str,
        revision_id: str,
        expected_revision_id: str,
    ) -> NoteView:
        note = await self._note(session, workspace.id, note_id, user_id=user.id)
        token, _ = await self._drive_context(session, user, workspace)
        item = await self.drive.get_item(token, note.drive_file_id)
        self._require_revertable_note(item)
        if item.revision_id != expected_revision_id:
            raise WorkspaceConflictError(
                "The note changed; refresh Drive history before reverting."
            )
        revisions = await self.drive.list_revisions(token, note.drive_file_id)
        if revision_id not in {revision.id for revision in revisions[1:]}:
            raise WorkspaceContentError("That Drive revision is not available to restore.")
        raw = await self.drive.download_revision(
            token, note.drive_file_id, revision_id, mime_type=item.mime_type
        )
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise WorkspaceContentError("That Drive revision is not editable text.") from error
        result = await self.update_note(
            session,
            user=user,
            workspace=workspace,
            note_id=note_id,
            content=content,
            expected_revision_id=expected_revision_id,
        )
        self._log("Note revision reverted", workspace, user, note.id)
        return result

    async def update_note(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_id: str,
        content: str | None = None,
        name: str | None = None,
        parent_id: str | None = None,
        expected_revision_id: str | None = None,
    ) -> NoteView:
        note = await self._note(session, workspace.id, note_id, user_id=user.id)
        token, root = await self._drive_context(session, user, workspace)
        item = await self.drive.get_item(token, note.drive_file_id)
        if expected_revision_id is not None and item.revision_id != expected_revision_id:
            raise WorkspaceConflictError(
                "The note changed; refresh Drive history before reverting."
            )
        if parent_id is not None:
            await self._require_folder_in_workspace(token, parent_id, root.drive_file_id)
            moved_scope, moved_scope_folder_id = await self._folder_scope(
                session,
                token=token,
                workspace_id=workspace.id,
                root_id=root.drive_file_id,
                folder_id=parent_id,
            )
            if moved_scope == "global":
                await self._require_global_editor(session, workspace=workspace, user=user)
        if name is not None or parent_id is not None:
            item = await self.drive.update_metadata(
                token,
                item.id,
                name=self._clean_name(name, item.name) if name is not None else None,
                parent_id=parent_id,
                previous_parent_ids=item.parent_ids,
            )
            if parent_id is not None:
                note.knowledge_scope = moved_scope
                note.scope_folder_id = moved_scope_folder_id
        if content is not None:
            if item.mime_type == GOOGLE_DOCUMENT_MIME_TYPE:
                item = await self.drive.update_google_document(token, item.id, content=content)
            else:
                item = await self.drive.update_content(
                    token,
                    item.id,
                    content=content.encode("utf-8"),
                    mime_type="text/markdown",
                )
            version = self._record_version(session, note, item)
            await session.flush()
            await self.ingestion.enqueue(
                session,
                workspace_id=workspace.id,
                note_version_id=version.id,
                attachment_id=None,
                source_revision_id=version.drive_revision_id,
                mime_type=item.mime_type,
                ocr_tier=_user_ocr_tier(user),
            )
        note.updated_at = datetime.now(UTC)
        await session.commit()
        self._log("Note update completed", workspace, user, note.id)
        return self._note_view(note, item, content)

    async def set_note_trashed(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_id: str,
        trashed: bool,
    ) -> NoteView:
        note = await self._note(session, workspace.id, note_id, user_id=user.id)
        token, _ = await self._drive_context(session, user, workspace)
        item = await self.drive.update_metadata(token, note.drive_file_id, trashed=trashed)
        note.deleted_at = datetime.now(UTC) if trashed else None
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
        queue: list[tuple[str, str, str, str | None]] = [
            (root.drive_file_id, "global", root.drive_file_id, None)
        ]
        items: list[DriveItem] = []
        item_scopes: dict[str, tuple[str, str, str | None]] = {}
        while queue:
            parent_id, inherited_scope, inherited_folder_id, inherited_owner_id = queue.pop(0)
            children = await self.drive.list_children(token, parent_id, include_trashed=True)
            items.extend(children)
            for item in children:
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
                if item.is_folder and not item.trashed:
                    queue.append((item.id, scope, folder_id, owner_id))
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
        attachments_to_index: list[tuple[Attachment, DriveItem]] = []
        for item in items:
            if item.is_folder:
                continue
            existing_note = known_notes.get(item.id)
            if existing_note is not None:
                scope, folder_id, _ = item_scopes[item.id]
                existing_note.knowledge_scope = scope
                existing_note.scope_folder_id = folder_id
                existing_note.deleted_at = datetime.now(UTC) if item.trashed else None
                if not item.trashed:
                    version = await self._note_version(session, existing_note, item)
                    if version is None:
                        notes_to_index.append((existing_note, item, None))
                        notes_updated += 1
                    elif await self._job_needs_retry(session, note_version_id=version.id):
                        notes_to_index.append((existing_note, item, version))
                continue
            existing_attachment = known_attachments.get(item.id)
            if existing_attachment is not None:
                scope, folder_id, _ = item_scopes[item.id]
                existing_attachment.knowledge_scope = scope
                existing_attachment.scope_folder_id = folder_id
                existing_attachment.deleted_at = datetime.now(UTC) if item.trashed else None
                if not item.trashed and await self._attachment_revision_is_new(
                    session, existing_attachment, item
                ):
                    attachments_to_index.append((existing_attachment, item))
                    attachments_updated += 1
                continue
            if item.mime_type in TEXT_MIME_TYPES:
                scope, folder_id, owner_id = item_scopes[item.id]
                note = Note(
                    workspace_id=workspace.id,
                    drive_file_id=item.id,
                    created_by_user_id=owner_id or user.id,
                    is_app_created=False,
                    knowledge_scope=scope,
                    scope_folder_id=folder_id,
                    deleted_at=datetime.now(UTC) if item.trashed else None,
                )
                session.add(note)
                if not item.trashed:
                    notes_to_index.append((note, item, None))
                notes_added += 1
            else:
                scope, folder_id, owner_id = item_scopes[item.id]
                attachment = Attachment(
                    workspace_id=workspace.id,
                    drive_file_id=item.id,
                    created_by_user_id=owner_id or user.id,
                    knowledge_scope=scope,
                    scope_folder_id=folder_id,
                    deleted_at=datetime.now(UTC) if item.trashed else None,
                )
                session.add(attachment)
                if not item.trashed:
                    attachments_to_index.append((attachment, item))
                attachments_added += 1
        await session.flush()
        for note, item, existing_version in notes_to_index:
            version = existing_version or self._record_version(session, note, item)
            await session.flush()
            await self.ingestion.enqueue(
                session,
                workspace_id=workspace.id,
                note_version_id=version.id,
                attachment_id=None,
                source_revision_id=version.drive_revision_id,
                mime_type=item.mime_type,
                ocr_tier=_user_ocr_tier(user),
            )
        for attachment, item in attachments_to_index:
            await self.ingestion.enqueue(
                session,
                workspace_id=workspace.id,
                note_version_id=None,
                attachment_id=attachment.id,
                source_revision_id=item.revision_id or item.id,
                mime_type=item.mime_type,
                ocr_tier=_user_ocr_tier(user),
            )
        await session.commit()
        self._log("Drive synchronization completed", workspace, user, root.drive_file_id)
        await self.ensure_drive_change_subscription(session, user=user, workspace=workspace)
        return SyncResult(
            notes_added,
            attachments_added,
            notes_updated,
            attachments_updated,
            len(items),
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
        if (
            existing
            and existing.expiration_at
            and existing.expiration_at > now + timedelta(hours=1)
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
            existing.last_message_number = 0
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
            select(DriveChangeSubscription).where(DriveChangeSubscription.channel_id == channel_id)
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
        await self.sync(session, user=user, workspace=workspace)
        subscription.last_message_number = message
        await session.commit()
        self._log("Drive change notification processed", workspace, user, subscription.id)
        return True

    async def reindex_note(
        self, session: AsyncSession, *, user: User, workspace: Workspace, note_id: str
    ) -> NoteView:
        note = await self._note(session, workspace.id, note_id, user_id=user.id)
        token, _ = await self._drive_context(session, user, workspace)
        item = await self.drive.get_item(token, note.drive_file_id)
        if item.trashed:
            raise WorkspaceItemNotFoundError("Note is trashed.")
        if not supports_ingestion_mime_type(item.mime_type):
            raise WorkspaceContentError("This note type does not support extraction.")
        version = await self._note_version(session, note, item)
        if version is None:
            version = self._record_version(session, note, item)
            await session.flush()
        job = await self.ingestion.enqueue(
            session,
            workspace_id=workspace.id,
            note_version_id=version.id,
            attachment_id=None,
            source_revision_id=version.drive_revision_id,
            mime_type=item.mime_type,
            ocr_tier=_user_ocr_tier(user),
        )
        await self.ingestion.requeue(session, job=job)
        await session.commit()
        self._log("Note reindex completed", workspace, user, note.id)
        return await self._note_with_extraction_status(session, note, item)

    async def reindex_attachment(
        self, session: AsyncSession, *, user: User, workspace: Workspace, attachment_id: str
    ) -> AttachmentView:
        attachment = await session.scalar(
            select(Attachment).where(
                Attachment.id == attachment_id,
                Attachment.workspace_id == workspace.id,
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
        if item.trashed:
            raise WorkspaceItemNotFoundError("Attachment is trashed.")
        if not supports_ingestion_mime_type(item.mime_type):
            raise WorkspaceContentError("This attachment type does not support extraction.")
        job = await self.ingestion.enqueue(
            session,
            workspace_id=workspace.id,
            note_version_id=None,
            attachment_id=attachment.id,
            source_revision_id=self._item_revision(item, fallback=item.id),
            mime_type=item.mime_type,
            ocr_tier=_user_ocr_tier(user),
        )
        await self.ingestion.requeue(session, job=job)
        await session.commit()
        self._log("Attachment reindex completed", workspace, user, attachment.id)
        return await self._attachment_with_extraction_status(session, attachment, item)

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

    async def create_folder(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        name: str,
        parent_id: str | None = None,
    ) -> DriveItem:
        token, root = await self._drive_context(session, user, workspace)
        destination = parent_id or root.drive_file_id
        await self._require_folder_in_workspace(token, destination, root.drive_file_id)
        item = await self.drive.create_folder(
            token, parent_id=destination, name=self._clean_name(name, "Untitled folder")
        )
        session.add(
            KnowledgeScopeFolder(
                workspace_id=workspace.id,
                scope_key=f"folder:{item.id}",
                scope_type="folder",
                drive_folder_id=item.id,
            )
        )
        await session.commit()
        self._log("Drive folder creation completed", workspace, user, item.id)
        return item

    async def update_folder(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        folder_id: str,
        name: str | None = None,
        parent_id: str | None = None,
        trashed: bool | None = None,
    ) -> DriveItem:
        token, root = await self._drive_context(session, user, workspace)
        folder = await self._require_folder_in_workspace(token, folder_id, root.drive_file_id)
        if folder.id == root.drive_file_id:
            raise WorkspaceConflictError("The AI Notes root cannot be changed here.")
        if parent_id is not None:
            await self._require_folder_in_workspace(token, parent_id, root.drive_file_id)
            if parent_id == folder_id:
                raise WorkspaceConflictError("A folder cannot contain itself.")
        item = await self.drive.update_metadata(
            token,
            folder_id,
            name=self._clean_name(name, folder.name) if name is not None else None,
            parent_id=parent_id,
            previous_parent_ids=folder.parent_ids,
            trashed=trashed,
        )
        self._log("Drive folder update completed", workspace, user, item.id)
        return item

    async def create_topic(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        name: str,
        parent_topic_id: str | None = None,
    ) -> Topic:
        clean = self._clean_name(name, "Untitled topic")
        if parent_topic_id:
            await self._topic(session, workspace.id, parent_topic_id)
        topic = Topic(
            workspace_id=workspace.id,
            parent_topic_id=parent_topic_id,
            name=clean,
            normalized_name=normalize_name(clean),
        )
        session.add(topic)
        try:
            await session.commit()
        except Exception as error:
            await session.rollback()
            raise WorkspaceConflictError("A topic with this name already exists.") from error
        self._log("Topic creation completed", workspace, user, topic.id)
        return topic

    async def list_topics(self, session: AsyncSession, workspace: Workspace) -> list[Topic]:
        return list(
            await session.scalars(
                select(Topic)
                .where(Topic.workspace_id == workspace.id, Topic.deleted_at.is_(None))
                .order_by(Topic.name)
            )
        )

    async def update_topic(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        topic_id: str,
        name: str | None = None,
        parent_topic_id: str | None = None,
        delete_topic: bool = False,
    ) -> Topic:
        topic = await self._topic(session, workspace.id, topic_id)
        if parent_topic_id is not None:
            if parent_topic_id == topic.id:
                raise WorkspaceConflictError("A topic cannot contain itself.")
            await self._topic(session, workspace.id, parent_topic_id)
            topic.parent_topic_id = parent_topic_id
        if name is not None:
            topic.name = self._clean_name(name, topic.name)
            topic.normalized_name = normalize_name(topic.name)
        if delete_topic:
            topic.deleted_at = datetime.now(UTC)
        topic.updated_at = datetime.now(UTC)
        await session.commit()
        self._log("Topic update completed", workspace, user, topic.id)
        return topic

    async def create_tag(
        self, session: AsyncSession, *, user: User, workspace: Workspace, name: str
    ) -> Tag:
        clean = self._clean_name(name, "tag")
        existing = await session.scalar(
            select(Tag).where(
                Tag.workspace_id == workspace.id,
                Tag.normalized_name == normalize_name(clean),
            )
        )
        if existing:
            if existing.deleted_at:
                existing.deleted_at = None
                await session.commit()
            return existing
        tag = Tag(workspace_id=workspace.id, name=clean, normalized_name=normalize_name(clean))
        session.add(tag)
        await session.commit()
        self._log("Tag creation completed", workspace, user, tag.id)
        return tag

    async def list_tags(self, session: AsyncSession, workspace: Workspace) -> list[Tag]:
        return list(
            await session.scalars(
                select(Tag)
                .where(Tag.workspace_id == workspace.id, Tag.deleted_at.is_(None))
                .order_by(Tag.name)
            )
        )

    async def delete_tag(
        self, session: AsyncSession, *, user: User, workspace: Workspace, tag_id: str
    ) -> None:
        tag = await self._tag(session, workspace.id, tag_id)
        tag.deleted_at = datetime.now(UTC)
        await session.commit()
        self._log("Tag deletion completed", workspace, user, tag.id)

    async def set_note_topics(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_id: str,
        topic_ids: list[str],
    ) -> None:
        await self._note(session, workspace.id, note_id)
        for topic_id in set(topic_ids):
            await self._topic(session, workspace.id, topic_id)
        await session.execute(delete(NoteTopic).where(NoteTopic.note_id == note_id))
        session.add_all(NoteTopic(note_id=note_id, topic_id=value) for value in set(topic_ids))
        await session.commit()
        self._log("Note topics assignment completed", workspace, user, note_id)

    async def set_note_tags(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_id: str,
        tag_ids: list[str],
    ) -> None:
        await self._note(session, workspace.id, note_id)
        for tag_id in set(tag_ids):
            await self._tag(session, workspace.id, tag_id)
        await session.execute(delete(NoteTag).where(NoteTag.note_id == note_id))
        session.add_all(NoteTag(note_id=note_id, tag_id=value) for value in set(tag_ids))
        await session.commit()
        self._log("Note tags assignment completed", workspace, user, note_id)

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

    async def list_links(
        self, session: AsyncSession, *, workspace: Workspace, note_id: str
    ) -> list[NoteLink]:
        await self._note(session, workspace.id, note_id)
        return list(
            await session.scalars(
                select(NoteLink).where(
                    NoteLink.workspace_id == workspace.id,
                    or_(
                        NoteLink.source_note_id == note_id,
                        NoteLink.target_note_id == note_id,
                    ),
                )
            )
        )

    async def delete_link(
        self, session: AsyncSession, *, user: User, workspace: Workspace, link_id: str
    ) -> None:
        link = await session.scalar(
            select(NoteLink).where(NoteLink.id == link_id, NoteLink.workspace_id == workspace.id)
        )
        if link is None:
            raise WorkspaceItemNotFoundError("Note link not found.")
        await session.delete(link)
        await session.commit()
        self._log("Note link deletion completed", workspace, user, link_id)

    async def create_rule(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        scope_type: str,
        scope_id: str | None,
        operation: str,
        instruction: str,
        effect: str = "instruction",
        priority: int = 0,
    ) -> Rule:
        await self._validate_rule_scope(session, workspace.id, scope_type, scope_id)
        if effect not in {"instruction", "allow", "deny"}:
            raise WorkspaceContentError("Rule effect must be instruction, allow, or deny.")
        rule = Rule(
            workspace_id=workspace.id,
            scope_type=scope_type,
            scope_id=scope_id,
            operation=operation,
            effect=effect,
            instruction=instruction.strip(),
            priority=priority,
            created_by_user_id=user.id,
        )
        session.add(rule)
        await session.commit()
        self._log("Rule creation completed", workspace, user, rule.id)
        return rule

    async def list_rules(self, session: AsyncSession, workspace: Workspace) -> list[Rule]:
        return list(
            await session.scalars(
                select(Rule)
                .where(Rule.workspace_id == workspace.id)
                .order_by(Rule.scope_type, Rule.priority, Rule.created_at)
            )
        )

    async def update_rule(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        rule_id: str,
        instruction: str | None = None,
        priority: int | None = None,
        enabled: bool | None = None,
    ) -> Rule:
        rule = await session.scalar(
            select(Rule).where(Rule.id == rule_id, Rule.workspace_id == workspace.id)
        )
        if rule is None:
            raise WorkspaceItemNotFoundError("Rule not found.")
        if instruction is not None:
            rule.instruction = instruction.strip()
        if priority is not None:
            rule.priority = priority
        if enabled is not None:
            rule.enabled = enabled
        rule.version += 1
        rule.updated_at = datetime.now(UTC)
        await session.commit()
        self._log("Rule update completed", workspace, user, rule.id)
        return rule

    async def delete_rule(
        self, session: AsyncSession, *, user: User, workspace: Workspace, rule_id: str
    ) -> None:
        rule = await session.scalar(
            select(Rule).where(Rule.id == rule_id, Rule.workspace_id == workspace.id)
        )
        if rule is None:
            raise WorkspaceItemNotFoundError("Rule not found.")
        await session.delete(rule)
        await session.commit()
        self._log("Rule deletion completed", workspace, user, rule_id)

    async def resolve_rules(
        self,
        session: AsyncSession,
        *,
        workspace: Workspace,
        note_id: str,
        operation: str,
    ) -> list[Rule]:
        note = await self._note(session, workspace.id, note_id)
        rules = list(
            await session.scalars(
                select(Rule).where(
                    Rule.workspace_id == workspace.id,
                    Rule.enabled.is_(True),
                    Rule.operation.in_([operation, "*"]),
                )
            )
        )
        def rank(rule: Rule) -> tuple[int, int, int, datetime]:
            if rule.scope_type == "global":
                specificity = 0
            elif (
                rule.scope_type == "folder"
                and note.knowledge_scope == "folder"
                and rule.scope_id == note.scope_folder_id
            ):
                specificity = 1
            elif rule.scope_type == "note" and rule.scope_id == note_id:
                specificity = 2
            else:
                specificity = 99
            return specificity, 0, rule.priority, rule.created_at

        applicable = [rule for rule in rules if rank(rule)[0] != 99]
        applicable.sort(key=rank)
        return applicable

    async def _drive_context(
        self, session: AsyncSession, user: User, workspace: Workspace
    ) -> tuple[str, DriveRoot]:
        root = await session.scalar(select(DriveRoot).where(DriveRoot.workspace_id == workspace.id))
        if root is None:
            raise WorkspaceContentError("Google Drive root is not provisioned.")
        token = await self.onboarding.get_drive_access_token(session, user=user)
        return token, root

    async def _require_folder_in_workspace(
        self, token: str, folder_id: str, root_id: str
    ) -> DriveItem:
        if folder_id == root_id:
            return DriveItem(
                root_id,
                "AI Notes",
                "application/vnd.google-apps.folder",
                (),
                False,
                None,
                None,
            )
        item = await self.drive.get_item(token, folder_id)
        if not item.is_folder:
            raise WorkspaceContentError("Destination is not a folder.")
        current = item
        visited = {folder_id}
        while current.parent_ids:
            if root_id in current.parent_ids:
                return item
            parent_id = current.parent_ids[0]
            if parent_id in visited:
                break
            visited.add(parent_id)
            current = await self.drive.get_item(token, parent_id)
        raise WorkspaceContentError("Folder is outside this workspace.")

    async def _scope_destination(
        self,
        session: AsyncSession,
        *,
        token: str,
        root: DriveRoot,
        user: User,
        workspace: Workspace,
        parent_id: str | None,
        requested_scope: str | None,
    ) -> tuple[str, str]:
        if requested_scope is not None and requested_scope not in KNOWLEDGE_SCOPES:
            raise WorkspaceContentError("Knowledge scope must be personal, folder, or global.")
        if parent_id is not None:
            await self._require_folder_in_workspace(token, parent_id, root.drive_file_id)
            inherited_scope, _ = await self._folder_scope(
                session,
                token=token,
                workspace_id=workspace.id,
                root_id=root.drive_file_id,
                folder_id=parent_id,
            )
            scope = requested_scope or inherited_scope
            if scope == "global":
                await self._require_global_editor(session, workspace=workspace, user=user)
            return parent_id, scope
        scope = requested_scope or "personal"
        if scope == "folder":
            raise WorkspaceContentError("Folder-scoped content requires a destination folder.")
        if scope == "global":
            await self._require_global_editor(session, workspace=workspace, user=user)
            key, owner_id, name = "global", None, "Global Knowledge"
        else:
            key, owner_id, name = f"personal:{user.id}", user.id, "My Notes"
        existing = await session.scalar(
            select(KnowledgeScopeFolder).where(
                KnowledgeScopeFolder.workspace_id == workspace.id,
                KnowledgeScopeFolder.scope_key == key,
            )
        )
        if existing is not None:
            return existing.drive_folder_id, scope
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

    async def _folder_scope(
        self,
        session: AsyncSession,
        *,
        token: str,
        workspace_id: str,
        root_id: str,
        folder_id: str,
    ) -> tuple[str, str]:
        if folder_id == root_id:
            return "global", root_id
        current_id = folder_id
        visited: set[str] = set()
        while current_id != root_id and current_id not in visited:
            visited.add(current_id)
            configured = await session.scalar(
                select(KnowledgeScopeFolder).where(
                    KnowledgeScopeFolder.workspace_id == workspace_id,
                    KnowledgeScopeFolder.drive_folder_id == current_id,
                )
            )
            if configured is not None:
                return configured.scope_type, configured.drive_folder_id
            item = await self.drive.get_item(token, current_id)
            if not item.parent_ids:
                break
            current_id = item.parent_ids[0]
        return "folder", folder_id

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
    async def _topic(session: AsyncSession, workspace_id: str, topic_id: str) -> Topic:
        topic = await session.scalar(
            select(Topic).where(
                Topic.id == topic_id,
                Topic.workspace_id == workspace_id,
                Topic.deleted_at.is_(None),
            )
        )
        if topic is None:
            raise WorkspaceItemNotFoundError("Topic not found.")
        return topic

    @staticmethod
    async def _tag(session: AsyncSession, workspace_id: str, tag_id: str) -> Tag:
        tag = await session.scalar(
            select(Tag).where(
                Tag.id == tag_id,
                Tag.workspace_id == workspace_id,
                Tag.deleted_at.is_(None),
            )
        )
        if tag is None:
            raise WorkspaceItemNotFoundError("Tag not found.")
        return tag

    async def _validate_rule_scope(
        self, session: AsyncSession, workspace_id: str, scope_type: str, scope_id: str | None
    ) -> None:
        if scope_type == "global" and scope_id is None:
            return
        if scope_type == "folder" and scope_id:
            folder = await session.scalar(
                select(KnowledgeScopeFolder).where(
                    KnowledgeScopeFolder.workspace_id == workspace_id,
                    KnowledgeScopeFolder.drive_folder_id == scope_id,
                    KnowledgeScopeFolder.scope_type == "folder",
                )
            )
            if folder is not None:
                return
            raise WorkspaceItemNotFoundError("Folder scope not found.")
        if scope_type == "note" and scope_id:
            await self._note(session, workspace_id, scope_id)
            return
        raise WorkspaceContentError("Rule scope must be global, folder, or note.")

    @staticmethod
    def _record_version(session: AsyncSession, note: Note, item: DriveItem) -> NoteVersion:
        revision = WorkspaceService._item_revision(item, fallback=f"created:{note.id}")
        version = NoteVersion(note_id=note.id, drive_revision_id=revision)
        session.add(version)
        return version

    @staticmethod
    def _item_revision(item: DriveItem, *, fallback: str) -> str:
        return item.revision_id or (item.modified_at.isoformat() if item.modified_at else fallback)

    @staticmethod
    def _require_revertable_note(item: DriveItem) -> None:
        if item.trashed:
            raise WorkspaceContentError("Restore the note before viewing Drive version history.")
        if item.mime_type not in TEXT_MIME_TYPES:
            raise WorkspaceContentError(
                "Drive version history is available only for editable text notes."
            )
        if item.revision_id is None:
            raise WorkspaceContentError("Drive cannot verify the current note version.")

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

    async def _attachment_revision_is_new(
        self, session: AsyncSession, attachment: Attachment, item: DriveItem
    ) -> bool:
        revision = self._item_revision(item, fallback=f"unknown:{attachment.drive_file_id}")
        job = await session.scalar(
            select(ExtractionJob).where(
                ExtractionJob.attachment_id == attachment.id,
                ExtractionJob.source_revision_id == revision,
            )
        )
        return job is None or job.status != "indexed"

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

    async def _note_with_extraction_status(
        self, session: AsyncSession, note: Note, item: DriveItem, content: str | None = None
    ) -> NoteView:
        version = await self._note_version(session, note, item)
        job = (
            await session.scalar(
                select(ExtractionJob).where(ExtractionJob.note_version_id == version.id)
            )
            if version is not None
            else None
        )
        return replace(
            self._note_view(note, item, content),
            extraction_status=self._extraction_status(item, job),
            extraction_error_code=job.error_code if job else None,
        )

    async def _attachment_with_extraction_status(
        self, session: AsyncSession, attachment: Attachment, item: DriveItem
    ) -> AttachmentView:
        revision = self._item_revision(item, fallback=item.id)
        job = await session.scalar(
            select(ExtractionJob).where(
                ExtractionJob.attachment_id == attachment.id,
                ExtractionJob.source_revision_id == revision,
            )
        )
        return replace(
            self._attachment_view(attachment, item),
            extraction_status=self._extraction_status(item, job),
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
    def _google_document_name(cls, value: str) -> str:
        name = cls._clean_name(value, "Untitled note")
        return name[:-3] if name.casefold().endswith(".md") else name

    @staticmethod
    def _log(message: str, workspace: Workspace, user: User, item_id: str) -> None:
        logger.info(
            "%s workspace_id=%s actor_email=%s item_id=%s",
            message,
            workspace.id,
            user.email.strip().casefold(),
            item_id,
        )
