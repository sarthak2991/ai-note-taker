import logging
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.db.models import (
    Attachment,
    DriveRoot,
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
)
from ai_notes.integrations.google_drive import DriveItem, GoogleDriveGateway
from ai_notes.services.onboarding import OnboardingService

logger = logging.getLogger(__name__)
TEXT_MIME_TYPES = {"text/plain", "text/markdown", "text/x-markdown"}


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
    content: str | None = None


@dataclass(frozen=True)
class SyncResult:
    notes_added: int
    attachments_added: int
    items_seen: int


def normalize_name(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).strip().casefold().split())


class WorkspaceService:
    def __init__(
        self,
        *,
        onboarding: OnboardingService,
        drive_gateway: GoogleDriveGateway | None = None,
    ) -> None:
        self.onboarding = onboarding
        self.drive = drive_gateway or onboarding.drive_gateway

    async def create_note(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        name: str,
        content: str,
        parent_id: str | None = None,
    ) -> NoteView:
        token, root = await self._drive_context(session, user, workspace)
        destination = parent_id or root.drive_file_id
        await self._require_folder_in_workspace(token, destination, root.drive_file_id)
        item = await self.drive.create_file(
            token,
            parent_id=destination,
            name=self._clean_name(name, "Untitled.md"),
            mime_type="text/markdown",
            content=content.encode("utf-8"),
        )
        note = Note(
            workspace_id=workspace.id,
            drive_file_id=item.id,
            created_by_user_id=user.id,
        )
        session.add(note)
        await session.flush()
        self._record_version(session, note, item)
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
    ) -> DriveItem:
        token, root = await self._drive_context(session, user, workspace)
        destination = parent_id or root.drive_file_id
        await self._require_folder_in_workspace(token, destination, root.drive_file_id)
        item = await self.drive.create_file(
            token,
            parent_id=destination,
            name=self._clean_name(name, "Upload"),
            mime_type=mime_type or "application/octet-stream",
            content=content,
        )
        session.add(
            Attachment(
                workspace_id=workspace.id,
                drive_file_id=item.id,
                created_by_user_id=user.id,
            )
        )
        await session.commit()
        self._log("File upload completed", workspace, user, item.id)
        return item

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
                .where(Note.workspace_id == workspace.id)
                .order_by(Note.updated_at.desc())
            )
        )
        result: list[NoteView] = []
        for note in notes:
            item = await self.drive.get_item(token, note.drive_file_id)
            note.deleted_at = datetime.now(UTC) if item.trashed else None
            if include_trashed or not item.trashed:
                result.append(self._note_view(note, item))
        await session.commit()
        return result

    async def get_note(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
        note_id: str,
    ) -> NoteView:
        note = await self._note(session, workspace.id, note_id)
        token, _ = await self._drive_context(session, user, workspace)
        item = await self.drive.get_item(token, note.drive_file_id)
        raw = await self.drive.download(token, note.drive_file_id)
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise WorkspaceContentError("This file is not editable text.") from error
        return self._note_view(note, item, content)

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
    ) -> NoteView:
        note = await self._note(session, workspace.id, note_id)
        token, root = await self._drive_context(session, user, workspace)
        item = await self.drive.get_item(token, note.drive_file_id)
        if parent_id is not None:
            await self._require_folder_in_workspace(token, parent_id, root.drive_file_id)
        if name is not None or parent_id is not None:
            item = await self.drive.update_metadata(
                token,
                item.id,
                name=self._clean_name(name, item.name) if name is not None else None,
                parent_id=parent_id,
                previous_parent_ids=item.parent_ids,
            )
        if content is not None:
            item = await self.drive.update_content(
                token,
                item.id,
                content=content.encode("utf-8"),
                mime_type="text/markdown",
            )
            self._record_version(session, note, item)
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
        note = await self._note(session, workspace.id, note_id)
        token, _ = await self._drive_context(session, user, workspace)
        item = await self.drive.update_metadata(token, note.drive_file_id, trashed=trashed)
        note.deleted_at = datetime.now(UTC) if trashed else None
        await session.commit()
        self._log("Note trash state changed", workspace, user, note.id)
        return self._note_view(note, item)

    async def sync(
        self, session: AsyncSession, *, user: User, workspace: Workspace
    ) -> SyncResult:
        token, root = await self._drive_context(session, user, workspace)
        queue = [root.drive_file_id]
        items: list[DriveItem] = []
        while queue:
            children = await self.drive.list_children(token, queue.pop(0), include_trashed=True)
            items.extend(children)
            queue.extend(item.id for item in children if item.is_folder and not item.trashed)
        known_notes = {
            note.drive_file_id
            for note in await session.scalars(select(Note).where(Note.workspace_id == workspace.id))
        }
        known_attachments = {
            item.drive_file_id
            for item in await session.scalars(
                select(Attachment).where(Attachment.workspace_id == workspace.id)
            )
        }
        notes_added = attachments_added = 0
        for item in items:
            if item.is_folder or item.id in known_notes or item.id in known_attachments:
                continue
            if item.mime_type in TEXT_MIME_TYPES:
                session.add(
                    Note(
                        workspace_id=workspace.id,
                        drive_file_id=item.id,
                        created_by_user_id=user.id,
                        deleted_at=datetime.now(UTC) if item.trashed else None,
                    )
                )
                notes_added += 1
            else:
                session.add(
                    Attachment(
                        workspace_id=workspace.id,
                        drive_file_id=item.id,
                        created_by_user_id=user.id,
                        deleted_at=datetime.now(UTC) if item.trashed else None,
                    )
                )
                attachments_added += 1
        await session.commit()
        self._log("Drive synchronization completed", workspace, user, root.drive_file_id)
        return SyncResult(notes_added, attachments_added, len(items))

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
            select(NoteLink).where(
                NoteLink.id == link_id, NoteLink.workspace_id == workspace.id
            )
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
        effect: str,
        instruction: str,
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
        await self._note(session, workspace.id, note_id)
        direct_ids = list(
            await session.scalars(
                select(NoteTopic.topic_id).where(NoteTopic.note_id == note_id)
            )
        )
        ancestor_ids: list[str] = []
        for topic_id in direct_ids:
            current = await self._topic(session, workspace.id, topic_id)
            chain: list[str] = []
            seen = {topic_id}
            while current.parent_topic_id and current.parent_topic_id not in seen:
                seen.add(current.parent_topic_id)
                chain.append(current.parent_topic_id)
                current = await self._topic(session, workspace.id, current.parent_topic_id)
            ancestor_ids.extend(reversed(chain))
        rules = list(
            await session.scalars(
                select(Rule).where(
                    Rule.workspace_id == workspace.id,
                    Rule.enabled.is_(True),
                    Rule.operation.in_([operation, "*"]),
                )
            )
        )
        scope_order = {value: index for index, value in enumerate(dict.fromkeys(ancestor_ids))}

        def rank(rule: Rule) -> tuple[int, int, int, datetime]:
            if rule.scope_type == "global":
                specificity, topic_order = 0, 0
            elif rule.scope_type == "topic" and rule.scope_id in ancestor_ids:
                specificity, topic_order = 1, scope_order.get(rule.scope_id or "", 0)
            elif rule.scope_type == "topic" and rule.scope_id in direct_ids:
                specificity, topic_order = 2, 0
            elif rule.scope_type == "note" and rule.scope_id == note_id:
                specificity, topic_order = 3, 0
            else:
                specificity, topic_order = 99, 0
            return specificity, topic_order, rule.priority, rule.created_at

        applicable = [rule for rule in rules if rank(rule)[0] != 99]
        applicable.sort(key=rank)
        denies = [rule for rule in applicable if rule.effect == "deny"]
        return denies + [rule for rule in applicable if rule.effect != "deny"]

    async def _drive_context(
        self, session: AsyncSession, user: User, workspace: Workspace
    ) -> tuple[str, DriveRoot]:
        root = await session.scalar(
            select(DriveRoot).where(DriveRoot.workspace_id == workspace.id)
        )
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

    @staticmethod
    async def _note(session: AsyncSession, workspace_id: str, note_id: str) -> Note:
        note = await session.scalar(
            select(Note).where(Note.id == note_id, Note.workspace_id == workspace_id)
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
        if scope_type == "topic" and scope_id:
            await self._topic(session, workspace_id, scope_id)
            return
        if scope_type == "note" and scope_id:
            await self._note(session, workspace_id, scope_id)
            return
        raise WorkspaceContentError("Rule scope must be global, topic, or note.")

    @staticmethod
    def _record_version(session: AsyncSession, note: Note, item: DriveItem) -> None:
        revision = item.revision_id or (
            item.modified_at.isoformat() if item.modified_at else f"created:{note.id}"
        )
        session.add(NoteVersion(note_id=note.id, drive_revision_id=revision))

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
            content=content,
        )

    @staticmethod
    def _clean_name(value: str | None, fallback: str) -> str:
        clean = (value or "").strip()
        if not clean:
            return fallback
        if "/" in clean or "\x00" in clean:
            raise WorkspaceContentError("Name contains unsupported characters.")
        return clean

    @staticmethod
    def _log(message: str, workspace: Workspace, user: User, item_id: str) -> None:
        logger.info(
            "%s workspace_id=%s actor_email=%s item_id=%s",
            message,
            workspace.id,
            user.email.strip().casefold(),
            item_id,
        )
