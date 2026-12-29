from datetime import UTC, date, datetime
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return str(uuid4())


class Base(DeclarativeBase):
    pass


class OperationalEvent(Base):
    """Privacy-safe operational request index for the internal support console."""

    __tablename__ = "operational_events"
    __table_args__ = (
        Index("ix_operational_events_created_at", "created_at"),
        Index("ix_operational_events_service_api_created", "service", "api_path", "created_at"),
        Index("ix_operational_events_actor_created", "actor_email", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    service: Mapped[str] = mapped_column(String(80), default="api")
    level: Mapped[str] = mapped_column(String(20), default="INFO")
    message: Mapped[str] = mapped_column(String(255))
    api_path: Mapped[str] = mapped_column(String(512))
    method: Mapped[str] = mapped_column(String(10))
    status_code: Mapped[int] = mapped_column(Integer)
    duration_ms: Mapped[int] = mapped_column(Integer)
    request_id: Mapped[str] = mapped_column(String(64), index=True)
    actor_email: Mapped[str | None] = mapped_column(String(320), index=True)


class DeploymentOperation(Base):
    """An allowlisted deployment request executed by the VM controller."""

    __tablename__ = "deployment_operations"
    __table_args__ = (Index("ix_deployment_operations_status_created", "status", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    service: Mapped[str] = mapped_column(String(80))
    action: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(20), default="queued")
    requested_by_email: Mapped[str] = mapped_column(String(320))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    message: Mapped[str] = mapped_column(String(255), default="Operation queued")


class DeploymentOperationEvent(Base):
    """Bounded status events for an individual deployment operation."""

    __tablename__ = "deployment_operation_events"
    __table_args__ = (
        Index("ix_deployment_operation_events_operation_created", "operation_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    operation_id: Mapped[str] = mapped_column(
        ForeignKey("deployment_operations.id", ondelete="CASCADE"), index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    status: Mapped[str] = mapped_column(String(20))
    message: Mapped[str] = mapped_column(String(255))


class User(Base):
    __tablename__ = "users"
    __table_args__ = (
        Index("ix_users_google_subject", "google_subject"),
        Index("ix_users_email", "email"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    google_subject: Mapped[str] = mapped_column(String(255), unique=True)
    email: Mapped[str] = mapped_column(String(320), unique=True)
    display_name: Mapped[str | None] = mapped_column(String(255))
    # Non-secret, user-owned execution preferences. Provider credentials remain
    # encrypted in AiProviderCredential rows.
    ai_preferences: Mapped[dict[str, object]] = mapped_column(JSON, default=dict, nullable=False)
    session_version: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class Workspace(Base):
    __tablename__ = "workspaces"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(255))
    default_create_instruction: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class WorkspaceMember(Base):
    __tablename__ = "workspace_members"
    __table_args__ = (UniqueConstraint("workspace_id", "user_id"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String(20), default="owner")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    workspace: Mapped[Workspace] = relationship()


class OAuthConnection(Base):
    __tablename__ = "oauth_connections"
    __table_args__ = (UniqueConstraint("user_id", "provider"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    provider: Mapped[str] = mapped_column(String(30), default="google")
    oauth_client_id: Mapped[str] = mapped_column(String(255))
    encrypted_access_token: Mapped[str] = mapped_column(Text)
    encrypted_refresh_token: Mapped[str] = mapped_column(Text)
    access_token_expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    scopes: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class AiProviderCredential(Base):
    """Optional user-owned provider credential, encrypted with the application key."""

    __tablename__ = "ai_provider_credentials"
    __table_args__ = (UniqueConstraint("user_id", "provider"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    provider: Mapped[str] = mapped_column(String(30))
    encrypted_api_key: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class ProviderQuotaLedger(Base):
    """Durable, per-credential provider quota and cooldown state; never stores API keys."""

    __tablename__ = "provider_quota_ledgers"
    __table_args__ = (
        UniqueConstraint(
            "provider", "credential_fingerprint", name="uq_provider_quota_ledger_key"
        ),
        Index("ix_provider_quota_ledgers_cooldown", "cooldown_until"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    provider: Mapped[str] = mapped_column(String(50))
    credential_fingerprint: Mapped[str] = mapped_column(String(64))
    minute_started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now
    )
    minute_tokens: Mapped[int] = mapped_column(Integer, default=0)
    minute_requests: Mapped[int] = mapped_column(Integer, default=0)
    quota_day: Mapped[date] = mapped_column(default=lambda: datetime.now(UTC).date())
    day_tokens: Mapped[int] = mapped_column(Integer, default=0)
    day_requests: Mapped[int] = mapped_column(Integer, default=0)
    consecutive_failures: Mapped[int] = mapped_column(Integer, default=0)
    cooldown_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class DriveRoot(Base):
    __tablename__ = "drive_roots"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), unique=True
    )
    drive_file_id: Mapped[str] = mapped_column(String(255), unique=True)
    name: Mapped[str] = mapped_column(String(255), default="AI Notes")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class KnowledgeScopeFolder(Base):
    """App-owned scope metadata for a Drive folder, without mirroring its contents."""

    __tablename__ = "knowledge_scope_folders"
    __table_args__ = (
        UniqueConstraint("workspace_id", "scope_key", name="uq_scope_folders_workspace_key"),
        UniqueConstraint(
            "workspace_id", "drive_folder_id", name="uq_scope_folders_workspace_drive"
        ),
        CheckConstraint(
            "scope_type IN ('personal', 'folder', 'global')",
            name="ck_scope_folders_type",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    scope_key: Mapped[str] = mapped_column(String(255))
    scope_type: Mapped[str] = mapped_column(String(20))
    drive_folder_id: Mapped[str] = mapped_column(String(255))
    owner_user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class DriveChangeSubscription(Base):
    """One durable Drive changes watch per workspace; never a metadata mirror."""

    __tablename__ = "drive_change_subscriptions"
    __table_args__ = (
        UniqueConstraint("workspace_id", name="uq_drive_change_subscriptions_workspace"),
        UniqueConstraint("channel_id", name="uq_drive_change_subscriptions_channel"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    channel_id: Mapped[str] = mapped_column(String(64))
    resource_id: Mapped[str] = mapped_column(String(255))
    channel_token: Mapped[str] = mapped_column(String(255))
    expiration_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # The received watermark is advanced by the lightweight webhook. The processed
    # watermark advances only after the scheduler finishes a successful sync.
    last_message_number: Mapped[int] = mapped_column(Integer, default=0)
    processed_message_number: Mapped[int] = mapped_column(Integer, default=0)
    next_sync_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    last_sync_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    sync_lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)
    sync_lease_token: Mapped[str | None] = mapped_column(String(36))
    sync_attempt_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class Note(Base):
    """App-owned note reference plus cached metadata refreshed by Drive reconciliation."""

    __tablename__ = "notes"
    __table_args__ = (
        UniqueConstraint("workspace_id", "drive_file_id", name="uq_notes_workspace_drive_file"),
        CheckConstraint(
            "knowledge_scope IN ('personal', 'folder', 'global')",
            name="ck_notes_knowledge_scope",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    drive_file_id: Mapped[str] = mapped_column(String(255))
    created_by_user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    is_app_created: Mapped[bool] = mapped_column(Boolean, default=True, server_default="1")
    knowledge_scope: Mapped[str] = mapped_column(String(20), default="personal", index=True)
    scope_folder_id: Mapped[str | None] = mapped_column(String(255), index=True)
    drive_name: Mapped[str | None] = mapped_column(String(255))
    drive_mime_type: Mapped[str | None] = mapped_column(String(255))
    drive_parent_ids: Mapped[list[str]] = mapped_column(
        JSON, default=list, server_default="[]", nullable=False
    )
    drive_trashed: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0")
    drive_modified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    drive_revision_id: Mapped[str | None] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class NoteVersion(Base):
    """Processing state for a specific Drive content revision."""

    __tablename__ = "note_versions"
    __table_args__ = (
        UniqueConstraint("note_id", "drive_revision_id", name="uq_note_versions_revision"),
        CheckConstraint(
            "(note_id IS NOT NULL AND attachment_id IS NULL) OR "
            "(note_id IS NULL AND attachment_id IS NOT NULL)",
            name="ck_note_versions_one_source",
        ),
        Index("ix_note_versions_note_created", "note_id", "created_at"),
        Index("ix_note_versions_attachment_created", "attachment_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    note_id: Mapped[str | None] = mapped_column(ForeignKey("notes.id", ondelete="CASCADE"))
    attachment_id: Mapped[str | None] = mapped_column(
        ForeignKey("attachments.id", ondelete="CASCADE"), index=True
    )
    drive_revision_id: Mapped[str] = mapped_column(String(255))
    content_checksum: Mapped[str | None] = mapped_column(String(128))
    content_extraction_id: Mapped[str | None] = mapped_column(String(36), index=True)
    section_sources: Mapped[dict[str, list[str]] | None] = mapped_column(JSON)
    extraction_status: Mapped[str] = mapped_column(String(30), default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class Attachment(Base):
    """Stable Drive attachment reference plus cached metadata refreshed by reconciliation."""

    __tablename__ = "attachments"
    __table_args__ = (
        UniqueConstraint(
            "workspace_id", "drive_file_id", name="uq_attachments_workspace_drive_file"
        ),
        CheckConstraint(
            "knowledge_scope IN ('personal', 'folder', 'global')",
            name="ck_attachments_knowledge_scope",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    note_id: Mapped[str | None] = mapped_column(
        ForeignKey("notes.id", ondelete="SET NULL"), index=True
    )
    drive_file_id: Mapped[str] = mapped_column(String(255))
    created_by_user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    knowledge_scope: Mapped[str] = mapped_column(String(20), default="personal", index=True)
    scope_folder_id: Mapped[str | None] = mapped_column(String(255), index=True)
    drive_name: Mapped[str | None] = mapped_column(String(255))
    drive_mime_type: Mapped[str | None] = mapped_column(String(255))
    drive_parent_ids: Mapped[list[str]] = mapped_column(
        JSON, default=list, server_default="[]", nullable=False
    )
    drive_trashed: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0")
    drive_modified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    drive_revision_id: Mapped[str | None] = mapped_column(String(255))
    content_checksum: Mapped[str | None] = mapped_column(String(128))
    content_revision_id: Mapped[str | None] = mapped_column(String(255))
    content_extraction_id: Mapped[str | None] = mapped_column(String(36), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class LegacyNoteAttachmentReference(Base):
    """Stable mapping for historical note IDs after their source becomes an attachment."""

    __tablename__ = "legacy_note_attachment_references"

    legacy_note_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    attachment_id: Mapped[str] = mapped_column(ForeignKey("attachments.id", ondelete="CASCADE"))
    attachment_created: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0")


class ContentExtraction(Base):
    """Derived text for one note revision or attachment, never original file bytes."""

    __tablename__ = "content_extractions"
    __table_args__ = (
        CheckConstraint(
            "(note_version_id IS NOT NULL AND attachment_id IS NULL) OR "
            "(note_version_id IS NULL AND attachment_id IS NOT NULL)",
            name="ck_content_extractions_one_source",
        ),
        Index(
            "ix_content_extractions_note_status_completed",
            "note_version_id",
            "status",
            "completed_at",
        ),
        Index(
            "ix_content_extractions_attachment_status_completed",
            "attachment_id",
            "status",
            "completed_at",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    note_version_id: Mapped[str | None] = mapped_column(
        ForeignKey("note_versions.id", ondelete="CASCADE"), index=True
    )
    attachment_id: Mapped[str | None] = mapped_column(
        ForeignKey("attachments.id", ondelete="CASCADE"), index=True
    )
    source_revision_id: Mapped[str | None] = mapped_column(String(255), index=True)
    source_checksum: Mapped[str | None] = mapped_column(String(128), index=True)
    source_mime_type: Mapped[str | None] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(30), default="pending")
    extracted_text: Mapped[str | None] = mapped_column(Text)
    section_map: Mapped[list[dict[str, object]] | None] = mapped_column(JSON)
    content_checksum: Mapped[str | None] = mapped_column(String(128))
    extractor_version: Mapped[str | None] = mapped_column(String(50))
    error_code: Mapped[str | None] = mapped_column(String(80))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class ExtractionJob(Base):
    """Durable, idempotent request to derive searchable text from a Drive revision."""

    __tablename__ = "extraction_jobs"
    __table_args__ = (
        CheckConstraint(
            "(note_version_id IS NOT NULL AND attachment_id IS NULL) OR "
            "(note_version_id IS NULL AND attachment_id IS NOT NULL)",
            name="ck_extraction_jobs_one_source",
        ),
        UniqueConstraint(
            "workspace_id",
            "source_key",
            "source_revision_id",
            "extractor_version",
            name="uq_extraction_jobs_source_revision_extractor",
        ),
        Index("ix_extraction_jobs_status_available_at", "status", "available_at"),
        Index("ix_extraction_jobs_note_status", "note_version_id", "status"),
        Index(
            "ix_extraction_jobs_attachment_revision_status",
            "attachment_id",
            "source_revision_id",
            "status",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    note_version_id: Mapped[str | None] = mapped_column(
        ForeignKey("note_versions.id", ondelete="CASCADE"), index=True
    )
    attachment_id: Mapped[str | None] = mapped_column(
        ForeignKey("attachments.id", ondelete="CASCADE"), index=True
    )
    source_key: Mapped[str] = mapped_column(String(80))
    source_revision_id: Mapped[str] = mapped_column(String(255))
    source_checksum: Mapped[str | None] = mapped_column(String(128), index=True)
    mime_type: Mapped[str] = mapped_column(String(255))
    extractor_version: Mapped[str] = mapped_column(String(80))
    status: Mapped[str] = mapped_column(String(30), default="pending", index=True)
    attempt_count: Mapped[int] = mapped_column(default=0)
    error_code: Mapped[str | None] = mapped_column(String(80))
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    claimed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class ContentChunk(Base):
    """Citation-aware, derived retrieval unit; it is never a Drive identifier."""

    __tablename__ = "content_chunks"
    __table_args__ = (
        UniqueConstraint(
            "content_extraction_id",
            "ordinal",
            "content_checksum",
            name="uq_content_chunks_ordinal_checksum",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    content_extraction_id: Mapped[str] = mapped_column(
        ForeignKey("content_extractions.id", ondelete="CASCADE"), index=True
    )
    ordinal: Mapped[int] = mapped_column()
    text: Mapped[str] = mapped_column(Text)
    section_path: Mapped[list[str] | None] = mapped_column(JSON)
    page_start: Mapped[int | None] = mapped_column()
    page_end: Mapped[int | None] = mapped_column()
    line_start: Mapped[int | None] = mapped_column()
    line_end: Mapped[int | None] = mapped_column()
    character_start: Mapped[int] = mapped_column()
    character_end: Mapped[int] = mapped_column()
    content_checksum: Mapped[str] = mapped_column(String(128))
    search_text: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class ContentEmbedding(Base):
    """Model-versioned embedding state. PostgreSQL migrations promote vector_data to pgvector."""

    __tablename__ = "content_embeddings"
    __table_args__ = (
        UniqueConstraint(
            "content_chunk_id",
            "model_name",
            "model_revision",
            "input_checksum",
            name="uq_content_embeddings_active_input",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    content_chunk_id: Mapped[str] = mapped_column(
        ForeignKey("content_chunks.id", ondelete="CASCADE"), index=True
    )
    model_name: Mapped[str] = mapped_column(String(120))
    model_revision: Mapped[str] = mapped_column(String(120))
    input_checksum: Mapped[str] = mapped_column(String(128))
    vector_data: Mapped[list[float] | None] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(30), default="pending")
    error_code: Mapped[str | None] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )


class ChunkCard(Base):
    """Revision-scoped card plus its model-versioned semantic description vector."""

    __tablename__ = "chunk_cards"
    __table_args__ = (
        UniqueConstraint(
            "content_chunk_id",
            "model_name",
            "model_revision",
            "input_checksum",
            name="uq_chunk_cards_active_input",
        ),
        Index("ix_chunk_cards_workspace_importance", "workspace_id", "importance"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(
        ForeignKey("workspaces.id", ondelete="CASCADE"), index=True
    )
    content_chunk_id: Mapped[str] = mapped_column(
        ForeignKey("content_chunks.id", ondelete="CASCADE"), index=True
    )
    model_name: Mapped[str] = mapped_column(String(120))
    model_revision: Mapped[str] = mapped_column(String(120))
    input_checksum: Mapped[str] = mapped_column(String(128))
    description: Mapped[str] = mapped_column(Text)
    document_title: Mapped[str] = mapped_column(String(400), default="")
    document_title_candidates: Mapped[list[str]] = mapped_column(JSON, default=list)
    section_topic: Mapped[str] = mapped_column(String(400), default="")
    has_equation: Mapped[bool] = mapped_column(default=False)
    has_table: Mapped[bool] = mapped_column(default=False)
    description_embedding_model_name: Mapped[str | None] = mapped_column(String(120))
    description_embedding_model_revision: Mapped[str | None] = mapped_column(String(120))
    description_embedding_input_checksum: Mapped[str | None] = mapped_column(String(128))
    description_vector_data: Mapped[list[float] | None] = mapped_column(JSON)
    importance: Mapped[str] = mapped_column(String(20))
    coverage_roles: Mapped[list[str]] = mapped_column(JSON, default=list)
    topics: Mapped[list[str]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class NoteLink(Base):
    __tablename__ = "note_links"
    __table_args__ = (
        UniqueConstraint(
            "source_note_id", "target_note_id", "link_type", name="uq_note_links_edge"
        ),
        CheckConstraint("source_note_id <> target_note_id", name="ck_note_links_not_self"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    source_note_id: Mapped[str] = mapped_column(ForeignKey("notes.id", ondelete="CASCADE"))
    target_note_id: Mapped[str] = mapped_column(ForeignKey("notes.id", ondelete="CASCADE"))
    link_type: Mapped[str] = mapped_column(String(30), default="related")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class WorkspaceItemLink(Base):
    """Preserved relationship whose endpoints may be notes or attachments."""

    __tablename__ = "workspace_item_links"
    __table_args__ = (
        CheckConstraint(
            "(source_note_id IS NOT NULL AND source_attachment_id IS NULL) OR "
            "(source_note_id IS NULL AND source_attachment_id IS NOT NULL)",
            name="ck_workspace_item_links_source",
        ),
        CheckConstraint(
            "(target_note_id IS NOT NULL AND target_attachment_id IS NULL) OR "
            "(target_note_id IS NULL AND target_attachment_id IS NOT NULL)",
            name="ck_workspace_item_links_target",
        ),
        CheckConstraint(
            "COALESCE(source_note_id, source_attachment_id) <> "
            "COALESCE(target_note_id, target_attachment_id)",
            name="ck_workspace_item_links_not_self",
        ),
        Index("ix_workspace_item_links_source_note", "source_note_id"),
        Index("ix_workspace_item_links_target_note", "target_note_id"),
        Index("ix_workspace_item_links_source_attachment", "source_attachment_id"),
        Index("ix_workspace_item_links_target_attachment", "target_attachment_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    source_note_id: Mapped[str | None] = mapped_column(ForeignKey("notes.id", ondelete="CASCADE"))
    source_attachment_id: Mapped[str | None] = mapped_column(
        ForeignKey("attachments.id", ondelete="CASCADE")
    )
    target_note_id: Mapped[str | None] = mapped_column(ForeignKey("notes.id", ondelete="CASCADE"))
    target_attachment_id: Mapped[str | None] = mapped_column(
        ForeignKey("attachments.id", ondelete="CASCADE")
    )
    link_type: Mapped[str] = mapped_column(String(30), default="related")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    @property
    def source_id(self) -> str:
        return self.source_note_id or self.source_attachment_id or ""

    @property
    def target_id(self) -> str:
        return self.target_note_id or self.target_attachment_id or ""


class WorkspaceItemConversationLink(Base):
    """Conversation provenance attached to a note or imported attachment."""

    __tablename__ = "workspace_item_conversation_links"
    __table_args__ = (
        CheckConstraint(
            "(note_id IS NOT NULL AND attachment_id IS NULL) OR "
            "(note_id IS NULL AND attachment_id IS NOT NULL)",
            name="ck_workspace_item_conversation_links_source",
        ),
        UniqueConstraint(
            "note_id", "attachment_id", "conversation_id",
            name="uq_workspace_item_conversation_links_edge",
        ),
        Index("ix_workspace_item_conversation_links_conversation", "conversation_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    note_id: Mapped[str | None] = mapped_column(ForeignKey("notes.id", ondelete="CASCADE"))
    attachment_id: Mapped[str | None] = mapped_column(
        ForeignKey("attachments.id", ondelete="CASCADE")
    )
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("ai_conversations.id", ondelete="CASCADE")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AiConversation(Base):
    __tablename__ = "ai_conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    created_by_user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )
    pending_transcript: Mapped[dict[str, list[dict[str, str]]] | None] = mapped_column(JSON)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AiRun(Base):
    __tablename__ = "ai_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    conversation_id: Mapped[str | None] = mapped_column(
        ForeignKey("ai_conversations.id", ondelete="SET NULL"), index=True
    )
    requested_by_user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    operation: Mapped[str] = mapped_column(String(30))
    status: Mapped[str] = mapped_column(String(30), default="pending")
    provider: Mapped[str | None] = mapped_column(String(50))
    model: Mapped[str | None] = mapped_column(String(100))
    input_references: Mapped[list[dict[str, object]] | None] = mapped_column(JSON)
    result_metadata: Mapped[dict[str, object] | None] = mapped_column(JSON)
    error_code: Mapped[str | None] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class NoteConversationLink(Base):
    """Durable provenance linking an approved assistant conversation to a note."""

    __tablename__ = "note_conversation_links"
    __table_args__ = (
        UniqueConstraint("note_id", "conversation_id", name="uq_note_conversation_links_edge"),
        Index("ix_note_conversation_links_conversation", "conversation_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    note_id: Mapped[str] = mapped_column(ForeignKey("notes.id", ondelete="CASCADE"))
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("ai_conversations.id", ondelete="CASCADE")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class AssistantRequestReplay(Base):
    """Durable owner-scoped replay record for a side-effecting assistant request."""

    __tablename__ = "assistant_request_replays"
    __table_args__ = (
        UniqueConstraint(
            "workspace_id", "requested_by_user_id", "idempotency_key_hash",
            name="uq_assistant_request_replays_owner_key",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    requested_by_user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    idempotency_key_hash: Mapped[str] = mapped_column(String(64))
    request_hash: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), default="processing")
    response_payload: Mapped[dict[str, object] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class LlmAuditRecord(Base):
    """Encrypted, short-lived request/response evidence for internal LLM debugging."""

    __tablename__ = "llm_audit_records"
    __table_args__ = (
        Index("ix_llm_audit_records_workspace_created", "workspace_id", "created_at"),
        Index("ix_llm_audit_records_run_attempt", "ai_run_id", "attempt_number"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    ai_run_id: Mapped[str] = mapped_column(ForeignKey("ai_runs.id", ondelete="CASCADE"))
    requested_by_user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    provider: Mapped[str] = mapped_column(String(50))
    model: Mapped[str] = mapped_column(String(100))
    attempt_number: Mapped[int] = mapped_column(Integer)
    validation: Mapped[dict[str, object]] = mapped_column(JSON)
    encrypted_request: Mapped[str | None] = mapped_column(Text)
    encrypted_response: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class McpAddSession(Base):
    """Short-lived encrypted host-supplied content; never an assistant conversation."""

    __tablename__ = "mcp_add_sessions"
    __table_args__ = (
        UniqueConstraint(
            "workspace_id", "requested_by_user_id", "idempotency_key_hash",
            name="uq_mcp_add_sessions_owner_idempotency",
        ),
        Index("ix_mcp_add_sessions_expiry", "status", "expires_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    requested_by_user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT")
    )
    status: Mapped[str] = mapped_column(String(20), default="active")
    encrypted_selected_content: Mapped[str | None] = mapped_column(Text)
    content_digest: Mapped[str] = mapped_column(String(64))
    idempotency_key_hash: Mapped[str] = mapped_column(String(64))
    item_count: Mapped[int] = mapped_column(Integer)
    character_count: Mapped[int] = mapped_column(Integer)
    browser_state_hash: Mapped[str] = mapped_column(String(64), unique=True)
    encrypted_browser_state: Mapped[str | None] = mapped_column(Text)
    confirmation_token_hash: Mapped[str | None] = mapped_column(String(64))
    confirmation_request_hash: Mapped[str | None] = mapped_column(String(64))
    confirmation_result: Mapped[dict[str, object] | None] = mapped_column(JSON)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class McpKnowledgeAnswerMarker(Base):
    """Owner-scoped marker used to reject one grounded MCP answer from note writes."""

    __tablename__ = "mcp_knowledge_answer_markers"
    __table_args__ = (
        Index("ix_mcp_knowledge_answer_markers_expiry", "status", "expires_at"),
        UniqueConstraint("answer_id", name="uq_mcp_knowledge_answer_markers_answer"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    requested_by_user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT")
    )
    answer_id: Mapped[str] = mapped_column(String(36))
    question_digest: Mapped[str] = mapped_column(String(64))
    answer_digest: Mapped[str] = mapped_column(String(64))
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    status: Mapped[str] = mapped_column(String(20), default="active")
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    consumed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class McpPersonalAccessToken(Base):
    """Revocable, hash-only token for hosts without OAuth support."""

    __tablename__ = "mcp_personal_access_tokens"
    __table_args__ = (
        UniqueConstraint("token_prefix", name="uq_mcp_personal_access_tokens_prefix"),
        Index("ix_mcp_personal_access_tokens_owner", "workspace_id", "requested_by_user_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    requested_by_user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE")
    )
    label: Mapped[str] = mapped_column(String(100))
    token_prefix: Mapped[str] = mapped_column(String(16))
    token_hash: Mapped[str] = mapped_column(String(64))
    scopes: Mapped[str] = mapped_column(String(255))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ApprovalRequest(Base):
    __tablename__ = "approval_requests"
    __table_args__ = (
        Index(
            "ix_approval_requests_status_expected_revision",
            "status",
            "expected_drive_revision_id",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    ai_run_id: Mapped[str | None] = mapped_column(
        ForeignKey("ai_runs.id", ondelete="SET NULL"), index=True
    )
    mcp_add_session_id: Mapped[str | None] = mapped_column(
        ForeignKey("mcp_add_sessions.id", ondelete="SET NULL"), index=True
    )
    requested_by_user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    status: Mapped[str] = mapped_column(String(30), default="pending")
    operation: Mapped[str] = mapped_column(String(30))
    target_type: Mapped[str] = mapped_column(String(30))
    target_id: Mapped[str] = mapped_column(String(255))
    expected_drive_revision_id: Mapped[str | None] = mapped_column(String(255))
    proposal: Mapped[dict[str, object]] = mapped_column(JSON)
    edited_proposal: Mapped[dict[str, object] | None] = mapped_column(JSON)
    edited_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    edited_by_user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT")
    )
    decided_by_user_id: Mapped[str | None] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_code: Mapped[str | None] = mapped_column(String(80))
    error_message: Mapped[str | None] = mapped_column(String(255))
    execution_id: Mapped[str | None] = mapped_column(
        ForeignKey("approval_executions.id", ondelete="SET NULL"), index=True
    )


class ApprovalExecution(Base):
    """Durable identity and outcome for one approval decision attempt."""

    __tablename__ = "approval_executions"
    __table_args__ = (
        Index("ix_approval_executions_workspace_status", "workspace_id", "status"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    workspace_id: Mapped[str] = mapped_column(ForeignKey("workspaces.id", ondelete="CASCADE"))
    requested_by_user_id: Mapped[str] = mapped_column(
        ForeignKey("users.id", ondelete="RESTRICT")
    )
    request_hash: Mapped[str] = mapped_column(String(64))
    reviewed_approval_ids: Mapped[list[str]] = mapped_column(JSON)
    selected_approval_ids: Mapped[list[str]] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(30), default="executing")
    target_note_id: Mapped[str | None] = mapped_column(String(36))
    drive_file_id: Mapped[str | None] = mapped_column(String(255))
    expected_content_hash: Mapped[str | None] = mapped_column(String(64))
    desired_content_hash: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_code: Mapped[str | None] = mapped_column(String(80))
