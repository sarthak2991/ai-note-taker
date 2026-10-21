import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ai_notes.core.config import Settings
from ai_notes.core.security import SessionTokenService, TokenCipher
from ai_notes.db.models import DriveRoot, OAuthConnection, User, Workspace, WorkspaceMember
from ai_notes.integrations.google_drive import DriveFolder, GoogleDriveGateway
from ai_notes.integrations.google_oauth import GoogleOAuthGateway, GoogleTokens

logger = logging.getLogger(__name__)
DRIVE_FILE_SCOPE = "https://www.googleapis.com/auth/drive.file"


class OnboardingError(RuntimeError):
    pass


class OAuthConfigurationError(OnboardingError):
    pass


class DriveRootConflictError(OnboardingError):
    pass


class MissingRefreshTokenError(OnboardingError):
    pass


@dataclass(frozen=True)
class SignInCommand:
    authorization_code: str
    code_verifier: str
    redirect_uri: str
    client_id: str


@dataclass(frozen=True)
class SignInResult:
    session_token: str
    user: User
    workspace: Workspace


@dataclass(frozen=True)
class DriveRootResult:
    drive_file_id: str
    name: str
    status: str


class OnboardingService:
    def __init__(
        self,
        *,
        settings: Settings,
        oauth_gateway: GoogleOAuthGateway | None = None,
        drive_gateway: GoogleDriveGateway | None = None,
    ) -> None:
        self.settings = settings
        self.oauth_gateway = oauth_gateway or GoogleOAuthGateway()
        self.drive_gateway = drive_gateway or GoogleDriveGateway()
        encryption_key = (
            settings.token_encryption_key.get_secret_value()
            if settings.token_encryption_key
            else None
        )
        signing_key = (
            settings.session_signing_key.get_secret_value()
            if settings.session_signing_key
            else None
        )
        self.cipher = TokenCipher(encryption_key)
        self.sessions = SessionTokenService(signing_key)
        self._root_locks: dict[str, asyncio.Lock] = {}

    async def sign_in(self, session: AsyncSession, command: SignInCommand) -> SignInResult:
        if command.client_id not in self.settings.google_client_ids:
            raise OAuthConfigurationError("Google OAuth client is not allowed.")
        if command.redirect_uri not in self.settings.google_redirect_uris:
            raise OAuthConfigurationError("Google OAuth redirect URI is not allowed.")
        configured_secret = self.settings.google_client_secrets.get(command.client_id)
        tokens = await self.oauth_gateway.exchange_code(
            authorization_code=command.authorization_code,
            code_verifier=command.code_verifier,
            redirect_uri=command.redirect_uri,
            client_id=command.client_id,
            client_secret=configured_secret.get_secret_value() if configured_secret else None,
        )
        if not tokens.id_token:
            raise OnboardingError("Google did not return an identity token.")
        if DRIVE_FILE_SCOPE not in tokens.scopes:
            raise OnboardingError("Google Drive permission was not granted.")
        identity = await self.oauth_gateway.verify_identity(tokens.id_token, command.client_id)

        user = await session.scalar(select(User).where(User.google_subject == identity.subject))
        if user is None:
            email_owner = await session.scalar(select(User).where(User.email == identity.email))
            if email_owner is not None:
                raise OnboardingError("This email is already linked to another Google identity.")
            user = User(
                google_subject=identity.subject,
                email=identity.email,
                display_name=identity.display_name,
            )
            session.add(user)
            await session.flush()
        else:
            user.email = identity.email
            user.display_name = identity.display_name

        workspace = await self._get_or_create_personal_workspace(session, user)
        await self._store_connection(session, user, command.client_id, tokens)
        await session.commit()

        logger.info(
            "Google sign-in completed workspace_id=%s actor_email=%s",
            workspace.id,
            user.email,
        )
        return SignInResult(
            session_token=self.sessions.issue(user.id, user.session_version),
            user=user,
            workspace=workspace,
        )

    async def provision_drive_root(
        self, session: AsyncSession, *, user: User, workspace: Workspace
    ) -> DriveRootResult:
        lock = self._root_locks.setdefault(workspace.id, asyncio.Lock())
        async with lock:
            await session.scalar(
                select(Workspace).where(Workspace.id == workspace.id).with_for_update()
            )
            existing = await session.scalar(
                select(DriveRoot).where(DriveRoot.workspace_id == workspace.id)
            )
            if existing:
                return DriveRootResult(existing.drive_file_id, existing.name, "existing")

            connection = await self._get_connection(session, user.id)
            access_token = await self._valid_access_token(session, connection)
            candidates = await self.drive_gateway.find_root_candidates(access_token)
            root_folder = self._resolve_candidate(candidates)
            status = "existing"
            if root_folder is None:
                root_folder = await self.drive_gateway.create_root(access_token)
                status = "created"

            root = DriveRoot(
                workspace_id=workspace.id,
                drive_file_id=root_folder.id,
                name=root_folder.name,
            )
            session.add(root)
            await session.commit()
            logger.info(
                "Drive root setup completed workspace_id=%s actor_email=%s status=%s",
                workspace.id,
                user.email,
                status,
            )
            return DriveRootResult(root.drive_file_id, root.name, status)

    async def disconnect_google(
        self,
        session: AsyncSession,
        *,
        user: User,
        workspace: Workspace,
    ) -> None:
        connection = await self._get_connection(session, user.id)
        refresh_token = self.cipher.decrypt(connection.encrypted_refresh_token)
        try:
            await self.oauth_gateway.revoke(refresh_token)
        finally:
            await session.execute(
                delete(OAuthConnection).where(OAuthConnection.id == connection.id)
            )
            user.session_version += 1
            await session.commit()
        logger.info(
            "Google disconnect completed workspace_id=%s actor_email=%s",
            workspace.id,
            user.email,
        )

    async def get_drive_access_token(self, session: AsyncSession, *, user: User) -> str:
        """Return a valid provider token without exposing it beyond backend services."""
        connection = await self._get_connection(session, user.id)
        return await self._valid_access_token(session, connection)

    async def _get_or_create_personal_workspace(
        self, session: AsyncSession, user: User
    ) -> Workspace:
        workspace = await session.scalar(
            select(Workspace)
            .join(WorkspaceMember, WorkspaceMember.workspace_id == Workspace.id)
            .where(WorkspaceMember.user_id == user.id)
        )
        if workspace:
            return workspace
        workspace = Workspace(name=f"{user.display_name or user.email}'s Notes")
        session.add(workspace)
        await session.flush()
        session.add(WorkspaceMember(workspace_id=workspace.id, user_id=user.id, role="owner"))
        return workspace

    async def _store_connection(
        self, session: AsyncSession, user: User, client_id: str, tokens: GoogleTokens
    ) -> None:
        connection = await session.scalar(
            select(OAuthConnection).where(
                OAuthConnection.user_id == user.id,
                OAuthConnection.provider == "google",
            )
        )
        if connection is None and not tokens.refresh_token:
            raise MissingRefreshTokenError(
                "Google did not issue offline access. Revoke access and sign in again."
            )
        encrypted_refresh = (
            self.cipher.encrypt(tokens.refresh_token)
            if tokens.refresh_token
            else connection.encrypted_refresh_token
        )
        if connection is None:
            connection = OAuthConnection(
                user_id=user.id,
                provider="google",
                oauth_client_id=client_id,
                encrypted_access_token=self.cipher.encrypt(tokens.access_token),
                encrypted_refresh_token=encrypted_refresh,
                access_token_expires_at=tokens.expires_at,
                scopes=" ".join(sorted(tokens.scopes)),
            )
            session.add(connection)
            return
        connection.oauth_client_id = client_id
        connection.encrypted_access_token = self.cipher.encrypt(tokens.access_token)
        connection.encrypted_refresh_token = encrypted_refresh
        connection.access_token_expires_at = tokens.expires_at
        connection.scopes = " ".join(sorted(tokens.scopes))

    async def _valid_access_token(self, session: AsyncSession, connection: OAuthConnection) -> str:
        expires_at = connection.access_token_expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at > datetime.now(UTC):
            return self.cipher.decrypt(connection.encrypted_access_token)

        refresh_token = self.cipher.decrypt(connection.encrypted_refresh_token)
        configured_secret = self.settings.google_client_secrets.get(connection.oauth_client_id)
        tokens = await self.oauth_gateway.refresh(
            refresh_token=refresh_token,
            client_id=connection.oauth_client_id,
            client_secret=configured_secret.get_secret_value() if configured_secret else None,
        )
        connection.encrypted_access_token = self.cipher.encrypt(tokens.access_token)
        connection.access_token_expires_at = tokens.expires_at
        await session.commit()
        return tokens.access_token

    @staticmethod
    async def _get_connection(session: AsyncSession, user_id: str) -> OAuthConnection:
        connection = await session.scalar(
            select(OAuthConnection).where(
                OAuthConnection.user_id == user_id,
                OAuthConnection.provider == "google",
            )
        )
        if connection is None:
            raise OnboardingError("Google Drive is not connected.")
        return connection

    @staticmethod
    def _resolve_candidate(candidates: list[DriveFolder]) -> DriveFolder | None:
        app_roots = [candidate for candidate in candidates if candidate.is_ai_notes_root]
        unrecognized = [candidate for candidate in candidates if not candidate.is_ai_notes_root]
        if unrecognized or len(app_roots) > 1:
            raise DriveRootConflictError(
                "An ‘AI Notes’ folder already exists in Google Drive. "
                "A new folder cannot be created."
            )
        return app_roots[0] if app_roots else None
