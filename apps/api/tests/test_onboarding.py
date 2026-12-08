from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.core.config import Settings
from ai_notes.db.models import Base, OAuthConnection
from ai_notes.integrations.google_drive import DriveFolder
from ai_notes.integrations.google_oauth import GoogleIdentity, GoogleTokens
from ai_notes.services.onboarding import (
    DRIVE_SCOPE,
    DriveRootConflictError,
    OnboardingError,
    OnboardingService,
    SignInCommand,
)

CLIENT_ID = "mobile-client.apps.googleusercontent.com"


class FakeOAuthGateway:
    def __init__(self, scopes: frozenset[str] | None = None) -> None:
        self.revoked_token: str | None = None
        self.scopes = scopes or frozenset({"openid", "email", DRIVE_SCOPE})

    async def exchange_code(self, **_: object) -> GoogleTokens:
        return GoogleTokens(
            access_token="google-access-token",
            refresh_token="google-refresh-token",
            expires_at=datetime.now(UTC) + timedelta(hours=1),
            scopes=self.scopes,
            id_token="signed-google-id-token",
        )

    async def verify_identity(self, *_: object) -> GoogleIdentity:
        return GoogleIdentity(
            subject="google-user-123",
            email="person@example.com",
            display_name="Example Person",
        )

    async def refresh(self, **_: object) -> GoogleTokens:
        raise AssertionError("Fresh access token should not be refreshed")

    async def revoke(self, token: str) -> None:
        self.revoked_token = token


class FakeDriveGateway:
    def __init__(self, candidates: list[DriveFolder] | None = None) -> None:
        self.candidates = candidates or []
        self.created = False

    async def find_root_candidates(self, access_token: str) -> list[DriveFolder]:
        assert access_token == "google-access-token"
        return self.candidates

    async def create_root(self, access_token: str) -> DriveFolder:
        assert access_token == "google-access-token"
        self.created = True
        return DriveFolder(
            id="drive-root-123",
            name="AI Notes",
            app_properties={"ai_notes_type": "root", "schema_version": "1"},
        )


@pytest.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


def make_service(
    drive: FakeDriveGateway | None = None,
    oauth: FakeOAuthGateway | None = None,
) -> OnboardingService:
    settings = Settings(
        _env_file=None,
        token_encryption_key=Fernet.generate_key().decode(),
        session_signing_key="test-signing-key-that-is-at-least-32-characters",
        google_oauth_clients={
            "ios": {
                "client_id": CLIENT_ID,
                "redirect_uri": "ai-notes://oauth/google",
            }
        },
    )
    return OnboardingService(
        settings=settings,
        oauth_gateway=oauth or FakeOAuthGateway(),  # type: ignore[arg-type]
        drive_gateway=drive or FakeDriveGateway(),  # type: ignore[arg-type]
    )


async def sign_in(service: OnboardingService, session: AsyncSession):
    return await service.sign_in(
        session,
        SignInCommand(
            authorization_code="authorization-code",
            code_verifier="v" * 64,
            redirect_uri="ai-notes://oauth/google",
            client_id=CLIENT_ID,
        ),
    )


@pytest.mark.anyio
async def test_sign_in_creates_personal_workspace_and_encrypts_tokens(
    db_session: AsyncSession,
) -> None:
    service = make_service()

    result = await sign_in(service, db_session)
    connection = await db_session.scalar(select(OAuthConnection))

    assert result.user.email == "person@example.com"
    assert result.session_token
    assert connection is not None
    assert connection.encrypted_access_token != "google-access-token"
    assert connection.encrypted_refresh_token != "google-refresh-token"
    assert service.cipher.decrypt(connection.encrypted_refresh_token) == "google-refresh-token"


@pytest.mark.anyio
async def test_sign_in_rejects_drive_file_only_scope(db_session: AsyncSession) -> None:
    oauth = FakeOAuthGateway(
        scopes=frozenset({"openid", "email", "https://www.googleapis.com/auth/drive.file"})
    )
    service = make_service(oauth=oauth)

    with pytest.raises(OnboardingError, match="Drive permission was not granted"):
        await sign_in(service, db_session)


@pytest.mark.anyio
async def test_drive_setup_creates_and_persists_app_owned_root(
    db_session: AsyncSession,
) -> None:
    drive = FakeDriveGateway()
    service = make_service(drive)
    signed_in = await sign_in(service, db_session)

    result = await service.provision_drive_root(
        db_session,
        user=signed_in.user,
        workspace=signed_in.workspace,
    )
    repeated = await service.provision_drive_root(
        db_session,
        user=signed_in.user,
        workspace=signed_in.workspace,
    )

    assert result.status == "created"
    assert result.drive_file_id == "drive-root-123"
    assert repeated.status == "existing"
    assert drive.created is True


@pytest.mark.anyio
async def test_drive_setup_rejects_visible_unmanaged_name_conflict(
    db_session: AsyncSession,
) -> None:
    drive = FakeDriveGateway([DriveFolder(id="foreign-folder", name="AI Notes", app_properties={})])
    service = make_service(drive)
    signed_in = await sign_in(service, db_session)

    with pytest.raises(DriveRootConflictError):
        await service.provision_drive_root(
            db_session,
            user=signed_in.user,
            workspace=signed_in.workspace,
        )

    assert drive.created is False
