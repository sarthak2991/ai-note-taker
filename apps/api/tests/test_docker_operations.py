import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.api import dependencies
from ai_notes.api.dependencies import AuthContext, require_docker_operator
from ai_notes.api.routes import docker_operations
from ai_notes.api.routes.docker_operations import (
    ControllerUpdateRequest,
    DockerOperationRequest,
    claim_docker_operation,
    finish_docker_operation,
    queue_docker_operation,
)
from ai_notes.core.config import Settings
from ai_notes.db.models import Base, DeploymentOperation, DeploymentOperationEvent, User, Workspace
from ai_notes.services.docker_operations import (
    DockerOperationsService,
    DockerOperationsUnavailableError,
)


@pytest.mark.anyio
async def test_docker_operator_access_requires_separate_allowlisted_email(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None, docker_operator_emails=["operator@example.com"])
    monkeypatch.setattr(dependencies, "get_settings", lambda: settings)
    allowed = AuthContext(
        user=User(email="Operator@Example.com", google_subject="operator"),
        workspace=Workspace(name="Operations"),
    )
    denied = AuthContext(
        user=User(email="person@example.com", google_subject="person"),
        workspace=Workspace(name="Personal"),
    )

    assert await require_docker_operator(allowed) is allowed
    with pytest.raises(Exception) as error:
        await require_docker_operator(denied)
    assert error.value.status_code == 403


@pytest.mark.anyio
async def test_docker_operations_use_fixed_compose_arguments_for_allowed_service() -> None:
    commands: list[list[str]] = []

    async def runner(command: list[str], _: float) -> tuple[int, str, str]:
        commands.append(command)
        return 0, "built-image-id", ""

    service = DockerOperationsService(
        compose_file="/home/ai-notes-controller/src/ai-note-taker/compose.production.yaml",
        project_directory="/home/ai-notes-controller/src/ai-note-taker",
        env_file="/home/ai-notes-controller/src/ai-note-taker/.env.production",
        allowed_services=frozenset({"api"}),
        timeout_seconds=30,
        runner=runner,
    )

    result = await service.perform(service="api", action="build")

    assert result.output == "built-image-id"
    assert commands == [[
        "docker", "compose", "--project-directory", "/home/ai-notes-controller/src/ai-note-taker", "--file",
        "/home/ai-notes-controller/src/ai-note-taker/compose.production.yaml", "--env-file",
        "/home/ai-notes-controller/src/ai-note-taker/.env.production", "build", "--quiet", "api",
    ]]


@pytest.mark.anyio
async def test_docker_operations_reject_unconfigured_or_non_allowlisted_services() -> None:
    service = DockerOperationsService(
        compose_file=None,
        project_directory=None,
        env_file=None,
        allowed_services=frozenset(),
        timeout_seconds=30,
    )
    with pytest.raises(DockerOperationsUnavailableError):
        await service.perform(service="api", action="restart")


@pytest.mark.anyio
async def test_restart_recreates_only_the_selected_service() -> None:
    commands: list[list[str]] = []

    async def runner(command: list[str], _: float) -> tuple[int, str, str]:
        commands.append(command)
        return 0, "api recreated", ""

    service = DockerOperationsService(
        compose_file="/home/ai-notes-controller/src/ai-note-taker/compose.production.yaml",
        project_directory="/home/ai-notes-controller/src/ai-note-taker",
        env_file=None,
        allowed_services=frozenset({"api"}),
        timeout_seconds=30,
        runner=runner,
    )

    await service.perform(service="api", action="restart")

    assert commands == [[
        "docker", "compose", "--project-directory", "/home/ai-notes-controller/src/ai-note-taker", "--file",
        "/home/ai-notes-controller/src/ai-note-taker/compose.production.yaml", "up", "--detach", "--no-deps",
        "--force-recreate", "api",
    ]]


@pytest.mark.anyio
async def test_queued_operation_is_claimed_and_emits_terminal_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    settings = Settings(_env_file=None, docker_allowed_services=["api"])
    monkeypatch.setattr(docker_operations, "get_settings", lambda: settings)
    async with factory() as session:
        user = User(email="operator@example.com", google_subject="operator")
        workspace = Workspace(name="Operations")
        session.add_all([user, workspace])
        await session.flush()
        queued = await queue_docker_operation(
            DockerOperationRequest(service="api", action="build"),
            AuthContext(user=user, workspace=workspace),
            session,
        )
        assert queued.status == "queued"
        claimed = await claim_docker_operation(None, session)
        assert claimed is not None and claimed.id == queued.id and claimed.status == "running"
        completed = await finish_docker_operation(
            queued.id,
            ControllerUpdateRequest(status="completed", message="Operation completed"),
            None,
            session,
        )
        assert completed.status == "completed"
        events = list(
            await session.scalars(
                select(DeploymentOperationEvent).order_by(
                    DeploymentOperationEvent.created_at
                )
            )
        )
        assert [event.status for event in events] == ["queued", "running", "completed"]
        assert await session.get(DeploymentOperation, queued.id) is not None
    await engine.dispose()


@pytest.mark.anyio
async def test_docker_event_stream_emits_safe_error_on_database_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingSession:
        async def __aenter__(self) -> "FailingSession":
            raise OperationalError("SELECT", {}, RuntimeError("database unavailable"))

        async def __aexit__(self, *_: object) -> None:
            return None

    class Request:
        headers = {"x-request-id": "stream-request"}

        async def is_disconnected(self) -> bool:
            return False

    monkeypatch.setattr(docker_operations, "session_factory", lambda: FailingSession())
    response = await docker_operations.stream_docker_operation_events("operation", None, Request())
    chunks = [chunk async for chunk in response.body_iterator]

    assert len(chunks) == 1
    assert "event: error" in chunks[0]
    assert '"code": "stream_unavailable"' in chunks[0]
    assert '"request_id": "stream-request"' in chunks[0]
