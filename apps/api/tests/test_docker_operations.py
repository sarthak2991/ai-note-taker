import pytest

from ai_notes.api import dependencies
from ai_notes.api.dependencies import AuthContext, require_docker_operator
from ai_notes.core.config import Settings
from ai_notes.db.models import User, Workspace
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
        compose_file="/srv/ai-note-taker/compose.production.yaml",
        project_directory="/srv/ai-note-taker",
        env_file="/srv/ai-note-taker/.env.production",
        allowed_services=frozenset({"api"}),
        timeout_seconds=30,
        runner=runner,
    )

    result = await service.perform(service="api", action="build")

    assert result.output == "built-image-id"
    assert commands == [[
        "docker", "compose", "--project-directory", "/srv/ai-note-taker", "--file",
        "/srv/ai-note-taker/compose.production.yaml", "--env-file",
        "/srv/ai-note-taker/.env.production", "build", "--quiet", "api",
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
        compose_file="/srv/ai-note-taker/compose.production.yaml",
        project_directory="/srv/ai-note-taker",
        env_file=None,
        allowed_services=frozenset({"api"}),
        timeout_seconds=30,
        runner=runner,
    )

    await service.perform(service="api", action="restart")

    assert commands == [[
        "docker", "compose", "--project-directory", "/srv/ai-note-taker", "--file",
        "/srv/ai-note-taker/compose.production.yaml", "up", "--detach", "--no-deps",
        "--force-recreate", "api",
    ]]
