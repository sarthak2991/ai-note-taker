"""Small, allowlist-only bridge for Compose maintenance operations."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path


class DockerOperationsUnavailableError(RuntimeError):
    """Raised when the server has not explicitly enabled Docker control."""


class DockerOperationFailedError(RuntimeError):
    """Raised when Compose rejects an allowed maintenance operation."""


@dataclass(frozen=True)
class DockerOperationResult:
    service: str
    action: str
    output: str


Runner = Callable[[list[str], float], Awaitable[tuple[int, str, str]]]


async def _run_compose(command: list[str], timeout_seconds: float) -> tuple[int, str, str]:
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as error:
        raise DockerOperationsUnavailableError("Docker is not available on this server.") from error
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout_seconds)
    except TimeoutError:
        process.kill()
        await process.wait()
        raise DockerOperationFailedError("Docker operation timed out.") from None
    return process.returncode or 0, stdout.decode(errors="replace"), stderr.decode(errors="replace")


@dataclass(frozen=True)
class DockerOperationsService:
    """Runs two fixed Compose actions for configured services only."""

    compose_file: str | None
    project_directory: str | None
    env_file: str | None
    allowed_services: frozenset[str]
    timeout_seconds: int
    runner: Runner = _run_compose

    def compose_command(self) -> list[str]:
        if not self.compose_file or not self.project_directory or not self.allowed_services:
            raise DockerOperationsUnavailableError(
                "Docker operations are not configured on this server."
            )
        compose_file = Path(self.compose_file)
        project_directory = Path(self.project_directory)
        if not compose_file.is_absolute() or not project_directory.is_absolute():
            raise DockerOperationsUnavailableError("Docker paths must be absolute server paths.")
        command = [
            "docker",
            "compose",
            "--project-directory",
            str(project_directory),
            "--file",
            str(compose_file),
        ]
        if self.env_file:
            env_file = Path(self.env_file)
            if not env_file.is_absolute():
                raise DockerOperationsUnavailableError("Docker environment path must be absolute.")
            command.extend(["--env-file", str(env_file)])
        return command

    async def perform(self, *, service: str, action: str) -> DockerOperationResult:
        if service not in self.allowed_services:
            raise DockerOperationsUnavailableError(
                "Docker service is not enabled for this console."
            )
        command = self.compose_command()
        if action == "build":
            # Quiet mode keeps the web request bounded and avoids persisting build output.
            command.extend(["build", "--quiet", service])
        elif action == "restart":
            # Compose restart retains the existing container and therefore misses a
            # newly built image. Recreate only this allowlisted service instead.
            command.extend(["up", "--detach", "--no-deps", "--force-recreate", service])
        else:
            raise DockerOperationFailedError("Unsupported Docker operation.")
        returncode, stdout, stderr = await self.runner(command, self.timeout_seconds)
        output = (stdout or stderr).strip()
        if returncode:
            raise DockerOperationFailedError(output[-500:] or "Docker operation failed.")
        return DockerOperationResult(service=service, action=action, output=output[-500:])
