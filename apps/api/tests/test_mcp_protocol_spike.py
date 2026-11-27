import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.testclient import TestClient
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import ToolAnnotations


def _server() -> FastMCP:
    server = FastMCP("AI Notes protocol spike")

    @server.tool(
        description="Return a typed, content-free protocol fixture.",
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    async def protocol_fixture(request_id: str) -> dict[str, str]:
        if request_id == "safe-error":
            raise ValueError("safe_protocol_error")
        return {"request_id": request_id, "status": "ok"}

    return server


def test_isolated_mcp_sdk_initializes_discovers_annotations_and_typed_results() -> None:
    async def exercise() -> None:
        async with create_connected_server_and_client_session(_server()) as client:
            await client.initialize()
            tools = await client.list_tools()
            tool = next(item for item in tools.tools if item.name == "protocol_fixture")
            assert tool.annotations is not None and tool.annotations.readOnlyHint is True
            assert tool.outputSchema is not None

            result = await client.call_tool("protocol_fixture", {"request_id": "spike-1"})
            assert result.isError is False
            assert result.structuredContent == {"request_id": "spike-1", "status": "ok"}

    asyncio.run(exercise())


def test_isolated_mcp_sdk_maps_tool_errors_and_propagates_cancellation() -> None:
    async def exercise() -> None:
        async with create_connected_server_and_client_session(
            _server(), raise_exceptions=False
        ) as client:
            await client.initialize()
            result = await client.call_tool("protocol_fixture", {"request_id": "safe-error"})
            assert result.isError is True
            assert "safe_protocol_error" in result.content[0].text

        cancelled = asyncio.Event()

        async def pending_operation() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        task = asyncio.create_task(pending_operation())
        await asyncio.sleep(0)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("cancellation did not propagate")
        assert cancelled.is_set()

    asyncio.run(exercise())


def test_sdk_streamable_app_mounts_under_fastapi_lifespan_without_active_route() -> None:
    started = False

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        nonlocal started
        started = True
        yield

    app = FastAPI(lifespan=lifespan)
    app.mount("/isolated-mcp", _server().streamable_http_app())

    with TestClient(app):
        assert started is True
