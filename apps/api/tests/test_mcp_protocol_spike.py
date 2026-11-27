import asyncio

from fastapi import FastAPI
from fastapi.testclient import TestClient
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import ToolAnnotations

from ai_notes.main import create_lifespan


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


def test_mounted_streamable_http_app_starts_session_manager_with_api_lifespan() -> None:
    server = _server()
    server.settings.transport_security.allowed_hosts.append("testserver")
    app = FastAPI(lifespan=create_lifespan(server))
    app.mount("/isolated-mcp", server.streamable_http_app())

    with TestClient(app) as client:
        response = client.post(
            "/isolated-mcp/mcp",
            headers={"accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "1"},
                },
            },
        )

    assert response.status_code == 200
    assert '"protocolVersion":"2025-06-18"' in response.text
