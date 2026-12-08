import logging
from types import SimpleNamespace

import pytest

from ai_notes.mcp import server as mcp_server
from ai_notes.mcp.server import _log_mcp_tool, create_mcp_server
from ai_notes.core.config import Settings


@pytest.mark.parametrize(
    ("level", "status", "principal", "expected_context"),
    [
        (
            logging.INFO,
            "answered",
            type(
                "Principal",
                (),
                {
                    "workspace": type("Workspace", (), {"id": "household-17"})(),
                    "user": type("User", (), {"email": "  OWNER@Example.Test  "})(),
                },
            )(),
            "household_id=household-17 actor_email=owner@example.test",
        ),
        (logging.WARNING, "no_evidence", None, "scope=system operation_id=req-warning"),
    ],
)
def test_mcp_tool_logs_safe_status_and_identity_context(
    caplog: pytest.LogCaptureFixture,
    level: int,
    status: str,
    principal: object | None,
    expected_context: str,
) -> None:
    with caplog.at_level(logging.INFO, logger="ai_notes.mcp.server"):
        _log_mcp_tool(
            level,
            tool="ai_notes.ask_knowledge",
            status=status,
            request_id="req-warning" if principal is None else "req-success",
            principal=principal,
        )

    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert f"tool=ai_notes.ask_knowledge status={status}" in message
    assert "stage=tool_execute" in message
    assert expected_context in message
    if principal is None:
        assert "req-warning" in message
    else:
        assert "request_id=req-success" in message


def test_mcp_tool_failure_log_keeps_stack_without_exception_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_exception_text = "bearer-token-secret"
    try:
        raise RuntimeError(secret_exception_text)
    except RuntimeError as error:
        with caplog.at_level(logging.ERROR, logger="ai_notes.mcp.server"):
            _log_mcp_tool(
                logging.ERROR,
                tool="ai_notes.confirm_add_to_notes",
                status="failure",
                request_id="req-failure",
                exception=True,
                error=error,
            )

    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert "tool=ai_notes.confirm_add_to_notes status=failure" in message
    assert "scope=system operation_id=req-failure" in message
    assert "stack=" in message
    assert secret_exception_text not in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("answer_status", "expected_level"),
    [("answered", logging.INFO), ("no_evidence", logging.WARNING)],
)
async def test_ask_knowledge_logs_success_with_identity_and_without_payload(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    answer_status: str,
    expected_level: int,
) -> None:
    principal = SimpleNamespace(
        workspace=SimpleNamespace(id="household-42"),
        user=SimpleNamespace(email="  OWNER@Example.Test "),
    )

    class FakeSessionContext:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def commit(self) -> None:
            return None

    class FakePrincipalService:
        def __init__(self, *, settings):
            del settings

        async def from_auth0_claims(self, _session, _claims):
            return principal

    class FakeKnowledgeService:
        def __init__(self, *, assistant, answer_markers):
            del assistant, answer_markers

        async def answer(self, _session, **_kwargs):
            return SimpleNamespace(
                status=answer_status,
                origin="ai_notes.ask_knowledge",
                answer_id="answer-7",
                answer="a private answer",
                retrieval_strategy="qa_hybrid",
                citations=[],
            )

    settings = Settings(
        mcp_canonical_url="https://notes.example.test/mcp",
        mcp_auth0_issuer="https://tenant.example.test/",
        mcp_auth0_audience="https://notes.example.test/mcp",
        mcp_auth0_jwks_url="https://tenant.example.test/.well-known/jwks.json",
    )
    monkeypatch.setattr(mcp_server, "session_factory", FakeSessionContext)
    monkeypatch.setattr(mcp_server, "McpPrincipalService", FakePrincipalService)
    monkeypatch.setattr(mcp_server, "McpKnowledgeService", FakeKnowledgeService)
    monkeypatch.setattr(mcp_server, "McpKnowledgeAnswerMarkerService", lambda: object())
    monkeypatch.setattr(mcp_server, "get_assistant_service", lambda: object())
    monkeypatch.setattr(
        mcp_server,
        "get_access_token",
        lambda: SimpleNamespace(token="private-bearer-token", claims={}, scopes=["notes:read"]),
    )
    tool = create_mcp_server(settings)._tool_manager._tools["ask_knowledge"].fn

    with caplog.at_level(logging.INFO, logger="ai_notes.mcp.server"):
        result = await tool(
            question="private question content",
            ctx=SimpleNamespace(request_id="mcp-ask-7"),
        )

    assert result["status"] == answer_status
    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert f"tool=ai_notes.ask_knowledge status={answer_status}" in message
    assert caplog.records[0].levelno == expected_level
    assert "request_id=mcp-ask-7" in message
    assert "household_id=household-42 actor_email=owner@example.test" in message
    assert "private question content" not in caplog.text
    assert "a private answer" not in caplog.text
    assert "private-bearer-token" not in caplog.text


@pytest.mark.anyio
async def test_ask_knowledge_logs_unexpected_failure_and_reraises_without_exception_value(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_exception_text = "private-bearer-token"

    class FakeSessionContext:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    class FailingPrincipalService:
        def __init__(self, *, settings):
            del settings

        async def from_auth0_claims(self, _session, _claims):
            raise RuntimeError(secret_exception_text)

    settings = Settings(
        mcp_canonical_url="https://notes.example.test/mcp",
        mcp_auth0_issuer="https://tenant.example.test/",
        mcp_auth0_audience="https://notes.example.test/mcp",
        mcp_auth0_jwks_url="https://tenant.example.test/.well-known/jwks.json",
    )
    monkeypatch.setattr(mcp_server, "session_factory", FakeSessionContext)
    monkeypatch.setattr(mcp_server, "McpPrincipalService", FailingPrincipalService)
    monkeypatch.setattr(
        mcp_server,
        "get_access_token",
        lambda: SimpleNamespace(token="private-bearer-token", claims={}, scopes=["notes:read"]),
    )
    tool = create_mcp_server(settings)._tool_manager._tools["ask_knowledge"].fn

    with caplog.at_level(logging.ERROR, logger="ai_notes.mcp.server"):
        with pytest.raises(RuntimeError, match="private-bearer-token"):
            await tool(
                question="private question content",
                ctx=SimpleNamespace(request_id="mcp-fail-8"),
            )

    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert "tool=ai_notes.ask_knowledge status=unexpected_failure" in message
    assert "request_id=mcp-fail-8 scope=system operation_id=mcp-fail-8" in message
    assert caplog.records[0].levelno == logging.ERROR
    assert "private-bearer-token" not in caplog.text
    assert "private question content" not in caplog.text
