import pytest
from cryptography.fernet import Fernet

from ai_notes.core.security import TokenCipher
from ai_notes.db.models import AiRun, User, Workspace
from ai_notes.services.llm_audit import LlmAuditService


class RecordingSession:
    def __init__(self) -> None:
        self.records: list[object] = []

    def add(self, record: object) -> None:
        self.records.append(record)


@pytest.mark.anyio
async def test_llm_audit_does_not_persist_conversation_payloads() -> None:
    audit = LlmAuditService(enabled=True, cipher=TokenCipher(Fernet.generate_key().decode()))
    session = RecordingSession()
    workspace = Workspace(id="workspace", name="Workspace")
    user = User(id="user", google_subject="subject", email="owner@example.com")
    run = AiRun(
        id="run",
        workspace_id=workspace.id,
        requested_by_user_id=user.id,
        operation="create_note",
    )

    await audit.record_attempts(
        session,  # type: ignore[arg-type]
        workspace=workspace,
        user=user,
        run=run,
        attempts=[
            {
                "provider": "nvidia_nim",
                "model": "test-model",
                "request": {"messages": ["private prompt"], "headers": {"authorization": "secret"}},
                "response": {"choices": ["private response"]},
                "validation": {"status": "success"},
            }
        ],
    )

    assert session.records == []
