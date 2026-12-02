from datetime import UTC, datetime, timedelta
import json

import pytest
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool
from starlette.requests import Request

from ai_notes.api import dependencies
from ai_notes.api.dependencies import AuthContext, require_internal_log_viewer
from ai_notes.api.errors import public_http_exception_handler
from ai_notes.api.routes.assistant import _record_provider_failure
from ai_notes.api.routes.internal_logs import _filtered_events, get_ingestion_document
from ai_notes.core.config import Settings
from ai_notes.db.models import (
    Attachment,
    Base,
    ContentChunk,
    ContentEmbedding,
    ContentExtraction,
    ExtractionJob,
    OperationalEvent,
    User,
    Workspace,
)
from ai_notes.integrations.generative_ai import GenerativeAiError


@pytest.mark.anyio
async def test_public_error_handler_exposes_a_safe_cause_for_operational_events() -> None:
    request = Request({"type": "http", "method": "POST", "headers": [], "path": "/"})
    request.state.request_id = "request-502"

    response = await public_http_exception_handler(
        request, HTTPException(status_code=status.HTTP_502_BAD_GATEWAY)
    )

    assert response.status_code == status.HTTP_502_BAD_GATEWAY
    assert request.state.public_error_code == "upstream_unavailable"
    assert request.state.public_error_message == (
        "A connected service is unavailable. Try again shortly."
    )


@pytest.mark.anyio
async def test_public_error_handler_exposes_no_matching_evidence_message() -> None:
    request = Request({"type": "http", "method": "POST", "headers": [], "path": "/"})
    request.state.request_id = "request-no-evidence"

    response = await public_http_exception_handler(
        request,
        HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail={
                "code": "no_matching_evidence",
                "message": "internal wording is replaced by the safe public message",
            },
        ),
    )

    assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
    assert json.loads(response.body) == {
        "code": "no_matching_evidence",
        "message": "No matching indexed evidence was found. Re-index the source or select different sources.",
        "request_id": "request-no-evidence",
    }


def test_assistant_provider_failure_keeps_a_bounded_internal_log_message() -> None:
    request = Request({"type": "http", "method": "POST", "headers": [], "path": "/"})

    _record_provider_failure(
        request, GenerativeAiError("Groq request failed for all configured models.")
    )

    assert request.state.operational_message == (
        "Assistant provider failed: Groq request failed for all configured models."
    )


@pytest.mark.anyio
async def test_internal_log_queries_filter_and_sort_newest_first() -> None:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    now = datetime.now(UTC)
    async with factory() as session:
        session.add_all(
            [
                OperationalEvent(
                    created_at=now - timedelta(minutes=2),
                    service="api",
                    level="INFO",
                    message="HTTP request completed",
                    api_path="/api/v1/notes",
                    method="GET",
                    status_code=200,
                    duration_ms=12,
                    request_id="old",
                    actor_email="person@example.com",
                ),
                OperationalEvent(
                    created_at=now - timedelta(minutes=1),
                    service="api",
                    level="WARNING",
                    message="HTTP request completed",
                    api_path="/api/v1/notes",
                    method="POST",
                    status_code=422,
                    duration_ms=24,
                    request_id="new",
                    actor_email="person@example.com",
                ),
            ]
        )
        await session.commit()
        events = (
            await session.scalars(
                _filtered_events(
                    service="api",
                    api_path="/api/v1/notes",
                    level=None,
                    method=None,
                    status_min=400,
                    status_max=None,
                    actor_email=None,
                    request_id=None,
                    search=None,
                    from_at=None,
                    to_at=None,
                ).order_by(OperationalEvent.created_at.desc())
            )
        ).all()

    assert [event.request_id for event in events] == ["new"]
    await engine.dispose()


@pytest.mark.anyio
async def test_internal_log_access_requires_allowlisted_email(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None, internal_log_viewer_emails=["support@example.com"])
    monkeypatch.setattr(dependencies, "get_settings", lambda: settings)
    allowed = AuthContext(
        user=User(email="Support@Example.com", google_subject="allowed"),
        workspace=Workspace(name="Support"),
    )
    denied = AuthContext(
        user=User(email="person@example.com", google_subject="denied"),
        workspace=Workspace(name="Personal"),
    )

    assert await require_internal_log_viewer(allowed) is allowed
    with pytest.raises(Exception) as error:
        await require_internal_log_viewer(denied)
    assert error.value.status_code == 403


@pytest.mark.anyio
async def test_ingestion_inspector_returns_bounded_chunk_and_embedding_metadata() -> None:
    engine = create_async_engine("sqlite+aiosqlite://", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        user = User(email="support@example.com", google_subject="support")
        workspace = Workspace(name="Support")
        session.add_all([user, workspace])
        await session.flush()
        attachment = Attachment(
            workspace_id=workspace.id,
            created_by_user_id=user.id,
            drive_file_id="drive-file",
        )
        session.add(attachment)
        await session.flush()
        job = ExtractionJob(
            workspace_id=workspace.id,
            attachment_id=attachment.id,
            source_key=f"attachment:{attachment.id}",
            source_revision_id="revision-1",
            mime_type="application/pdf",
            extractor_version="llamaparse-markdown-v1",
            status="indexed",
        )
        extraction = ContentExtraction(
            attachment_id=attachment.id,
            source_revision_id="revision-1",
            status="indexed",
            extracted_text="derived searchable text",
        )
        session.add_all([job, extraction])
        await session.flush()
        chunk = ContentChunk(
            workspace_id=workspace.id,
            content_extraction_id=extraction.id,
            ordinal=0,
            text="A" * 600,
            section_path=["Overview"],
            character_start=0,
            character_end=600,
            content_checksum="chunk-checksum",
            search_text="A" * 600,
        )
        second_chunk = ContentChunk(
            workspace_id=workspace.id,
            content_extraction_id=extraction.id,
            ordinal=1,
            text="second chunk",
            section_path=["Details"],
            character_start=600,
            character_end=612,
            content_checksum="second-chunk-checksum",
            search_text="second chunk",
        )
        session.add_all([chunk, second_chunk])
        await session.flush()
        session.add(
            ContentEmbedding(
                workspace_id=workspace.id,
                content_chunk_id=chunk.id,
                model_name="test-model",
                model_revision="local-v1",
                input_checksum="embedding-checksum",
                vector_data=[0.1, 0.2],
                status="indexed",
            )
        )
        await session.commit()

        detail = await get_ingestion_document(
            job.id,
            AuthContext(user=user, workspace=workspace),
            session,
            chunk_limit=1,
            chunk_offset=1,
        )

    assert detail.job_status == "indexed"
    assert detail.mime_type == "application/pdf"
    assert detail.chunk_count == 2
    assert detail.embedding_count == 1
    assert detail.chunks[0].ordinal == 1
    assert detail.chunks[0].text_preview == "second chunk"
    assert detail.chunks[0].embedding is None
    await engine.dispose()
