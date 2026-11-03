from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from ai_notes.api import dependencies
from ai_notes.api.dependencies import AuthContext, require_internal_log_viewer
from ai_notes.api.routes.internal_logs import _filtered_events
from ai_notes.core.config import Settings
from ai_notes.db.models import Base, OperationalEvent, User, Workspace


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
