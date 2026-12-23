from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text

from ai_notes.inspect_db_retrieval import inspect_db_retrieval
from ai_notes.local_lab import _parser


@pytest.mark.parametrize("strategy", ["qa_hybrid", "broad_document", "topic_hybrid"])
def test_parser_accepts_database_inspection_scope_and_selected_attachments(
    strategy: str,
) -> None:
    args = _parser().parse_args(
        [
            "inspect-db-retrieval",
            "--workspace",
            "workspace-1",
            "--prompt",
            "find evidence",
            "--all-workspace-operator",
            "--database-url",
            "sqlite+aiosqlite:///inspection.db",
            "--retrieval-strategy",
            strategy,
            "--attachment-id",
            "attachment-1",
            "--attachment-id",
            "attachment-2",
        ]
    )
    assert args.action == "inspect-db-retrieval"
    assert args.workspace == "workspace-1"
    assert args.retrieval_strategy == strategy
    assert args.attachment_id == ["attachment-1", "attachment-2"]


def test_parser_accepts_opt_in_auto_route() -> None:
    args = _parser().parse_args([
        "inspect-db-retrieval", "--workspace", "workspace-1", "--prompt", "summarize topics",
        "--all-workspace-operator", "--database-url", "sqlite+aiosqlite:///inspection.db", "--auto-route",
    ])
    assert args.auto_route is True


@pytest.mark.anyio
async def test_inspection_uses_read_only_session_and_bounds_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai_notes.inspect_db_retrieval as module

    db_path = tmp_path / "inspect.sqlite"
    from sqlalchemy.ext.asyncio import create_async_engine

    setup_engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    async with setup_engine.begin() as connection:
        await connection.execute(text("CREATE TABLE probe (value TEXT)"))
    await setup_engine.dispose()

    calls: list[dict[str, object]] = []

    async def fake_retrieve(
        session: Any,
        service: Any,
        *,
        workspace_id: str,
        prompt: str,
        viewer_user_id: str | None,
        limit: int,
        strategy: str,
        attachment_ids: tuple[str, ...],
        query_encoder: Any,
        model_path: Path,
    ) -> list[dict[str, object]]:
        assert (await session.execute(text("PRAGMA query_only"))).scalar_one() == 1
        calls.append(
            {
                "workspace_id": workspace_id,
                "viewer_user_id": viewer_user_id,
                "strategy": strategy,
                "attachment_ids": attachment_ids,
                "limit": limit,
            }
        )
        return [
            {
                "chunk_id": "chunk-1",
                "source_type": "attachment",
                "name": "n" * 300,
                "revision_id": "revision-current",
                "section_path": tuple(f"section-{index}" for index in range(20)),
                "score": 0.123456789,
                "text": "x" * 1400,
            },
            {
                "chunk_id": "chunk-2",
                "source_type": "attachment",
                "name": "second",
                "revision_id": "revision-current",
                "section_path": (),
                "score": 0.2,
                "text": "second result",
            },
        ]

    monkeypatch.setattr(module, "_retrieve", fake_retrieve)
    report = await inspect_db_retrieval(
        database_url=f"sqlite+aiosqlite:///{db_path}",
        workspace_id="workspace-1",
        prompt="find evidence",
        viewer_user_id="viewer-1",
        all_workspace_operator=False,
        limit=1,
    )

    assert calls == [
        {
            "workspace_id": "workspace-1",
            "viewer_user_id": "viewer-1",
            "strategy": "qa_hybrid",
            "attachment_ids": (),
            "limit": 1,
        }
    ]
    assert report["result_count"] == 1
    result = report["results"][0]  # type: ignore[index]
    assert len(result["name"]) == 240
    assert len(result["section_path"]) == 12
    assert len(result["text"]) == 1200
    assert result["score"] == 0.123457
    assert "freshness" in report


@pytest.mark.anyio
@pytest.mark.parametrize("strategy", ["broad_document", "topic_hybrid"])
async def test_selected_source_routes_forward_attachment_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strategy: str
) -> None:
    import ai_notes.inspect_db_retrieval as module

    received: list[tuple[str, ...]] = []

    async def fake_retrieve(
        session: Any,
        service: Any,
        *,
        workspace_id: str,
        prompt: str,
        viewer_user_id: str | None,
        limit: int,
        strategy: str,
        attachment_ids: tuple[str, ...],
        query_encoder: Any,
        model_path: Path,
    ) -> list[dict[str, object]]:
        received.append(attachment_ids)
        return []

    monkeypatch.setattr(module, "_retrieve", fake_retrieve)
    report = await inspect_db_retrieval(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'route.sqlite'}",
        workspace_id="workspace-1",
        prompt="find evidence",
        viewer_user_id=None,
        all_workspace_operator=True,
        strategy=strategy,
        attachment_ids=("attachment-current",),
    )
    assert report["strategy"] == strategy
    assert received == [("attachment-current",)]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"workspace_id": ""}, "workspace_required"),
        ({"prompt": ""}, "prompt_required_or_too_long"),
        ({"viewer_user_id": None, "all_workspace_operator": False}, "viewer_user_id_or_operator_mode_required"),
        ({"viewer_user_id": "viewer", "all_workspace_operator": True}, "choose_viewer_or_operator_mode"),
        ({"limit": 21}, "limit_out_of_range"),
        ({"strategy": "unknown"}, "invalid_retrieval_strategy"),
    ],
)
async def test_inspection_rejects_invalid_scope_and_bounds(
    overrides: dict[str, object], error: str
) -> None:
    arguments: dict[str, object] = {
        "database_url": "sqlite+aiosqlite:///:memory:",
        "workspace_id": "workspace-1",
        "prompt": "find evidence",
        "viewer_user_id": "viewer-1",
        "all_workspace_operator": False,
        "limit": 8,
        "strategy": "qa_hybrid",
    }
    arguments.update(overrides)
    with pytest.raises(ValueError, match=error):
        await inspect_db_retrieval(**arguments)  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_connection_failure_does_not_expose_database_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ai_notes.inspect_db_retrieval as module

    secret_url = "postgresql+asyncpg://user:super-secret@invalid/db"

    def fail_to_connect(*args: object, **kwargs: object) -> Any:
        raise OSError(f"connection refused for {secret_url}")

    monkeypatch.setattr(module, "create_async_engine", fail_to_connect)
    with pytest.raises(RuntimeError, match="database_retrieval_inspection_failed") as error:
        await inspect_db_retrieval(
            database_url=secret_url,
            workspace_id="workspace-1",
            prompt="find evidence",
            viewer_user_id="viewer-1",
            all_workspace_operator=False,
        )
    assert secret_url not in str(error.value)
    assert "super-secret" not in str(error.value)


@pytest.mark.anyio
@pytest.mark.parametrize("strategy", ["qa_hybrid", "broad_document", "topic_hybrid"])
async def test_workspace_retrieval_delegates_scope_without_attachment_ids(strategy: str) -> None:
    from ai_notes.inspect_db_retrieval import _retrieve

    class RecordingService:
        calls: list[dict[str, object]] = []

        async def retrieve_workspace(self, session: object, **kwargs: object) -> list[object]:
            self.calls.append(kwargs)
            return []

    service = RecordingService()
    await _retrieve(
        object(),  # type: ignore[arg-type]
        service,  # type: ignore[arg-type]
        workspace_id="workspace-current",
        prompt="find current evidence",
        viewer_user_id="viewer-current",
        limit=5,
        strategy=strategy,
        attachment_ids=(),
        query_encoder=object(),  # type: ignore[arg-type]
        model_path=Path("missing-model"),
    )

    assert service.calls == [
        {
            "workspace_id": "workspace-current",
            "prompt": "find current evidence",
            "viewer_user_id": "viewer-current",
            "limit": 5,
            "rerank": False,
        }
    ]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("prompt", "expected_route", "expected_limit"),
    [
        ('What topics are in "Project Plan.md" about budget risks?', "topic_hybrid", 8),
        ("Summarize the entire Project Plan", "broad_document", 8),
        ("Who approved the budget?", "qa_hybrid", 2),
    ],
)
async def test_auto_route_uses_workspace_rows_and_route_specific_retrieval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prompt: str, expected_route: str, expected_limit: int
) -> None:
    import ai_notes.inspect_db_retrieval as module

    seen: list[dict[str, object]] = []

    async def fake_retrieve(*args: object, **kwargs: object) -> list[dict[str, object]]:
        seen.append(kwargs)
        return [
            {"chunk_id": "other", "source_id": "n2", "source_type": "note", "name": "other.md",
             "revision_id": "r2", "section_path": ("background",), "score": .9, "text": "unrelated"},
            {"chunk_id": "match", "source_id": "n1", "source_type": "note", "name": "Project Plan.md",
             "revision_id": "r1", "section_path": ("budget risks",), "card_section_topic": "budget",
             "card_topics": ("risks",), "score": .1, "text": "unmatched body text"},
        ]

    monkeypatch.setattr(module, "_retrieve", fake_retrieve)
    report = await inspect_db_retrieval(
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'autoroute.sqlite'}", workspace_id="workspace-1",
        prompt=prompt, viewer_user_id="viewer-1",
        all_workspace_operator=False, limit=2, auto_route=True,
    )
    assert seen[0]["strategy"] == expected_route
    assert seen[0]["limit"] == expected_limit
    assert "reranker" not in seen[0]
    if expected_route == "qa_hybrid":
        assert seen[0]["post_rrf_cosine_threshold"] == 0.60
    else:
        assert "post_rrf_cosine_threshold" not in seen[0]
    assert report["strategy"] == expected_route
    assert seen[0]["attachment_ids"] == ()
    result_ids = [item["chunk_id"] for item in report["results"]]  # type: ignore[index]
    if expected_route == "topic_hybrid":
        assert result_ids == ["match", "other"]
    else:
        assert result_ids == ["other", "match"]
    expected_title = "Project Plan.md" if expected_route == "topic_hybrid" else None
    assert report["route"]["document_title"] == expected_title  # type: ignore[index]
    if expected_route == "broad_document":
        assert seen[0]["document_title"] is None
        assert seen[0]["section_topic"] is None
        assert seen[0]["has_equation"] is False
        assert seen[0]["has_table"] is False
        assert seen[0]["metadata_topics"] == ("Project Plan",)
    assert report["route"]["strategy"] == expected_route  # type: ignore[index]
    assert report["route"]["router"] == "deterministic_preprocess_fallback"  # type: ignore[index]
    assert report["auto_route"] is True


@pytest.mark.anyio
async def test_selected_attachment_query_enforces_workspace_viewer_and_current_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

    import ai_notes.inspect_db_retrieval as module
    from ai_notes.db.models import Attachment, ChunkCard

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'scope.sqlite'}")
    async with engine.begin() as connection:
        await connection.run_sync(Attachment.__table__.create)
        await connection.run_sync(ChunkCard.__table__.create)
        await connection.execute(
            Attachment.__table__.insert(),
            [
                {
                    "id": "shared-current", "workspace_id": "workspace-1",
                    "drive_file_id": "drive-shared", "created_by_user_id": "viewer-1",
                    "knowledge_scope": "global", "drive_name": "shared.md",
                    "drive_revision_id": "rev-current", "drive_trashed": False,
                    "deleted_at": None,
                },
                {
                    "id": "personal-other", "workspace_id": "workspace-1",
                    "drive_file_id": "drive-personal", "created_by_user_id": "viewer-2",
                    "knowledge_scope": "personal", "drive_name": "private.md",
                    "drive_revision_id": "rev-private", "drive_trashed": False,
                    "deleted_at": None,
                },
                {
                    "id": "foreign-workspace", "workspace_id": "workspace-2",
                    "drive_file_id": "drive-foreign", "created_by_user_id": "viewer-1",
                    "knowledge_scope": "global", "drive_name": "foreign.md",
                    "drive_revision_id": "rev-foreign", "drive_trashed": False,
                    "deleted_at": None,
                },
            ],
        )
        await connection.execute(
            ChunkCard.__table__.insert(),
            {
                "id": "card-1", "workspace_id": "workspace-1",
                "content_chunk_id": "chunk-1", "model_name": "cards",
                "model_revision": "v1", "input_checksum": "sum",
                "description": "description", "importance": "core",
            },
        )

    captured: list[dict[str, object]] = []

    class FakeBuilder:
        def __init__(self, **kwargs: object) -> None:
            pass

        async def build_broad_document_context(self, session: object, **kwargs: object) -> Any:
            captured.append(kwargs)
            chunk = SimpleNamespace(id="chunk-1", section_path=["Current"], search_text="current text")
            stale = SimpleNamespace(id="chunk-stale", section_path=["Stale"], search_text="stale text")
            return SimpleNamespace(
                chunks=[
                    (chunk, None, "shared-current", "attachment", "rev-current", ""),
                    (stale, None, "shared-current", "attachment", "old-revision", ""),
                ]
            )

    monkeypatch.setattr(module, "CardContextBuilder", FakeBuilder)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        rows = await module._retrieve(
            session,
            object(),  # type: ignore[arg-type]
            workspace_id="workspace-1",
            prompt="find evidence",
            viewer_user_id="viewer-1",
            limit=8,
            strategy="broad_document",
            attachment_ids=("shared-current",),
            query_encoder=object(),  # type: ignore[arg-type]
            model_path=tmp_path / "missing-model",
        )
        with pytest.raises(ValueError, match="selected_attachment_unavailable_or_out_of_scope"):
            await module._retrieve(
                session,
                object(),  # type: ignore[arg-type]
                workspace_id="workspace-1",
                prompt="find evidence",
                viewer_user_id="viewer-1",
                limit=8,
                strategy="broad_document",
                attachment_ids=("personal-other",),
                query_encoder=object(),  # type: ignore[arg-type]
                model_path=tmp_path / "missing-model",
            )
        with pytest.raises(ValueError, match="selected_attachment_unavailable_or_out_of_scope"):
            await module._retrieve(
                session,
                object(),  # type: ignore[arg-type]
                workspace_id="workspace-1",
                prompt="find evidence",
                viewer_user_id="viewer-1",
                limit=8,
                strategy="broad_document",
                attachment_ids=("foreign-workspace",),
                query_encoder=object(),  # type: ignore[arg-type]
                model_path=tmp_path / "missing-model",
            )

    await engine.dispose()
    assert captured[0]["attachment_revisions"] == {"shared-current": "rev-current"}
    assert [row["chunk_id"] for row in rows] == ["chunk-1"]
    assert rows[0]["revision_id"] == "rev-current"
