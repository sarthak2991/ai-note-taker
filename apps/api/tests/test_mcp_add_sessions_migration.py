import logging
from pathlib import Path

from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from ai_notes.core.config import get_settings
from ai_notes.db.models import (
    AssistantRequestReplay,
    Base,
    McpAddSession,
    McpKnowledgeAnswerMarker,
    McpPersonalAccessToken,
)
from alembic import command


def _alembic_config() -> Config:
    return Config(str(Path(__file__).parents[1] / "alembic.ini"))


def test_mcp_add_sessions_migration_upgrades_and_downgrades(tmp_path, monkeypatch) -> None:
    """Exercise this revision from its immediate predecessor on a disposable database."""
    database_path = tmp_path / "mcp-migration.sqlite"
    sync_url = f"sqlite:///{database_path}"
    async_url = f"sqlite+aiosqlite:///{database_path}"
    engine = create_engine(sync_url)
    tables_before_mcp = [
        table for table in Base.metadata.sorted_tables if table.name != McpAddSession.__tablename__
    ]
    Base.metadata.create_all(engine, tables=tables_before_mcp)
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
        connection.execute(
            text("INSERT INTO alembic_version (version_num) VALUES ('20261126_0022')")
        )
    engine.dispose()

    monkeypatch.setenv("AI_NOTES_DATABASE_URL", async_url)
    get_settings.cache_clear()
    logger_states = {
        name: value.disabled
        for name, value in logging.Logger.manager.loggerDict.items()
        if isinstance(value, logging.Logger)
    }
    try:
        command.upgrade(_alembic_config(), "20261127_0023")
        upgraded = create_engine(sync_url)
        try:
            columns = {
                column["name"]
                for column in inspect(upgraded).get_columns("mcp_add_sessions")
            }
            assert {"encrypted_selected_content", "browser_state_hash", "expires_at"} <= columns
        finally:
            upgraded.dispose()

        command.downgrade(_alembic_config(), "20261126_0022")
        downgraded = create_engine(sync_url)
        try:
            assert McpAddSession.__tablename__ not in inspect(downgraded).get_table_names()
        finally:
            downgraded.dispose()
    finally:
        for name, disabled in logger_states.items():
            logging.getLogger(name).disabled = disabled
        get_settings.cache_clear()


def test_mcp_knowledge_answer_marker_migration_upgrades_and_downgrades(tmp_path, monkeypatch) -> None:
    database_path = tmp_path / "mcp-knowledge-answer-marker.sqlite"
    sync_url = f"sqlite:///{database_path}"
    async_url = f"sqlite+aiosqlite:///{database_path}"
    engine = create_engine(sync_url)
    previous_tables = [
        table
        for table in Base.metadata.sorted_tables
        if table.name != McpKnowledgeAnswerMarker.__tablename__
    ]
    Base.metadata.create_all(engine, tables=previous_tables)
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
        connection.execute(
            text("INSERT INTO alembic_version (version_num) VALUES ('20261204_0034')")
        )
    engine.dispose()

    monkeypatch.setenv("AI_NOTES_DATABASE_URL", async_url)
    get_settings.cache_clear()
    try:
        command.upgrade(_alembic_config(), "20261204_0035")
        upgraded = create_engine(sync_url)
        try:
            columns = {
                column["name"]
                for column in inspect(upgraded).get_columns("mcp_knowledge_answer_markers")
            }
            assert {"answer_id", "answer_digest", "token_hash", "expires_at"} <= columns
        finally:
            upgraded.dispose()

        command.downgrade(_alembic_config(), "20261204_0034")
        downgraded = create_engine(sync_url)
        try:
            assert McpKnowledgeAnswerMarker.__tablename__ not in inspect(downgraded).get_table_names()
        finally:
            downgraded.dispose()
    finally:
        get_settings.cache_clear()


def test_assistant_request_replay_migration_upgrades_and_downgrades(tmp_path, monkeypatch) -> None:
    """Exercise durable replay storage from the immediately preceding schema."""
    database_path = tmp_path / "assistant-replay-migration.sqlite"
    sync_url = f"sqlite:///{database_path}"
    async_url = f"sqlite+aiosqlite:///{database_path}"
    engine = create_engine(sync_url)
    previous_tables = [
        table
        for table in Base.metadata.sorted_tables
        if table.name != AssistantRequestReplay.__tablename__
    ]
    Base.metadata.create_all(engine, tables=previous_tables)
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
        connection.execute(
            text("INSERT INTO alembic_version (version_num) VALUES ('20261130_0031')")
        )
    engine.dispose()

    monkeypatch.setenv("AI_NOTES_DATABASE_URL", async_url)
    get_settings.cache_clear()
    try:
        command.upgrade(_alembic_config(), "20261201_0032")
        upgraded = create_engine(sync_url)
        try:
            columns = {
                column["name"]
                for column in inspect(upgraded).get_columns("assistant_request_replays")
            }
            assert {"idempotency_key_hash", "request_hash", "response_payload"} <= columns
        finally:
            upgraded.dispose()

        command.downgrade(_alembic_config(), "20261130_0031")
        downgraded = create_engine(sync_url)
        try:
            assert AssistantRequestReplay.__tablename__ not in inspect(downgraded).get_table_names()
        finally:
            downgraded.dispose()
    finally:
        get_settings.cache_clear()


def test_mcp_personal_token_migration_upgrades_and_downgrades(tmp_path, monkeypatch) -> None:
    database_path = tmp_path / "mcp-token-migration.sqlite"
    sync_url = f"sqlite:///{database_path}"
    async_url = f"sqlite+aiosqlite:///{database_path}"
    engine = create_engine(sync_url)
    previous_tables = [
        table
        for table in Base.metadata.sorted_tables
        if table.name != McpPersonalAccessToken.__tablename__
    ]
    Base.metadata.create_all(engine, tables=previous_tables)
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
        connection.execute(
            text("INSERT INTO alembic_version (version_num) VALUES ('20261127_0023')")
        )
    engine.dispose()

    monkeypatch.setenv("AI_NOTES_DATABASE_URL", async_url)
    get_settings.cache_clear()
    logger_states = {
        name: value.disabled
        for name, value in logging.Logger.manager.loggerDict.items()
        if isinstance(value, logging.Logger)
    }
    try:
        command.upgrade(_alembic_config(), "20261127_0024")
        upgraded = create_engine(sync_url)
        try:
            columns = {
                column["name"]
                for column in inspect(upgraded).get_columns("mcp_personal_access_tokens")
            }
            assert {"token_hash", "token_prefix", "revoked_at"} <= columns
        finally:
            upgraded.dispose()
        command.downgrade(_alembic_config(), "20261127_0023")
        downgraded = create_engine(sync_url)
        try:
            assert McpPersonalAccessToken.__tablename__ not in inspect(downgraded).get_table_names()
        finally:
            downgraded.dispose()
    finally:
        for name, disabled in logger_states.items():
            logging.getLogger(name).disabled = disabled
        get_settings.cache_clear()


def test_chunk_cluster_removal_migration_upgrades_and_downgrades(tmp_path, monkeypatch) -> None:
    """Remove obsolete derived grouping tables while preserving a reversible migration."""
    database_path = tmp_path / "chunk-cluster-removal.sqlite"
    sync_url = f"sqlite:///{database_path}"
    async_url = f"sqlite+aiosqlite:///{database_path}"
    engine = create_engine(sync_url)
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE chunk_clusters (id VARCHAR(36) PRIMARY KEY)"))
        connection.execute(
            text("CREATE INDEX ix_chunk_clusters_extraction ON chunk_clusters (id)")
        )
        connection.execute(
            text(
                "CREATE TABLE chunk_cluster_members "
                "(id VARCHAR(36) PRIMARY KEY, chunk_cluster_id VARCHAR(36))"
            )
        )
        connection.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
        connection.execute(
            text("INSERT INTO alembic_version (version_num) VALUES ('20261130_0030')")
        )
    engine.dispose()

    monkeypatch.setenv("AI_NOTES_DATABASE_URL", async_url)
    get_settings.cache_clear()
    logger_states = {
        name: value.disabled
        for name, value in logging.Logger.manager.loggerDict.items()
        if isinstance(value, logging.Logger)
    }
    try:
        command.upgrade(_alembic_config(), "20261130_0031")
        upgraded = create_engine(sync_url)
        try:
            tables = set(inspect(upgraded).get_table_names())
            assert "chunk_clusters" not in tables
            assert "chunk_cluster_members" not in tables
        finally:
            upgraded.dispose()

        command.downgrade(_alembic_config(), "20261130_0030")
        downgraded = create_engine(sync_url)
        try:
            tables = set(inspect(downgraded).get_table_names())
            assert {"chunk_clusters", "chunk_cluster_members"} <= tables
        finally:
            downgraded.dispose()
    finally:
        for name, disabled in logger_states.items():
            logging.getLogger(name).disabled = disabled
        get_settings.cache_clear()
