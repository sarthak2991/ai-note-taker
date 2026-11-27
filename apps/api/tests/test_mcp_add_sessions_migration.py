import logging
from pathlib import Path

from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from ai_notes.core.config import get_settings
from ai_notes.db.models import Base, McpAddSession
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
