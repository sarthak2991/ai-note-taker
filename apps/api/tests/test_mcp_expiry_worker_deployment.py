from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def test_production_mcp_expiry_worker_uses_its_dedicated_database_url() -> None:
    compose = (REPOSITORY_ROOT / "compose.production.yaml").read_text()
    worker = compose.split("  mcp-expiry-worker:", 1)[1].split(
        "  drive-sync-scheduler:", 1
    )[0]

    assert (
        "AI_NOTES_DATABASE_URL: ${AI_NOTES_MCP_EXPIRY_DATABASE_URL:?set "
        "AI_NOTES_MCP_EXPIRY_DATABASE_URL in .env.production}"
    ) in worker
    assert "${AI_NOTES_DATABASE_URL:?" not in worker


def test_mcp_expiry_database_role_is_limited_to_expiry_tables_and_columns() -> None:
    role_sql = (REPOSITORY_ROOT / "deploy/postgres-mcp-expiry-role.sql").read_text()
    statements = " ".join(role_sql.lower().split())

    assert "create role ai_notes_mcp_expiry login" in statements
    assert "grant connect on database ai_notes to ai_notes_mcp_expiry" in statements
    assert "grant usage on schema public to ai_notes_mcp_expiry" in statements
    assert "to ai_notes_mcp_expiry" in statements

    # These credentials should only be able to inspect and update expiry state.
    assert "grant all" not in statements
    assert "grant select on mcp_add_sessions" not in statements
    assert "grant update on mcp_add_sessions" not in statements
    assert "grant select on approval_requests" not in statements
    assert "grant update on approval_requests" not in statements
    assert "select (encrypted_selected_content" not in statements
    assert "select (proposal" not in statements
    assert "grant update (status, encrypted_selected_content, confirmation_token_hash)" in statements
    assert "grant update (status, decided_at, decided_by_user_id)" in statements
    for unrelated_table in (
        "oauth_connections",
        "mcp_personal_access_tokens",
        "mcp_knowledge_answer_markers",
        "notes",
        "content_extractions",
    ):
        assert f" on {unrelated_table}" not in statements
