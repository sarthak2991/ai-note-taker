-- Run as the PostgreSQL database owner after Alembic migrations.
-- Set this role's password separately; never reuse an application password.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ai_notes_mcp_expiry') THEN
        CREATE ROLE ai_notes_mcp_expiry LOGIN;
    END IF;
END
$$;

GRANT CONNECT ON DATABASE ai_notes TO ai_notes_mcp_expiry;
GRANT USAGE ON SCHEMA public TO ai_notes_mcp_expiry;

-- The expiry worker only finds expired sessions, clears selected content and
-- confirmation tokens, and rejects pending linked approvals. It cannot read
-- encrypted session content, approval proposals, or any user/credential data.
GRANT SELECT (id, status, expires_at) ON mcp_add_sessions TO ai_notes_mcp_expiry;
GRANT UPDATE (status, encrypted_selected_content, confirmation_token_hash)
    ON mcp_add_sessions TO ai_notes_mcp_expiry;
GRANT SELECT (mcp_add_session_id, status) ON approval_requests
    TO ai_notes_mcp_expiry;
GRANT UPDATE (status, decided_at, decided_by_user_id) ON approval_requests
    TO ai_notes_mcp_expiry;
