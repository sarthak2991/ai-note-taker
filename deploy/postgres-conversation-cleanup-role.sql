-- Run as the database owner after migrations. Set a separate password for this login.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ai_notes_conversation_cleanup') THEN
        CREATE ROLE ai_notes_conversation_cleanup LOGIN;
    END IF;
END
$$;

GRANT CONNECT ON DATABASE ai_notes TO ai_notes_conversation_cleanup;
GRANT USAGE ON SCHEMA public TO ai_notes_conversation_cleanup;

-- Candidate selection, settled approval checks, and provenance checks.
GRANT SELECT (id, workspace_id, created_by_user_id, updated_at, deleted_at, pending_transcript)
    ON ai_conversations TO ai_notes_conversation_cleanup;
GRANT UPDATE (deleted_at, updated_at, pending_transcript)
    ON ai_conversations TO ai_notes_conversation_cleanup;
GRANT SELECT (id, conversation_id, status) ON ai_runs TO ai_notes_conversation_cleanup;
GRANT SELECT (id, ai_run_id, status) ON approval_requests TO ai_notes_conversation_cleanup;
GRANT SELECT (id, conversation_id) ON note_conversation_links,
    workspace_item_conversation_links TO ai_notes_conversation_cleanup;

-- Locate the workspace Drive root and its consenting owner.
GRANT SELECT (workspace_id, drive_file_id) ON drive_roots TO ai_notes_conversation_cleanup;
GRANT SELECT (workspace_id, user_id, role, created_at)
    ON workspace_members TO ai_notes_conversation_cleanup;
GRANT SELECT (id, email) ON users TO ai_notes_conversation_cleanup;

-- Existing OAuth flow reads the connection and persists refreshed access tokens.
-- This role cannot update refresh tokens, scopes, or OAuth client identity.
GRANT SELECT (id, user_id, provider, oauth_client_id, encrypted_access_token,
    encrypted_refresh_token, access_token_expires_at, scopes, created_at, updated_at)
    ON oauth_connections TO ai_notes_conversation_cleanup;
GRANT UPDATE (encrypted_access_token, access_token_expires_at, updated_at)
    ON oauth_connections TO ai_notes_conversation_cleanup;
