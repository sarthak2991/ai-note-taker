-- Run as the PostgreSQL database owner after Alembic migrations.
-- Set this role's password separately; never reuse AI_NOTES_POSTGRES_PASSWORD.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ai_notes_ingestion') THEN
        CREATE ROLE ai_notes_ingestion LOGIN;
    END IF;
END
$$;

GRANT CONNECT ON DATABASE ai_notes TO ai_notes_ingestion;
GRANT USAGE ON SCHEMA public TO ai_notes_ingestion;

-- Resolve a queued source and decrypt/refresh its Google Drive connection.
GRANT SELECT ON users, notes, note_versions, attachments, oauth_connections,
    extraction_jobs, content_extractions, content_chunks, content_embeddings,
    chunk_cards, chunk_clusters, chunk_cluster_members TO ai_notes_ingestion;
GRANT UPDATE (encrypted_access_token, access_token_expires_at, updated_at)
    ON oauth_connections TO ai_notes_ingestion;

-- Claim jobs and persist derived indexing results. The role has no grants for
-- sessions, API/provider credentials, approvals, deployment controls, or Drive roots.
GRANT UPDATE ON extraction_jobs, note_versions, content_extractions, content_chunks,
    content_embeddings, chunk_cards, chunk_clusters, chunk_cluster_members
    TO ai_notes_ingestion;
GRANT INSERT, DELETE ON content_extractions, content_chunks, content_embeddings,
    chunk_cards, chunk_clusters, chunk_cluster_members TO ai_notes_ingestion;
