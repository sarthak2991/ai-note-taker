-- Run as the PostgreSQL database owner after Alembic migrations.
-- Set this role's password separately; never reuse AI_NOTES_POSTGRES_PASSWORD.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ai_notes_retention') THEN
        CREATE ROLE ai_notes_retention LOGIN;
    END IF;
END
$$;

GRANT CONNECT ON DATABASE ai_notes TO ai_notes_retention;
GRANT USAGE ON SCHEMA public TO ai_notes_retention;

-- Candidate selection gets only the metadata columns needed by the retention query.
-- In particular, it cannot select content_extractions.extracted_text or chunk text.
GRANT SELECT (id, note_id, drive_revision_id, created_at) ON note_versions
    TO ai_notes_retention;
GRANT SELECT (id, note_version_id, attachment_id, source_revision_id, status, completed_at)
    ON content_extractions TO ai_notes_retention;
GRANT SELECT (id, note_version_id, attachment_id, source_revision_id, status)
    ON extraction_jobs TO ai_notes_retention;
GRANT SELECT (id, status, expected_drive_revision_id) ON approval_requests
    TO ai_notes_retention;
GRANT SELECT (service, created_at) ON operational_events TO ai_notes_retention;

-- Cleanup is limited to derived indexing records and its seven-day activity trail.
-- Cascading an extraction delete can remove these dependent derived records.
GRANT DELETE ON content_extractions, content_chunks, content_embeddings, chunk_cards,
    chunk_clusters, chunk_cluster_members, operational_events TO ai_notes_retention;
GRANT INSERT ON operational_events TO ai_notes_retention;
