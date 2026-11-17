# Final Sprint Review

## Plan Navigation Graph

```mermaid
flowchart TD
    A[Review areas] --> B[Priority delivery flows]
    B --> C[Google Drive integration and sync]
    B --> D[Ingestion and retrieval pipeline]
    B --> E[AI assistant and approval-gated writes]
    E --> G[Retire direct note-creation API]
    C --> F[Release validation]
    D --> F
    E --> F
```

## Quick Line Map

- Review areas — line 25
- Priority delivery flows — line 44
- Final-sprint sequence — line 62
- Deferred direct-note API removal — line 73
- Release validation — line 85

## Review Areas

1. **Authentication and security** — session/JWT handling, Google OAuth token
   lifecycle, authorization boundaries, encryption, and privacy-safe logging.
2. **Google Drive integration and sync** — Drive scopes, root setup, revision
   conflicts, retries, idempotency, change notifications, and recovery paths.
3. **Ingestion and retrieval pipeline** — job leases, extraction/OCR limits,
   chunk and citation quality, embedding persistence, and hybrid retrieval.
4. **AI assistant and approval-gated writes** — rule isolation, validated
   structured outputs, grounded citations, proposal validation, stale-revision
   checks, audit records, and interruption recovery.
5. **Database model and migrations** — schema constraints and indexes,
   migration upgrade paths, workspace isolation, and retention/deletion rules.
6. **Mobile client and API contract** — typed client behavior, onboarding and
   session persistence, error/accessibility states, and workspace UI complexity.
7. **Operations and observability** — access allowlists, deployment operation
   controls, SSE authorization, redacted logs, correlation, and production
   configuration.

## Priority Delivery Flows

Yes. The main priorities for making the application work end-to-end are:

1. **Google Drive integration and sync.** It is the source of truth for
   user-visible notes and files. Onboarding, CRUD, synchronization, revisions,
   and change notification handling must be reliable first.
2. **Ingestion and retrieval pipeline.** Synced content must be extracted,
   indexed, cited, and retrieved accurately before AI features can provide
   trustworthy answers.
3. **AI assistant and approval-gated writes.** This depends on correct Drive
   state and retrieval. Read answers need grounding; write proposals need
   validation, explicit approval, revision checks, and an audit trail.

Authentication/security and database/migration review remain cross-cutting
release gates, rather than later priorities. The mobile client and operations
work should validate and make these three flows usable and supportable.

## Final-Sprint Sequence

1. Validate real Google OAuth and Drive workflows with deployment credentials.
2. Exercise ingestion using representative native Docs, uploads, PDFs, and
   image/OCR inputs; verify retry and recovery behavior.
3. Evaluate retrieval relevance, source scoping, and citation correctness.
4. Test read-only assistant requests, then proposal approval/rejection,
   stale-revision conflicts, and interrupted approval recovery.
5. Run the security, migration, mobile usability, logging, and deployment
   checks across the complete flow.

## Deferred Direct-Note API Removal

The mobile UI no longer exposes the direct `New note` flow. New notes must be
created through the explicit `/create` assistant action, whose proposal requires
user approval before a Google Doc is created.

Keep `POST /api/v1/notes` and the mobile `createNote` client wrapper only as a
temporary compatibility path while the AI-approved creation flow is validated.
Delete that endpoint, its client wrapper, and their tests before release once no
supported caller requires direct note creation. Do not remove the workspace
service method until the endpoint and any remaining internal callers are gone.

## Release Validation

- Reconcile milestone/status documentation: `docs/MILESTONE_REVIEW.md` is
  stale relative to `docs/PLANNING.md` and `docs/ARCHITECTURE.md` on ingestion
  and embeddings.
- Review the untracked `setup-vm.sh` as part of deployment hardening.
- The state-flow diagram now reflects that the UI opens existing notes; new notes
  enter the flow through approval-gated `/create` instead.
