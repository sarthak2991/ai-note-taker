# AI Notes Taker and Organizer — Product & Architecture Plan

## Plan Navigation Graph

```mermaid
flowchart TD
    S[Status and assumptions] --> P[Implementation progress]
    P --> A[Product scope]
    A --> B[Storage and Drive ownership]
    B --> C[Domain model]
    C --> D[Rules and authorization]
    D --> E[AI request flow]
    E --> F[Commands and provider adapter]
    F --> G[Sync and content processing]
    G --> H[MVP delivery plan]
    H --> I[Open decisions]
    I --> J[Deferred embedding plan]
```

## Quick Line Map

- Status and assumptions — line 36
- Implementation progress — line 50
- Product scope — line 72
- Storage and Google Drive ownership — line 100
- Domain model — line 171
- Rules and authorization — line 225
- AI request flow — line 265
- AI approval policy — line 295
- Commands and provider adapter — line 308
- Sync and content processing — line 345
- MVP delivery plan — line 370
- Open decisions — line 390
- Deferred embedding plan — line 403

## Status and Assumptions

- Milestones 1 through 4 and 6 through 9 are implemented: the foundation, Google
  onboarding, persistence, Drive-backed note/file lifecycle, deterministic
  organization/rules, explicit assistant commands, selected-note AI, and approval-gated
  changes. See `docs/ARCHITECTURE.md` for the runtime map.
- The first release currently assumes one personal workspace per Google user.
- Native text plus PDF Markdown generated with Docling, RapidOCR, and CodeFormulaV2 use BGE Small
  embeddings and hybrid lexical/cosine retrieval; production pgvector indexing,
  PDF page-level citation mapping remains deferred; selected attachments are retrieved
  only from their current indexed Drive revision.
- The product uses Expo/React Native for iOS, Android, and web, with Google Drive as user-owned file storage.
- The application uses Groq as its sole hosted LLM provider. The household project's local embedding-router and dispatcher patterns are adapted with Notes-specific routes and Groq Chat Completions configuration.

## Implementation Progress

| Milestone | Status | Implemented | Remaining |
| --- | --- | --- | --- |
| 1. Repository foundation | Complete | Expo/React Native client, FastAPI service, tests, local setup, architecture map, and state-flow diagrams. | No milestone work remains; keep documentation synchronized as behavior changes. |
| 2. Google onboarding | Complete | PKCE sign-in, Google ID-token verification, encrypted OAuth storage, app sessions, token refresh/disconnect, personal workspaces, Drive root provisioning, visible conflict handling, and retry/session restoration. | Configure real Google OAuth credentials and perform live provider validation in each target environment. |
| 3. Persistence and Drive integration | Complete | Async SQLAlchemy models, full Alembic migration chain, local SQLite support, PostgreSQL driver/configuration, app-owned content/organization/policy/audit tables, and minimal Drive ID references without a local Drive mirror. | Validate the migration against each target PostgreSQL deployment before release. |
| 4. Note and file lifecycle | Complete | Native Google Docs-backed note create/edit with Markdown heading-to-Docs-outline mapping, file upload, rename/move, trash/restore, recursive manual synchronization, typed APIs, mobile controls, and focused tests. | Perform live-provider validation against representative file types and target devices. |
| 5. Extraction and hybrid retrieval | Complete | Native Markdown/text plus Docling PDF layout/formula-to-Markdown extraction using RapidOCR and CodeFormulaV2, heading-aware citation chunks, local BGE Small embedding persistence, selected-source and workspace-wide lexical/cosine retrieval, and Drive-rechecked assistant grounding. Image sources are rejected. | PDF page-level citation mapping, title/folder metadata ranking, and production PostgreSQL FTS/pgvector indexing remain future work. |
| 6. Organization and rules | Complete | Live Drive-folder operations, hierarchical topics, tags, note assignments, links/backlinks, versioned global/topic/note rules, deterministic resolution, APIs, compact mobile controls, and focused tests. | Perform live-provider UX validation and expand mobile relationship editing as usage feedback warrants. |
| 7. Assistant commands/provider | Complete | Typed explicit `/create` and `/update` commands, response-mode answer selection, provider-independent contract, and Groq Chat Completions adapter with structured outputs, model fallback, schema validation, and a test double. | Configure a real Groq key/model and perform live-provider evaluation. |
| 8. Read-only AI | Complete | Answers, summaries, and task extraction use selected sources or opt-in workspace-wide current indexed chunks, with Drive-backed revision checks, validated citations, and persisted conversations/runs. | Title/folder metadata ranking remains future work. |
| 9. Approval-gated AI changes | Complete | Allowlisted note/topic/tag proposals, persisted previews, approve/reject controls, Drive revision conflict checks, deterministic execution, and audit history. | Evaluate proposal quality with a live model and add operational recovery for approvals interrupted while executing. |
| 10. Drive freshness and operations | Complete | Workspace open/manual Sync reconciliation, revision-scoped idempotent indexing, safe retries, status/re-index controls, durable operational metrics, and configured HTTPS Drive changes watches that prompt reconciliation. Interrupted approvals become safe user-dismissable recovery records rather than being replayed. | Configure and validate the public HTTPS callback in each deployment. |
| 11. Semantic embeddings | Complete for supported extracted content | The bundled local BGE Small model creates durable chunk embeddings; hybrid retrieval scopes candidates to selected current revisions or workspace-wide current indexed revisions. | Evaluate retrieval quality and add a production vector index when scale requires it. |

Drive freshness is implemented as on-demand reconciliation: workspace entry and
manual Sync query Drive, compare current revisions for known sources, and
idempotently re-index changes. Google Drive remains the canonical source for file
content and metadata; the application stores only stable references and
app-owned relationships.

## Product Scope

### User Outcomes

Users can create, upload, organize, search, and discuss their notes and source files. Each user retains ownership of their original content in a visible `AI Notes` folder in Google Drive.

The application organizes content through folders, topics, tags, and links. It applies global and topic-specific rules when the AI reads, summarizes, organizes, or proposes edits.

### Initial Capabilities

- Sign in with Google and connect a Drive account.
- Create a user-owned `AI Notes` root folder when first needed.
- Create and edit text or Markdown notes.
- Upload and display PDFs and images.
- Organize notes into folders, topics, and tags.
- Search by title, filename, extracted text, topic, folder, and tag.
- Ask the AI to summarize, extract tasks, answer from selected content, and propose organization changes.
- Let users choose an AI operating mode: Manual or Auto.
- Require confirmation for AI-initiated operations according to the selected operating mode.
- Define global rules and topic-scoped rules.

### Explicitly Deferred

- Embeddings, vector databases, and semantic similarity search.
- Automatic unrestricted changes made by AI without user confirmation.
- Real-time collaborative editing and conflict-free replicated data types (CRDTs).
- Broad indexing of a user's entire Drive.

## Storage and Google Drive Ownership

### Recommended Split of Responsibility

Google Drive is the canonical storage location for user-visible file content and
Drive metadata. PostgreSQL is the application system of record for app-owned
relationships, policy, derived extraction/search data, and audit history. The
application does not maintain a local mirror of Drive files or folders; users
download content from Drive when needed.

| Concern | System of record | Notes |
| --- | --- | --- |
| Markdown/text note body | Google Drive | Store a stable Drive file ID in the database. |
| PDFs, images, audio, and other attachments | Google Drive | Preserve original bytes and MIME type. |
| Folder hierarchy visible to users | Google Drive | Query Drive when needed; do not cache a local Drive hierarchy. |
| Topics, tags, note links, and rule inheritance | PostgreSQL | These are many-to-many relationships, not reliably represented by folders. |
| Extracted text and extraction status | PostgreSQL | Supports search, citations, retries, and future semantic indexing. |
| Search index | PostgreSQL full-text search | Embeddings are deferred. |
| OAuth refresh tokens | PostgreSQL secret store | Encrypt at rest; never store them in Drive. |
| AI runs and approval audit trail | PostgreSQL | Store inputs/references conservatively and redact secrets. |

### Drive Layout

```text
AI Notes/
├── Notes/
│   └── <note-id>.md
├── Attachments/
│   └── <attachment-id>/
│       └── original.<extension>
├── Images/
├── Audio/
├── Exports/
└── Rules/                         # Optional readable/exported copies
    ├── global.md
    └── topics/
        └── <topic-id>.md
```

Drive file IDs, rather than folder paths or names, are the permanent identifiers.
A user can rename `AI Notes` or move a child file; the app queries Drive when the
current state is needed rather than maintaining a local Drive mirror.

Use app-private Drive `appProperties` only for compact identifiers such as `ai_notes_type`, `note_id`, and schema version. Do not encode full topic lists, rule text, or application records in Drive properties.

### Drive Root Creation Guard

During onboarding, before creating a root folder, search the user's accessible My Drive for folders named exactly `AI Notes`.

- If no matching folder exists, create the app-managed `AI Notes` root and persist its immutable Drive file ID.
- If one or more matching folders already exist, do not create another folder. Show a warning: **“An ‘AI Notes’ folder already exists in your Google Drive. A new AI Notes folder cannot be created.”**
- Do not automatically adopt, modify, or index an existing matching folder in the first release. The user must resolve the naming conflict by renaming or removing that folder before retrying setup.
- If multiple matching folders exist, keep the same no-create behavior and do not choose one based on its name or path.

This guard prevents duplicate roots while keeping adoption of pre-existing user content an explicit future feature with its own consent and synchronization design.

With the narrow `drive.file` scope, discovery only returns folders created by
the app or explicitly opened/shared with it. The implementation blocks visible
unmanaged matches and reuses app-marked roots, but cannot guarantee detection of
an arbitrary same-name folder elsewhere in Drive. A global name check requires
the broader restricted Drive metadata scope and is deferred pending a privacy,
consent, and Google verification decision.

### OAuth and Data Access

Start with the narrow `drive.file` scope: the app manages files it creates and files a user deliberately opens or shares with it. This supports the dedicated app folder while minimizing access to unrelated Drive data.

Do not request broad Drive access unless the product later supports indexing arbitrary existing Drive folders. That capability requires a stronger privacy case, a clear consent flow, and the operational requirements associated with restricted Google Drive scopes.

OAuth access and refresh tokens are secrets. Encrypt refresh tokens at rest, limit access to the backend, rotate or invalidate them on disconnect, and never send them to the AI provider.

## Domain Model

### Content Organization

Use Drive folders plus app-owned organization records:

- Drive owns the folder hierarchy; query it on demand instead of storing a local
  `folders` table.
- `notes` represent editable text content or a logical wrapper for an attachment.
- `topics` optionally form their own tree using `parent_topic_id`.
- `note_topics` is many-to-many so one note can appear under multiple topics.
- `tags` and `note_tags` supply lightweight labels.
- `note_links` stores explicit note-to-note links and backlinks.

An adjacency-list tree is sufficient for topic hierarchy in the first release.
PostgreSQL recursive queries can fetch topic descendants and ancestors. Add a
closure table or PostgreSQL `ltree` only after hierarchy depth or query load
justifies it.

### Initial Tables

```text
users
workspaces
workspace_members
oauth_connections

drive_roots
notes
note_versions
attachments
content_extractions

topics
note_topics
tags
note_tags
note_links

rules
ai_conversations
ai_messages
ai_runs
approval_requests
```

Key invariants:

- Every Drive-backed note or attachment has an immutable `drive_file_id`.
- A workspace/user owns one configured Drive root, subject to the chosen collaboration model.
- Deletes are soft deletes in the application; Drive trash is used instead of permanent deletion by default.
- A content version records Drive revision/checksum, extraction status, and timestamps.
- A note may have zero or many topics and tags.

## Rules and Authorization

### Rule Representation

Represent rules in a single table rather than special-case global and topic tables:

```text
rules
- id
- workspace_id
- scope_type          # global | topic | note
- scope_id            # null for global
- operation           # read | create | update | delete | summarize | organize | ask
- effect              # instruction | allow | deny
- instruction
- priority
- enabled
- version
- created_by
- created_at
```

Rules are user/product behavior instructions, not a replacement for authorization. Authorization remains deterministic application logic based on workspace membership, Drive capabilities, and API validation.

### Rule Resolution

For an operation on a note, resolve rules in this order:

```text
Platform safety and authorization
    → Workspace global rules
    → Ancestor-topic rules
    → Direct-topic rules
    → Note-specific rules
```

More-specific instructions may refine broader instructions. An explicit `deny` wins over an `allow`. Platform safety, user permissions, and Drive capabilities cannot be overridden by note or topic rules.

Persist the resolved rule IDs and versions with each AI run. This makes outputs explainable and enables audit/replay after rules change.

## AI Request Flow

```mermaid
sequenceDiagram
    participant U as User
    participant API as Application API
    participant R as Rule resolver
    participant X as Content extractor/search
    participant G as Grok provider adapter
    participant A as Approval service
    participant D as Google Drive

    U->>API: Ask or request an action
    API->>R: Resolve global/topic/note rules
    API->>X: Fetch selected and permitted content
    API->>G: Send minimal permitted context + instructions
    G-->>API: Structured answer or proposed action
    alt Read-only response
        API-->>U: Answer with file/section citations
    else Write, move, or delete proposal
        API->>A: Create approval request
        A-->>U: Show preview and confirm/cancel controls
        U->>A: Confirm
        A->>D: Apply approved Drive change
        A-->>API: Record audit result
    end
```

AI actions use structured proposals, not free-form direct database or Drive commands. A proposal identifies target IDs, expected revisions, intended operation, preview, and reasons. The backend validates the proposal against permissions, effective rules, and current Drive state before execution.

### AI Approval Policy

There is one approval-gated operating model. Read-only assistant requests execute after normal permission checks. Every create, edit, organize, or delete request is persisted as a structured proposal and requires explicit user approval before execution. The approval screen presents the action, an immutable before snapshot when a note is targeted, and the proposed result; the resulting execution is recorded in the audit trail.

Actions that always require confirmation include:

- Trashing, deleting, or permanently deleting a note, attachment, folder, topic, tag, rule, or Drive item.
- Replacing or overwriting existing note/file content, including destructive merge or bulk rewrite operations.
- Bulk changes that affect multiple items, unless the user has separately approved that exact bounded batch.
- Moving content outside the configured `AI Notes` root or changing a Drive item's owner, sharing state, permissions, or audience.
- Sending content to a new external destination, publishing/exporting it, or changing retention settings.
- Changing global/topic rules, OAuth connections, or access controls.

## Commands and Provider Adapter

Reuse the household project's architectural pattern, not its household-specific routes or Groq client:

- Keep explicit assistant commands (`/create`, `/update`) separate from response-mode answer selection; do not infer write actions from prompt keywords.
- Keep provider calls behind a `GenerativeAiProvider` interface.
- Keep the API layer thin; services validate inputs and execute deterministic domain operations.
- Log only scoped, privacy-safe operational data. Do not log tokens, credentials, full note bodies, attachment contents, or raw provider payloads by default.

Initial routes:

```text
search_notes
answer_from_notes
summarize
extract_tasks
create_note
update_note
trash_note
organize_notes
manage_topics
unsupported
```

The client supplies an explicit `/create` or `/update` command for note changes and
selects up to ten notes first: create uses them as context, while update generates one
independently approvable proposal per selected note. All other prompts use the selected Notes, General, or Combined
response mode; no write action is inferred from prompt keywords.
Section-only updates are further split into independently approvable section changes.

The implemented Groq adapter uses Chat Completions with bearer authentication,
server-side or encrypted personal credentials, configurable model/base URL/timeouts,
structured JSON outputs, bounded model fallback, local schema validation, and a
provider-independent test double. It sends selected source content or bounded
workspace-retrieved chunks after Drive-backed revision checks, plus applicable
instructions. The local semantic router has no hosted API call.

## Sync and Content Processing

### Ingestion

1. Upload or create a file in the configured Drive root.
2. Keep the Drive file ID when the application needs a stable reference; fetch
   current MIME type, parent, ownership, capability, and revision data from
   Drive when needed.
3. Queue extraction appropriate to the MIME type.
4. Store extracted text, section boundaries, page references, and extraction status.
5. Index extracted text with PostgreSQL full-text search.
6. Surface citations using Drive file ID plus a page/section range.

For the first release, support Markdown/text and PDFs; image and other binary
sources are rejected. PDFs use Docling with RapidOCR text extraction and
CodeFormulaV2 formula conversion before chunking;
Google Docs are exported for extraction.

### Drive state

Drive remains authoritative. Do not build a local metadata mirror or background
reconciliation worker. When an operation needs current state, fetch it from Drive;
when content is needed locally for search or processing, download it explicitly
and retain only the derived extraction data required by the feature.

## MVP Delivery Plan

1. **Complete:** Establish the repository structure and document it in `docs/ARCHITECTURE.md`.
2. **Complete:** Implement Google sign-in, encrypted OAuth connection storage, and scoped Drive root creation/discovery.
3. **Complete:** Implement the PostgreSQL schema, migrations, deployment configuration, and minimal Drive integration (root/stable-ID references only; no local Drive mirror).
4. **Complete:** Implement creation/upload, viewing, rename/move, trash/restore, and manual synchronization.
5. **Complete:** Add native Markdown/text plus Docling RapidOCR/CodeFormulaV2 PDF text/formula extraction,
   citation chunks, local embeddings, selected-source and workspace-wide hybrid retrieval.
6. **Complete:** Add Drive-folder operations, topics, tags, note links/backlinks, and deterministic rule resolution with focused tests.
7. **Complete:** Added an explicit-action/keyword assistant router and Groq adapter behind a provider contract.
8. **Complete:** Added selected-note and selected-attachment answers, summaries, and task extraction with validated Drive revision citations.
9. **Complete:** Added allowlisted AI proposals, confirmation controls, stale-revision validation, deterministic execution, and audit history.
10. **Complete:** Workspace-open/manual reconciliation compares Drive revisions and
    re-indexes changed sources idempotently; safe Drive reads and updates retry
    transient failures; the client shows extraction status and can re-index a current source.
    configured Drive change notifications prompt the same reconciliation, and interrupted
    approvals enter safe user-dismissable recovery rather than being replayed.
    do not add a local Drive mirror.
11. **Deferred:** Revisit embeddings only after the MVP’s lexical search and citation quality are validated.

## Open Decisions

1. Is the first release personal-only, or do we need shared workspaces from the start?
2. Can users freely reorganize and edit content directly in Drive? This plan assumes yes.
3. Which Groq models and rate budgets should production configure?
4. Is Markdown the canonical editable note format, or should notes be native Google Docs?
5. Which uploads are in scope initially: PDFs/images only, or audio/video as well?
6. Do topic rules only add constraints, or may they override global instructions when not conflicting with a denial?
7. How long should trashed content, extraction text, AI audit records, and OAuth connection metadata be retained?
8. What content is permitted to leave the application boundary and be sent to the AI provider?
9. Should AI answers default to the active folder/topic, selected files, or the entire permitted workspace?
10. What are the maximum file size, monthly storage, AI-token, and request-rate budgets?

## Deferred Embedding Plan

When semantic search is reintroduced, add embeddings for extracted content chunks in PostgreSQL with `pgvector`. Maintain `content_extractions` and stable chunk/page/section identifiers now so the future embedding job can be additive: read extracted text, generate a vector, write it to a `content_embeddings` table, and blend vector ranking with full-text ranking.

Do not make current CRUD, rule resolution, Drive synchronization, or citations depend on embeddings.
