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
    E --> F[Router and provider adapter]
    F --> G[Sync and content processing]
    G --> H[MVP delivery plan]
    H --> I[Open decisions]
    I --> J[Deferred embedding plan]
```

## Quick Line Map

- Status and assumptions — line 35
- Implementation progress — line 45
- Product scope — line 66
- Storage and Google Drive ownership — line 94
- Domain model — line 165
- Rules and authorization — line 219
- AI request flow — line 259
- Router and provider adapter — line 309
- Sync and content processing — line 336
- MVP delivery plan — line 358
- Open decisions — line 372
- Deferred embedding plan — line 385

## Status and Assumptions

- Milestones 1 through 4 and 6 are implemented: the foundation, Google onboarding,
  persistence, Drive-backed note/file lifecycle, and deterministic organization
  and rules. See `docs/ARCHITECTURE.md` for the runtime map.
- The first release currently assumes one personal workspace per Google user.
- Semantic embeddings and vector search are deliberately deferred. The design retains stable identifiers and extraction records so they can be added later without moving user files.
- The product uses Expo/React Native for iOS, Android, and web, with Google Drive as user-owned file storage.
- “Grok API” is assumed to mean xAI's Grok API. The existing household project uses a different provider, Groq; its routing pattern can be adapted but its provider implementation must not be copied as an xAI client.

## Implementation Progress

| Milestone | Status | Implemented | Remaining |
| --- | --- | --- | --- |
| 1. Repository foundation | Complete | Expo/React Native client, FastAPI service, tests, local setup, architecture map, and state-flow diagrams. | No milestone work remains; keep documentation synchronized as behavior changes. |
| 2. Google onboarding | Complete | PKCE sign-in, Google ID-token verification, encrypted OAuth storage, app sessions, token refresh/disconnect, personal workspaces, Drive root provisioning, visible conflict handling, and retry/session restoration. | Configure real Google OAuth credentials and perform live provider validation in each target environment. |
| 3. Persistence and Drive integration | Complete | Async SQLAlchemy models, full Alembic migration chain, local SQLite support, PostgreSQL driver/configuration, app-owned content/organization/policy/audit tables, and minimal Drive ID references without a local Drive mirror. | Validate the migration against each target PostgreSQL deployment before release. |
| 4. Note and file lifecycle | Complete | Drive-backed create/upload, view/edit, rename/move, trash/restore, recursive manual synchronization, typed APIs, mobile controls, and focused tests. | Perform live-provider validation against representative file types and target devices. |
| 5. Extraction and lexical search | Not started | — | Markdown/text and PDF extraction plus PostgreSQL full-text search and citations. |
| 6. Organization and rules | Complete | Live Drive-folder operations, hierarchical topics, tags, note assignments, links/backlinks, versioned global/topic/note rules, deterministic resolution, APIs, compact mobile controls, and focused tests. | Perform live-provider UX validation and expand mobile relationship editing as usage feedback warrants. |
| 7. Assistant routing/provider | Not started | — | Typed assistant router contract and xAI Grok provider adapter. |
| 8. Read-only AI | Not started | — | Summaries, task extraction, and grounded answers with citations. |
| 9. Approval-gated AI changes | Not started | — | Structured proposals, confirmation controls, execution validation, and audit history. |
| 10. Drive freshness and operations | Not started | — | On-demand freshness checks, operation retries, and monitoring where needed; no local Drive mirror. |
| 11. Semantic embeddings | Deferred | Stable identifiers and extraction records are planned to preserve an additive path. | Reassess only after lexical search and citation quality are measured. |

The next implementation target is milestone 5: extract Markdown/text and PDF
content and add PostgreSQL lexical search with citations. Google Drive remains
the canonical source for file content and Drive metadata; the application stores
only stable references and app-owned relationships.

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
| Topics, tags, note links, and rule inheritance | PostgreSQL | These are many-to-many or graph-like relationships, not reliably represented by folders. |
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

### AI Operating Modes and Approval Policy

The user selects one workspace-level operating mode. Default new workspaces to **Manual**. A user can change the mode only through an explicit setting; the selected mode and the reason for each executed action are recorded in the audit trail.

| Mode | Read-only requests | Create/edit/organize requests | Potentially harmful requests |
| --- | --- | --- | --- |
| Manual | Execute after normal permission checks. | Always show a preview and require approval before execution. | Always show a preview and require approval before execution. |
| Auto | Execute after normal permission checks. | Execute only if classified as low-risk and reversible; preserve a prior version and audit the action. | Always show a preview and require approval before execution. |

Potentially harmful requests always require confirmation in both modes. They include:

- Trashing, deleting, or permanently deleting a note, attachment, folder, topic, tag, rule, or Drive item.
- Replacing or overwriting existing note/file content, including destructive merge or bulk rewrite operations.
- Bulk changes that affect multiple items, unless the user has separately approved that exact bounded batch.
- Moving content outside the configured `AI Notes` root or changing a Drive item's owner, sharing state, permissions, or audience.
- Sending content to a new external destination, publishing/exporting it, or changing retention settings.
- Changing global/topic rules, OAuth connections, access controls, or the AI operating mode.

In Auto mode, examples of permitted low-risk actions are creating a new note explicitly requested by the user, adding tags/topics, adding a note link, or moving a single item within the `AI Notes` root when the action does not overwrite content or alter sharing. The backend must reject any action it cannot confidently classify as low-risk and instead request approval.

## Router and Provider Adapter

Reuse the household project's architectural pattern, not its household-specific routes or Groq client:

- Keep a small `AssistantQueryRouter` interface that produces a typed route/intent decision.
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
organize_notes
manage_topics
unsupported
```

Before embeddings are introduced, start with explicit user actions and a conservative keyword/rule-based intent mapper. This is predictable, testable, and avoids coupling the first release to an embedding model.

Implement an xAI Grok adapter only after confirming the target API, selected model, authentication method, context limits, expected response schema, data-retention requirements, and cost limits. It should support timeouts, retries, rate limits, schema validation, and a provider-independent test double.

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

For the first release, support Markdown/text, PDFs, and common image formats. Images require OCR before they become searchable. Google Docs should be exported for extraction; binary Drive files are downloaded as media.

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
5. **Not started:** Add Markdown/text and PDF extraction plus PostgreSQL full-text search.
6. **Complete:** Add Drive-folder operations, topics, tags, note links/backlinks, and deterministic rule resolution with focused tests.
7. **Not started:** Extract/adapt the assistant router contract and add the xAI Grok provider adapter.
8. **Not started:** Implement read-only AI operations with citations.
9. **Not started:** Add approval-gated AI write/organize/delete proposals and audit history.
10. **Not started:** Add on-demand Drive freshness checks and failure/retry monitoring where required; do not add a local Drive mirror.
11. **Deferred:** Revisit embeddings only after the MVP’s lexical search and citation quality are validated.

## Open Decisions

1. Is the first release personal-only, or do we need shared workspaces from the start?
2. Can users freely reorganize and edit content directly in Drive? This plan assumes yes.
3. Is xAI Grok confirmed as the provider, rather than Groq?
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
