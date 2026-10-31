# AI Notes — Milestone Review

This review records the implementation state documented in the repository as of
October 22, 2026. It is based on the delivery plan, architecture map, implemented
API/mobile code, schema migrations, and focused tests. Google Drive is the
canonical store for user-visible content; the application stores stable Drive
references and its own metadata, rather than a local Drive mirror.

## Plan Navigation Graph

```mermaid
flowchart TD
    O[Overview and status] --> D[Delivery dependency graph]
    D --> C[Completed milestones: 1-4, 6-9]
    C --> U[Upcoming milestones: 5 and 10]
    U --> F[Deferred milestone: 11]
    F --> E[Evidence and review notes]
```

## Quick Line Map

- Overview and status — line 28
- Delivery dependency graph — line 38
- Milestone details — line 67
- Upcoming and deferred work — line 268
- Evidence and review notes — line 300

## Overview and Status

| Status | Milestones | Meaning |
| --- | --- | --- |
| Complete | 1–4, 6–9 | Code, user-facing flows, and focused test coverage are present. Some items still need live Google/Groq or target-device validation before release. |
| Not started | 5, 10 | Planned work with no implemented feature flow yet. |
| Deferred | 11 | Intentionally postponed until lexical-search quality has been measured. |

The next planned implementation target is **Milestone 5: extraction and lexical search**.

## Delivery Dependency Graph

Solid nodes are implemented. Dashed nodes are planned or deferred.

```mermaid
flowchart LR
    M1[1. Foundation] --> M2[2. Google onboarding]
    M1 --> M3[3. Persistence and Drive references]
    M2 --> M4[4. Note and file lifecycle]
    M3 --> M4
    M3 --> M6[6. Organization and rules]
    M4 --> M6
    M1 --> M7[7. Assistant routing and provider]
    M6 --> M8[8. Read-only AI]
    M7 --> M8
    M8 --> M9[9. Approval-gated AI changes]
    M4 -. content extraction .-> M5[5. Extraction and lexical search]
    M5 -. workspace/PDF grounding .-> M8
    M4 -. fresh Drive state and retries .-> M10[10. Drive freshness and operations]
    M5 -. quality validated .-> M11[11. Semantic embeddings]

    classDef complete fill:#dcfce7,stroke:#15803d,color:#14532d;
    classDef planned fill:#fef3c7,stroke:#b45309,color:#78350f;
    classDef deferred fill:#e5e7eb,stroke:#6b7280,color:#374151;
    class M1,M2,M3,M4,M6,M7,M8,M9 complete;
    class M5,M10 planned;
    class M11 deferred;
```

## Milestone Details

### 1. Repository foundation — Complete

**Outcome:** Established the cross-platform product shell and the development
baseline.

- Created an Expo/React Native client for iOS, Android, and web, and a FastAPI
  backend with versioned routes, typed configuration, CORS, request correlation,
  readiness reporting, logging, tests, and local setup.
- Added the architecture map, product plan, application-state diagrams, package
  configuration, and local PostgreSQL Compose configuration.
- Kept the client as a replaceable delivery layer: network calls are centralized
  in `apps/mobile/src/api/client.ts`, while FastAPI delegates business behavior
  to application services.

```mermaid
flowchart LR
    User --> Mobile[Expo client] --> API[FastAPI API]
    API --> Services[Application services]
    Services --> Tests[Focused tests]
    API --> Docs[Architecture and planning docs]
```

### 2. Google onboarding — Complete

**Outcome:** A user can establish a personal workspace and connect the app to a
scoped Google Drive account without exposing OAuth credentials to the client or AI.

- Added authorization-code PKCE in the mobile client, ID-token verification in
  the backend, encrypted OAuth credential storage, and short-lived application
  sessions.
- Implemented token refresh, Google disconnect, session restoration, one
  personal workspace per Google user, and creation/discovery of the `AI Notes`
  Drive root.
- Handles visible same-name root-folder conflicts and retry states. The current
  `drive.file` scope deliberately limits discovery to app-managed or explicitly
  opened/shared Drive items.

```mermaid
sequenceDiagram
    participant U as User
    participant M as Mobile client
    participant A as FastAPI/onboarding service
    participant G as Google OAuth and Drive
    participant P as App database
    U->>M: Start Google sign-in
    M->>G: PKCE authorization
    G-->>M: Authorization code
    M->>A: Exchange code
    A->>G: Verify identity / obtain tokens
    A->>P: Encrypt and save connection + workspace
    A->>G: Find or create AI Notes root
    A-->>M: App session and root status
```

### 3. Persistence and Drive integration — Complete

**Outcome:** Established durable app-owned state while preserving Drive as the
source of truth for user files and folders.

- Added async SQLAlchemy models and a complete Alembic migration chain, with
  SQLite available for lightweight development/testing and PostgreSQL supported
  for deployments.
- Persisted users, workspaces, OAuth connections, Drive-root references, notes,
  versions, attachments, extraction placeholders, organization data, rules,
  conversations/runs, approvals, and audit records.
- Deliberately stores only stable Drive IDs and app metadata—there are no local
  Drive file/folder mirror tables or background reconciliation design.

```mermaid
flowchart LR
    API --> DB[(PostgreSQL or SQLite)]
    API --> Drive[Google Drive]
    DB -->|users, policies, relationships, audit, stable IDs| AppState[App-owned state]
    Drive -->|content, folders, Drive metadata| Canonical[Canonical user content]
```

### 4. Note and file lifecycle — Complete

**Outcome:** Delivered the everyday Drive-backed note and file workflow.

- Implemented create, list, view, edit, rename/move, trash, restore, raw-file
  upload, and recursive manual synchronization through typed API routes and
  mobile controls.
- Each operation updates Drive as appropriate and records only application-owned
  references/version information locally.
- Focused tests exercise Drive-backed lifecycle behavior and manual sync without
  relying on a local Drive mirror.

```mermaid
flowchart LR
    User --> Mobile --> NotesAPI[Notes API]
    NotesAPI --> WorkspaceService[Workspace service]
    WorkspaceService --> Drive[Create / update / move / trash in Drive]
    WorkspaceService --> DB[(Stable IDs and note versions)]
    Drive --> Mobile
```

### 6. Organization and rules — Complete

**Outcome:** Added structured organization and predictable, scoped instructions
for later assistant behavior.

- Supports live Drive folder create/rename/list operations; hierarchical topics;
  tags; note-topic and note-tag assignments; forward links and backlinks.
- Added versioned rules at global, topic, and note scope. Rule resolution is
  deterministic, workspace-scoped, and exposed by API; relevant versions can be
  retained with AI runs for explainability.
- Mobile workspace controls expose compact topic, tag, and rule management.

```mermaid
flowchart TD
    Note --> Topics[Zero or more topics]
    Note --> Tags[Zero or more tags]
    Note --> Links[Forward links / backlinks]
    GlobalRules[Global rules] --> Resolve[Deterministic rule resolution]
    TopicRules[Topic rules] --> Resolve
    NoteRules[Note rules] --> Resolve
    Note --> Resolve
    Resolve --> EffectiveRules[Effective instructions]
```

### 7. Assistant routing and provider — Complete

**Outcome:** Created a safe, provider-independent foundation for AI features.

- Added a typed conservative intent router for explicit or keyword-based routes,
  including answer, summarize, task extraction, creation, update, trash, and
  organization intents; unsupported requests fail closed.
- Kept the model boundary behind a `GenerativeAiProvider` contract. The Groq
  Responses adapter uses structured JSON outputs, schema validation, timeouts,
  bounded retries, server-side secrets, and a provider-independent test double.
- Requests set `store=false`, use an opaque hashed safety identifier, and send
  only explicitly selected content plus applicable instructions.

```mermaid
flowchart LR
    Request --> Router[Typed intent router]
    Router --> Service[Assistant service]
    Service --> Contract[GenerativeAiProvider contract]
    Contract --> GROQ[Groq Chat Completions adapter]
    GROQ --> Structured[Validated answer or proposal]
    Structured --> Service
```

### 8. Read-only AI — Complete

**Outcome:** Users can ask grounded questions, request summaries, and extract
tasks from explicitly selected live Drive notes.

- The assistant loads only selected and permitted notes, resolves applicable
  rules, calls the provider, validates note/revision citations, and persists
  conversations, messages, and runs.
- Read-only results are returned with citations rather than unconstrained
  workspace knowledge. This prevents the AI from silently reading a whole Drive.
- Workspace-wide and PDF grounding are intentionally unavailable until Milestone
  5 supplies extracted, searchable content.

```mermaid
sequenceDiagram
    participant U as User
    participant A as Assistant service
    participant D as Google Drive
    participant R as Rule resolver
    participant G as Groq adapter
    U->>A: Ask about selected notes
    A->>D: Load selected permitted notes
    A->>R: Resolve effective rules
    A->>X: Send minimal grounded context
    X-->>A: Answer + citations
    A->>A: Validate citations and persist run
    A-->>U: Grounded response
```

### 9. Approval-gated AI changes — Complete

**Outcome:** AI-generated writes and organization changes are proposed first,
then executed only through a deterministic, auditable approval path.

- Supports allowlisted note, topic, and tag proposals; creates persisted previews
  and presents approve/reject controls in the mobile workspace.
- The backend checks permissions, effective rules, proposal shape, current Drive
  revision, and operation allowlisting before it executes an approved change.
- Read-only requests execute after normal permission checks. Every write is a
  structured proposal that requires explicit confirmation before execution.
- Records audit history and detects stale Drive revisions instead of overwriting
  changed content.

```mermaid
flowchart LR
    Prompt --> Provider[AI provider]
    Provider --> Proposal[Structured allowlisted proposal]
    Proposal --> Preview[Persisted preview]
    Preview --> Decision{User decision}
    Decision -->|Reject| AuditReject[Record rejection]
    Decision -->|Approve| Validate[Check rules, permission, and Drive revision]
    Validate --> Execute[Deterministic Drive/app change]
    Execute --> AuditSuccess[Record audit result]
```

## Upcoming and Deferred Work

### 5. Extraction and lexical search — Not started

This is the immediate next milestone. It will extract Markdown/text and PDF
content, preserve section/page boundaries and extraction status, index derived
text with PostgreSQL full-text search, and return citations based on Drive file
IDs plus page/section ranges. It unlocks workspace-wide and PDF-grounded AI.

```mermaid
flowchart LR
    DriveFile[Drive file] --> Fetch[Explicit download/export]
    Fetch --> Extract[Text/PDF extraction]
    Extract --> Store[(Derived extraction records)]
    Store --> FTS[PostgreSQL lexical index]
    FTS --> Results[Search results with citations]
    Results --> AI[Workspace/PDF grounded AI]
```

### 10. Drive freshness and operations — Complete

Workspace entry and manual Sync now fetch the current Drive tree, compare known
note and attachment revisions, and enqueue idempotent re-indexing for changed
sources. Safe Drive reads and updates retry transient provider failures. Change
Configured HTTPS Drive changes watches now prompt the same current-state
reconciliation after channel-token validation. Interrupted approvals transition
to a safe user-dismissable recovery state rather than being replayed. The client
shows each current source's extraction state, can re-index it without touching the
canonical Drive file, and displays durable job/failure metrics; the design still
has no local metadata mirror or reconciliation worker.

### 11. Semantic embeddings — Deferred

Vector search is explicitly not part of the current MVP. After Milestone 5’s
lexical search and citation quality are validated, embeddings may be added
additively using stable extraction/chunk identifiers and PostgreSQL `pgvector`.
It must not require moving user files or replacing the lexical search baseline.

## Evidence and Review Notes

- **Plan/status source:** `docs/PLANNING.md` identifies Milestones 1–4 and 6–9
  as complete, 5 and 10 as not started, and 11 as deferred.
- **Implementation evidence:** FastAPI routes and services cover onboarding,
  Drive lifecycle, organization, assistant requests, and approvals; the Expo
  workspace panel exposes their primary flows.
- **Test evidence:** backend tests cover health/correlation, onboarding,
  persistence, Drive-backed lifecycle/sync, organization and rule resolution,
  explicit assistant commands/citations, approvals, stale revisions, auto-mode safeguards,
  and the Groq adapter contract. Mobile client tests cover key client behavior.
- **Release validation still needed:** real Google OAuth/Drive credentials,
  target-device UX, target PostgreSQL migration, and live Groq evaluation remain
  environment-dependent follow-up work.

The existing runtime state-flow diagram in `docs/ARCHITECTURE.md` remains
accurate: this review adds a delivery-history view and does not change runtime
behavior.
