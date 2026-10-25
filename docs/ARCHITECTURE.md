# AI Notes Architecture

## Repository Map

```text
ai-note-taker/
├── apps/
│   ├── api/                       # FastAPI service and backend tests
│   └── mobile/                    # Expo React Native client for iOS/Android/web
├── docs/
│   ├── ARCHITECTURE.md            # Runtime design, file map, and state flow
│   └── PLANNING.md                # Product plan and delivery milestones
├── .editorconfig                  # Shared editor whitespace defaults
├── .gitignore                     # Generated and secret-file exclusions
├── compose.yaml                   # Local PostgreSQL service
└── README.md                      # Local setup and verification commands
```

### Backend files

- `apps/api/pyproject.toml` declares the API package, runtime dependencies, and
  test/lint tooling. The package uses a `src` layout so imports behave the same
  in development and an installed deployment.
- `apps/api/src/ai_notes/main.py` constructs FastAPI, applies CORS, adds request
  correlation, and mounts versioned routers. Future feature routers should stay
  thin and delegate deterministic behavior to application services.
- `apps/api/src/ai_notes/core/config.py` is the typed environment boundary.
  Secrets must be added through settings and environment files, never committed.
- `apps/api/src/ai_notes/core/security.py` encrypts provider credentials with
  Fernet and issues short-lived, versioned application-session JWTs.
- `apps/api/src/ai_notes/core/logging.py` configures operational logging.
  Request logs carry `scope=system` and a request or operation identifier.
- `apps/api/src/ai_notes/db/models.py` defines onboarding records plus app-owned
  note references, versions/extractions, idempotent ingestion jobs,
  citation-aware chunks, embedding state, topics/tags/links, rules, AI audit
  records, and approvals. It intentionally has no Drive file/folder mirror;
  `db/session.py` owns the async SQLAlchemy engine and session factory.
- `apps/api/src/ai_notes/api/dependencies.py` authenticates bearer sessions,
  resolves their personal workspace, and provides onboarding/workspace services.
  `routes/auth.py` serves platform-specific public OAuth configuration from API
  settings and exposes the onboarding endpoints; `routes/drive.py` serves Drive flows.
- `apps/api/src/ai_notes/api/routes/notes.py` exposes Drive-backed note CRUD,
  raw file upload, trash/restore, manual synchronization, current extraction
  status, explicit re-index controls, and workspace-scoped operational metrics.
  `organization.py`
  exposes folder, topic, tag, link/backlink, and rule operations; `assistant.py`
  exposes grounded assistant requests and approval decisions.
- `apps/api/src/ai_notes/services/ingestion.py` provides provider-neutral native
  text plus local Docling PDF/image-to-Markdown extraction, Unicode normalization,
  structure-first citation chunks with heading-aware retrieval text, durable
  idempotent jobs, and local embedding persistence. `services/retrieval.py`
  performs revision-scoped lexical/cosine hybrid retrieval for assistant grounding.
- `apps/api/src/ai_notes/services/onboarding.py` orchestrates sign-in, encrypted
  connection updates, token refresh, root conflicts, creation, and disconnect.
  `services/workspace.py` enforces lifecycle behavior, organization ownership,
  relationships, and deterministic rule resolution.
- `apps/api/src/ai_notes/services/assistant_router.py` maps explicit, local
  embedding-scored, or conservative keyword intents to typed routes. `services/assistant.py` loads
  selected Drive notes, resolves rules, persists AI audit records, validates
  citations/proposals, and executes approved operations with revision checks.
  Interrupted executions are recovered to an explicit safe-dismiss state rather
  than replayed automatically.
- `apps/api/src/ai_notes/integrations/google_oauth.py` and `google_drive.py` are
  the Google provider adapters. New app-created notes are native Google Docs;
  Markdown headings are mapped to Docs heading styles so the Docs outline is available,
  then reconstructed as Markdown for the existing editor and ingestion boundary.
  `generative_ai.py` provides the model-independent
  contract and Groq Chat Completions adapter with structured output validation,
  per-model cooldown fallback, and bounded retries. `ai_credentials.py` encrypts
  optional per-user Groq API keys and prefers them to the server key.
- `apps/api/alembic/` contains the migration environment, onboarding schema, and
  complete MVP persistence migration. Local SQLite may auto-create tables;
  deployed PostgreSQL uses Alembic.
- `apps/api/src/ai_notes/api/routes/health.py` exposes service readiness without
  touching user data or external services.
- `apps/api/tests/` verifies health, request correlation, encrypted credentials,
  onboarding, persistence, Drive-backed lifecycle/sync, organization assignments,
  links/backlinks, rule resolution, assistant routing, grounded citations, and
  approval execution without Drive mirror tables.

### Frontend files

- `apps/mobile/package.json` and `package-lock.json` pin the Expo SDK, React
  Native, web runtime, Router, checks, and repeatable npm dependency graph.
- `apps/mobile/app.json` holds cross-platform Expo metadata and native settings;
  `tsconfig.json` and `eslint.config.js` enforce strict types and Expo linting.
- `apps/mobile/AGENTS.md` contains SDK-specific contribution rules inherited
  from the official Expo template. `LICENSE` retains the template license.
- `apps/mobile/src/app/_layout.tsx` is the Expo Router root and provides native
  safe-area context plus shared stack configuration.
- `apps/mobile/src/app/index.tsx` is the current home route. It renders onboarding
  and the connected workspace while owning service loading states.
- `apps/mobile/src/api/client.ts` is the only network boundary. Feature code
  should use typed functions from this module instead of calling `fetch` directly.
- `apps/mobile/src/auth/use-google-onboarding.ts` runs Google authorization-code
  PKCE, exchanges the result through FastAPI, resumes sessions, and provisions
  the Drive root. `session-storage.ts` uses native secure storage and web
  session-only storage for the application token.
- `apps/mobile/src/components/StatusCard.tsx` presents API availability with
  accessible text and native controls shared by mobile and web.
- `apps/mobile/src/components/WorkspacePanel.tsx` provides note editing,
  file upload, trash/restore, manual sync, extraction status/re-index controls,
  an operational summary, and compact topic, tag, and rule
  controls plus selected-source or workspace-grounded assistant and approval controls for an
  authenticated workspace.
- `apps/mobile/src/theme.ts` contains reusable color and spacing tokens.
- `apps/mobile/tests/` covers client behavior and important rendered states.
- `apps/mobile/assets/` contains the generated application, splash, adaptive
  Android, monochrome, and web favicon PNG assets referenced by `app.json`.
- `apps/mobile/.env.example` documents the public API URL expected at build
  time; `.gitignore` excludes Expo output, local secrets, and native builds.

### Root and documentation files

- `AGENTS.md` defines project execution and verification rules. It is project
  guidance rather than shipped runtime code.
- `.editorconfig` and `.gitignore` keep formatting consistent and exclude local
  environments, caches, build artifacts, and secrets.
- `compose.yaml` provides a local PostgreSQL service for migration and deployment
  parity checks; SQLite remains available for lightweight development and tests.
- `README.md` contains the runnable local setup. `docs/PLANNING.md` defines the
  product scope and ordered milestones; this document maps implemented flow.

## Runtime Boundaries

The Expo client is a replaceable delivery layer. FastAPI owns validation and
orchestration; application services own business rules; PostgreSQL owns
application data and encrypted connections; Google Drive remains canonical for
user-visible content and Drive metadata. The application does not maintain a
local Drive file/folder mirror. Provider-specific Google and Groq code remains
behind gateway contracts.

## Application State Flow

The current implementation indexes native text plus locally converted PDF/image
Markdown into citation-aware, heading-aware chunks, persists local BGE Small
embeddings when the bundled local model is available, and uses hybrid retrieval
for current selected sources or workspace-wide indexed revisions. Workspace results
are re-checked through Drive-backed access before becoming model context. Attachment
citations preserve their Drive identity; PDF page-level citation mapping remains deferred.

```mermaid
flowchart TD
    U[User on iOS, Android, or web] --> M[Expo React Native client]
    M -->|health, public OAuth config, and PKCE code| API[FastAPI HTTP layer]
    API --> C[Typed configuration]
    API --> L[Correlated system logs]
    API --> AUTH[Google OAuth service]
    AUTH -->|verified identity and tokens| API
    API --> ENC[Fernet credential encryption]
    ENC --> PG[(PostgreSQL / local SQLite)]
    PG --- SCHEMA[App records schema; stable Drive IDs only]
    API -->|scoped access token| D[Google Drive]
    D -->|HTTPS changes notification| API
    D -->|discover or create app root| API
    API -->|app session and root status| M
    M -->|workspace open or manual Sync| API
    API --> S[Workspace application service]
    S -->|app metadata and policy| PG
    S -->|native Docs with outline headings; files and folders| D
    D -->|current revisions| S
    S --> R[Deterministic rule resolution]
    R --> PG
    S --> J[Idempotent extraction job]
    S -->|renew changes watch when configured| D
    J --> PG
    J --> W[Idempotent ingestion and retry]
    W -->|normalize, chunk, and locally embed text or Docling Markdown| PG
    PG --> O[Workspace operational metrics]
    O -->|status and recoverable failures| M
    PG --> H[Hybrid lexical and cosine retrieval]
    H -->|selected or workspace-current chunks| Q
    S --> Q[Explicit or local embedding intent router]
    Q -->|original notes plus retrieved chunks| X[Groq provider dispatcher]
    X -->|structured proposal or answer| S
    S -->|answer, citations, or preview| M
    M -->|approve or reject| A[Approval service]
    A -->|validated approved change| S
```

### Current and planned user journey

```mermaid
stateDiagram-v2
    [*] --> ServiceCheck
    ServiceCheck --> SignIn: API available
    ServiceCheck --> Retry: API unavailable
    Retry --> ServiceCheck
    SignIn --> TokenExchange: authorization code + PKCE
    TokenExchange --> DriveSetup: verified identity + encrypted connection
    DriveSetup --> Conflict: AI Notes folder already exists
    DriveSetup --> Reconcile: root created
    Conflict --> DriveSetup: user resolves name conflict
    Reconcile --> Library: current Drive tree and revisions checked
    Library --> EditNote: create or open note
    Library --> Upload: add PDF/image
    Library --> Organize: folder/topic/tag/link/rule
    EditNote --> Sync: save as native Docs heading styles
    Organize --> Sync: persist relation or Drive folder
    Upload --> Extract: durable ingestion job
    EditNote --> Extract: changed revision job
    Library --> Reindex: inspect current extraction status
    Reindex --> Extract: discard derived current revision and retry
    Extract --> Chunks: native text or Docling Markdown normalized, cited, and embedded
    Chunks --> Library: show operational summary
    Chunks --> Search: hybrid retrieval for selected sources or workspace-current revisions
    Library --> AskAI: select permitted sources or enable workspace search
    AskAI --> Answer: read-only response with citations
    AskAI --> Approval: cited write/organize proposal
    Approval --> Sync: revision check, update, then re-ingest
    Approval --> Library: cancel
    Sync --> Reconcile: workspace open or manual sync
    Reconcile --> Extract: changed current revision
    Library --> Recovery: interrupted approval detected
    Recovery --> Library: safely dismiss, then submit again if desired
```

### Drive scope limitation

The implemented OAuth request uses `drive.file`, so root discovery sees folders
created by this app or deliberately opened/shared with it. It cannot inspect an
arbitrary user-created same-name folder elsewhere in Drive. A visible unmanaged
match still blocks creation, while app-owned roots are identified by
`appProperties` and reused. A global name guarantee would require the broader
restricted Drive metadata scope and its associated consent and verification.

## Change Rules

- Keep HTTP, domain, persistence, worker, and external adapters separate.
- Add focused tests with every runtime behavior change.
- Never log note bodies, file contents, OAuth tokens, credentials, or provider
  payloads. User/workspace operations must carry normalized actor and workspace
  context once those concepts are implemented.
- Update the diagrams and file descriptions whenever runtime flow changes.
