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
  note references, versions/extractions, topics/tags/links, rules, AI audit
  records, and approvals. It intentionally has no Drive file/folder mirror;
  `db/session.py` owns the async SQLAlchemy engine and session factory.
- `apps/api/src/ai_notes/api/dependencies.py` authenticates bearer sessions,
  resolves their personal workspace, and provides onboarding/workspace services.
  `routes/auth.py` and `routes/drive.py` expose the onboarding endpoints.
- `apps/api/src/ai_notes/api/routes/notes.py` exposes Drive-backed note CRUD,
  raw file upload, trash/restore, and manual synchronization. `organization.py`
  exposes folder, topic, tag, link/backlink, and rule operations.
- `apps/api/src/ai_notes/services/onboarding.py` orchestrates sign-in, encrypted
  connection updates, token refresh, root conflicts, creation, and disconnect.
  `services/workspace.py` enforces lifecycle behavior, organization ownership,
  relationships, and deterministic rule resolution.
- `apps/api/src/ai_notes/integrations/google_oauth.py` and `google_drive.py` are
  the provider adapters. They keep Google HTTP details outside API/domain code.
- `apps/api/alembic/` contains the migration environment, onboarding schema, and
  complete MVP persistence migration. Local SQLite may auto-create tables;
  deployed PostgreSQL uses Alembic.
- `apps/api/src/ai_notes/api/routes/health.py` exposes service readiness without
  touching user data or external services.
- `apps/api/tests/` verifies health, request correlation, encrypted credentials,
  onboarding, persistence, Drive-backed lifecycle/sync, organization assignments,
  links/backlinks, and rule resolution without Drive mirror tables.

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
  file upload, trash/restore, manual sync, and compact topic, tag, and rule
  controls for an authenticated workspace.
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
local Drive file/folder mirror. Provider-specific Google code is behind gateways,
and future xAI code will follow the same boundary.

## Application State Flow

The current implementation completes the solid paths. Dashed nodes represent
planned extraction and AI milestones.

```mermaid
flowchart TD
    U[User on iOS, Android, or web] --> M[Expo React Native client]
    M -->|health and PKCE code| API[FastAPI HTTP layer]
    API --> C[Typed configuration]
    API --> L[Correlated system logs]
    API --> AUTH[Google OAuth service]
    AUTH -->|verified identity and tokens| API
    API --> ENC[Fernet credential encryption]
    ENC --> PG[(PostgreSQL / local SQLite)]
    PG --- SCHEMA[App records schema; stable Drive IDs only]
    API -->|scoped access token| D[Google Drive]
    D -->|discover or create app root| API
    API -->|app session and root status| M
    M -->|note, file, and organization commands| API
    API --> S[Workspace application service]
    S -->|app metadata and policy| PG
    S -->|canonical content and folders| D
    S --> R[Deterministic rule resolution]
    R --> PG
    S -. extraction jobs .-> W[Worker]
    W -. extracted text .-> PG
    S -. permitted context .-> X[xAI provider adapter]
    X -. proposal or answer .-> S
    S -. approval preview .-> M
```

### Planned user journey

```mermaid
stateDiagram-v2
    [*] --> ServiceCheck
    ServiceCheck --> SignIn: API available
    ServiceCheck --> Retry: API unavailable
    Retry --> ServiceCheck
    SignIn --> TokenExchange: authorization code + PKCE
    TokenExchange --> DriveSetup: verified identity + encrypted connection
    DriveSetup --> Conflict: AI Notes folder already exists
    DriveSetup --> Library: root created
    Conflict --> DriveSetup: user resolves name conflict
    Library --> EditNote: create or open note
    Library --> Upload: add PDF/image
    Library --> Organize: folder/topic/tag/link/rule
    EditNote --> Sync: save to Drive
    Organize --> Sync: persist relation or Drive folder
    Upload --> Extract: queue worker
    Extract --> Search: index extracted text
    Library --> AskAI: select permitted content
    AskAI --> Answer: read-only response with citations
    AskAI --> Approval: write/organize proposal
    Approval --> Sync: confirm
    Approval --> Library: cancel
    Sync --> Library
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
