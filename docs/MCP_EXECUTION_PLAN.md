# MCP Incremental Execution Plan and Owner Decisions

> **Status:** Increments 0–5 are verified. Increment 3 has completed its deployed Cursor
> accessibility gate; additional host-matrix coverage is follow-up verification, not a blocker.
> Increments 0–7 are verified. Increment 8 is in progress. Increment 9 has not started.
> Detailed architecture, tool contracts, security rules, and proposed state flows remain in
> [`MCP_IMPLEMENTATION_PLAN.md`](MCP_IMPLEMENTATION_PLAN.md).

## Plan Navigation Graph

```mermaid
flowchart TD
    A[Recorded owner decisions D1-D7] --> B[Execution rules]
    B --> C[Increment 0: baseline and protocol spike]
    C --> D[Increment 1: retrieval strategy]
    D --> E[Increment 2: LangChain knowledge service]
    E --> F[Increment 3: authenticated read-only MCP]
    C --> G[Increment 4: encrypted sessions]
    F --> H[Increment 5: proposal-only add_to_notes]
    G --> H
    H --> I[Increment 6: browser review]
    H --> J[Increment 7: MCP App]
    I --> K[Increment 8: confirmed writes]
    J --> K
    K --> L[Increment 9: hardening and release]
    L --> M[Completion]
```

## Quick Line Map

- Owner decision checklist — line 45
- Fixed architectural decisions — line 124
- Execution rules — line 144
- Execution roadmap — line 162
- Increments 0–2: foundations — line 177
- Increments 0–4 work log — line 213
- Increments 3–5: MCP and proposals — line 348
- Increments 6–8: review and writes — line 407
- Increment 9: release — line 460
- Verification matrix — line 478
- Work log template — line 494
- Completion criteria — line 514

## Owner Decision Checklist

The owner selected these decisions on 2026-11-27. D5's concrete origins and callback URLs remain
environment configuration to supply before deployed host tests; credentials never belong here.

### D1 — Supported MCP hosts

- **Selected:** Claude, Cursor, and ChatGPT, plus one generic SDK-based Streamable HTTP client for
  protocol conformance.
- **Execution consequence:** Keep tools and service contracts host-neutral; maintain a host matrix
  for transport, OAuth/manual-header authentication, elicitation, Apps, and approval behavior.

### D2 — Website setup and credentials

- **Selected:** Users manage MCP connections from the AI Notes website.
- **OAuth path:** ChatGPT requires OAuth; Auth0 supplies the standards-compliant default cross-host
  flow and AI Notes maps the verified Auth0 subject to the existing user/workspace.
- **Manual-token path:** For Claude/Cursor configurations that support authorization headers, the
  website may create a high-entropy personal access token. Display it once, then store only its
  lookup prefix, strong hash, scopes, user/workspace binding, timestamps, and revocation state.
- **Security boundary:** Never reuse or expose Google access/refresh tokens or AI provider keys.
  The MCP server validates the hash because it never needs to recover a personal token.

### D3 — First-release approval experience

- **Selected alternative:** Require both secure browser review and the MCP App in v1.
- **Execution consequence:** Increment 8 depends on verified Increments 6 and 7. Browser review
  remains the complete fallback when a host cannot render the App.

### D4 — Selected-content limits and persistence

- **Selected:** Maximum 20,000 characters per item; retain the 20-item and 100,000-character total
  session caps and 30-minute active expiry.
- **Persistence decision:** Store exact host-supplied content in a dedicated encrypted,
  workspace-scoped MCP session in PostgreSQL. Do not put it in existing `AiMessage` rows. Approval
  proposals reference the session and retain only the data required for revision-safe execution.
- **Deletion:** Remove encrypted selected content after terminal completion or expiry; retain only
  content-free audit metadata required by policy.
- **Rationale:** This reuses the application's database/cipher infrastructure while giving external
  host content a shorter, explicit lifecycle than web assistant conversation history.

### D5 — Public origins and callbacks

- **Selected recommended policy:** One canonical HTTPS API origin per environment and explicit
  allowlists for MCP host/App origins and OAuth callbacks. Wildcards are prohibited.
- **Deployment input:** Supply development, staging, and production origins/callbacks before their
  host tests. Do not place credentials in this document.

### D6 — Release approach

- **Selected:** Do not use rollout cohorts or cohort gates.
- **Release condition:** Deploy after the complete automated and production-like verification
  matrix passes.
- **Operational safeguard:** Retain a tested global disable and rollback control for incidents;
  this is not a staged cohort rollout.

### D7 — MCP OAuth authorization server

- **Selected:** Auth0 is the external OAuth/OIDC authorization server for MCP.
- **Execution consequence:** AI Notes implements only the MCP OAuth resource-server boundary:
  protected-resource metadata, `401` challenges, Auth0 JWT/JWKS validation, audience/scope
  enforcement, and subject-to-user/workspace mapping. It does not deploy Keycloak, issue OAuth
  tokens, proxy Auth0 authorization/token endpoints, or reuse Google Drive tokens.
- **Tenant posture:** Use a separate Auth0 development/test tenant and a dedicated MCP API
  resource. Keep Dynamic Client Registration disabled unless a supported host demonstrably requires
  it and its open-registration risk is explicitly accepted.

### Decision record

| Decision | Selected option | Owner | Date | Blocking status |
| --- | --- | --- | --- | --- |
| D1 Supported hosts | Claude, Cursor, ChatGPT, generic client | Project owner | 2026-11-27 | Host-neutral implementation |
| D2 Website setup/auth | OAuth plus optional one-time-displayed hash-only PAT | Project owner | 2026-11-27 | ChatGPT uses OAuth |
| D3 First-release UI | Browser review and MCP App both required | Project owner | 2026-11-27 | Browser is fallback |
| D4 Limits/persistence | 20,000 characters/item; encrypted dedicated DB session | Project owner | 2026-11-27 | 20 items, 100,000 total, 30 minutes |
| D5 Origins/callbacks | Explicit allowlists; no wildcards | Project owner | 2026-11-27 | Concrete values are environment config |
| D6 Release approach | No cohorts or cohort gates | Project owner | 2026-11-27 | Full verification plus rollback control |
| D7 MCP OAuth authority | Auth0 external authorization server | Project owner | 2026-11-27 | AI Notes is the MCP resource server, not an OAuth server |

## Fixed Architectural Decisions

- Public tools are exactly `ask_knowledge`, `add_to_notes`, and `confirm_add_to_notes`.
- MCP is a thin Streamable HTTP delivery adapter. MCP handlers contain no retrieval, Drive, model,
  approval, or persistence business logic.
- The existing `BestFitGenerativeAiProvider` and request-scoped `LangChainGenerativeAiProvider`
  remain the only assistant model path. MCP code does not construct chat models directly.
- The website is the MCP connection control plane. OAuth is the default and required for ChatGPT;
  optional manual personal tokens are displayed once and stored only as hashes.
- Auth0 owns OAuth login, consent, authorization-code-with-PKCE, access-token issuance, and signing
  keys. AI Notes validates Auth0 access tokens for its configured MCP audience and scopes only.
- LangChain generates typed answers or proposals only. It does not select MCP tools, authorize
  sources/targets, approve changes, or execute writes.
- LangGraph, agents, memory, model-selected tools, raw search, general knowledge, note creation,
  and host-transcript enumeration are out of scope.
- Google Drive remains canonical. Existing application services own authorization, retrieval,
  revision checks, approval, write execution, recovery, quota, audit, and fallback.
- A multi-note operation is atomic within each note and independently reported across notes; it is
  never described as globally atomic.

## Execution Rules

For every increment:

1. Read the relevant `docs/ARCHITECTURE.md` entries and this file's decision dependencies.
2. Inspect the worktree and preserve unrelated changes.
3. Implement only the increment's deliverables behind the stated exposure boundary.
4. Add focused success-path and regression tests before advancing.
5. Use the repository `.venv` for runtime, tests, dependency changes, and local models.
6. Run focused checks, required regressions, and applicable local-model smoke/evaluation.
7. Emit only privacy-safe 4–5 word logs with the required workspace/actor or system correlation
   fields. Never log prompts, selected content, note bodies, credentials, or full model output.
8. Update `docs/ARCHITECTURE.md` and its Mermaid flow only when active behavior/file ownership
   changes; otherwise record that it remains accurate.
9. Record commands and results in the work log, update this line map if headings move, and stage
   only the increment's files.
10. Stop at the exit gate unless the owner explicitly requests the next increment.

## Execution Roadmap

| Increment | Reviewable outcome | Dependencies | Exposure boundary |
| --- | --- | --- | --- |
| 0 | Baseline and MCP SDK/protocol proof | None | No application route |
| 1 | Shared typed retrieval strategy | 0 | Existing callers only |
| 2 | LangChain-backed grounded knowledge service | 1 | Internal service |
| 3 | Auth0-authenticated read-only MCP | 2, D1, D2, D5, D7 | `ask_knowledge` only |
| 4 | Durable encrypted Add-to-Notes sessions | 0, D4 | Internal/session API |
| 5 | Proposal-only `add_to_notes` | 3, 4 | No Drive writes |
| 6 | Secure browser review | 5, D5 | Human review, no execution |
| 7 | MCP App review enhancement | 5, D1, D3, D5 | Human review, no execution |
| 8 | Narrow confirmed note writes | 6 and 7 | Approved writes only |
| 9 | Hardening and release | 3–8 | Production after verification |

## Increments 0–2: Foundations

### Increment 0 — Baseline and protocol compatibility

Deliverables:

1. Treat D1–D7 as recorded and collect D5 environment URLs plus Auth0 development/test issuer,
   API audience, permissions, and client-registration posture when deployed host testing begins.
2. Capture privacy-safe retrieval, citation, proposal, quota, latency, cost, and fallback baselines.
3. Pin the official MCP Python SDK in the API dependency/lock files.
4. Prove Streamable HTTP initialization, discovery, typed results, annotations, cancellation, and
   safe errors in an isolated harness.
5. Prove FastAPI mounting is compatible with request correlation and lifespan management without
   mounting the route in the active application.

Verification: dependency lock check, LangChain compatibility tests, baseline reproducibility, and
isolated MCP protocol tests.

Exit gate: evidence is recorded, D5 environment values and D7 Auth0 tenant/API values needed for deployed testing are identified,
and no runtime route is exposed.

### Increment 1 — Shared typed retrieval strategy

Deliverables:

1. Extract typed metadata constraints and `broad_document`/`qa_hybrid` selection.
2. Compose existing retrieval, permission, revision, BM25, semantic, and reranking behavior without
   duplication.
3. Preserve create-note broad-document retrieval and current web assistant behavior.
4. Add privacy-safe strategy/candidate-count logging.

Verification: strategy parser/router tests and create-note, retrieval, and assistant regressions.

Exit gate: internal callers obtain authorized, current evidence through either strategy without a
model call or existing behavior change.

### Increments 0–4 Work Log

```text
Increment: 0
Status: verified
Decision dependencies: D1–D6 recorded; D5 still requires explicit dev, staging, and production
  HTTPS API origins plus OAuth/App callback allowlists before deployed host testing.
Files changed: apps/api/pyproject.toml; apps/api/tests/test_mcp_protocol_spike.py;
  docs/MCP_EXECUTION_PLAN.md
Commands run: .venv pip install mcp; focused pytest; pip check
Focused test results: MCP SDK initialization, discovery, annotations, typed results, safe error,
  cancellation propagation, and isolated FastAPI lifespan/mount test passed.
Regression results: LangChain compatibility tests passed.
Local-model result: Existing BAAI bge-small local embedding model loaded; 384-dimension smoke passed.
Warnings/failures: pip reported pre-existing invalid ~umpy distribution warnings; pip check passed.
Architecture/diagram impact: No active route or runtime flow added; current state-flow diagram remains accurate.
Staged files: Pending final staging with Increment 1 files.
Exit gate evidence: mcp 1.30.0 declared and installed in .venv; no project lockfile exists.
Next allowed increment: 1

Increment: 1
Status: verified
Decision dependencies: Increment 0 complete.
Files changed: services/retrieval_strategy.py; services/assistant.py;
  tests/test_retrieval_strategy.py; docs/ARCHITECTURE.md; docs/MCP_EXECUTION_PLAN.md
Commands run: focused pytest, retrieval evaluation pytest, ruff check, local embedding smoke.
Focused test results: Strategy parser/router and privacy-safe scoped candidate-log tests passed.
Regression results: 78 focused protocol, strategy, assistant-output, LangChain, and assistant tests
  passed; 18 retrieval-evaluation tests passed.
Local-model result: Existing BAAI bge-small local embedding model loaded; 384-dimension smoke passed.
Warnings/failures: Initial retrieval-evaluation invocation lacked repository PYTHONPATH; rerun with
  PYTHONPATH=. passed. No code failure remained.
Architecture/diagram impact: Architecture file map updated; existing state-flow diagram remains accurate.
Staged files: Pending final staging.
Exit gate evidence: Typed broad_document/qa_hybrid selection reuses current retrieval paths;
  broad-document create retrieval keeps its existing card-context flow and web assistant regressions pass.
Next allowed increment: 2

Increment: 2
Status: verified
Decision dependencies: Increment 1 complete.
Files changed: services/assistant.py; services/mcp_knowledge.py; tests/test_mcp_knowledge.py;
  docs/MCP_EXECUTION_PLAN.md
Commands run: focused MCP knowledge tests; LangChain/assistant/retrieval regressions; ruff check;
  local embedding smoke.
Focused test results: Requested broad_document and qa_hybrid strategies reach the existing
  notes-answer retrieval boundary; uncited or inaccessible evidence returns deterministic no_evidence.
Regression results: 101 focused MCP, session, Add-to-Notes, LangChain, assistant, and retrieval
  tests passed.
Local-model result: Existing BAAI bge-small local embedding model loaded; 384-dimension smoke passed.
Warnings/failures: No code failures. The full retrieval-evaluation suite remains unavailable because
  its evaluation package is absent from this workspace.
Architecture/diagram impact: No active MCP route or user-visible state-flow change; current diagram remains accurate.
Staged files: Pending final staging with Increment 4 files.
Exit gate evidence: Direct service calls are notes-only, preserve the existing provider/dispatcher path,
  enforce verified citations, and apply the requested retrieval strategy without exposing MCP transport.
Next allowed increment: 3 after D1, D2, D5, and D7 deployment inputs are configured.

Increment: 4
Status: verified
Decision dependencies: Increment 0 and D4 complete.
Files changed: tests/test_mcp_add_sessions.py; tests/test_mcp_add_sessions_migration.py;
  docs/MCP_EXECUTION_PLAN.md
Commands run: focused session/migration tests; ruff check.
Focused test results: Encryption, owner/workspace isolation, bounds, origin rejection, expiry cleanup,
  idempotency, content-free logging, and disposable-database migration upgrade/downgrade passed.
Regression results: Included in the 101 focused passing tests above.
Warnings/failures: Alembic emitted two pre-existing path_separator deprecation warnings.
Architecture/diagram impact: No active MCP route or user-visible state-flow change; current diagram remains accurate.
Staged files: Pending final staging.
Exit gate evidence: Encrypted owner-scoped sessions persist and expire safely; no model, approval,
  or Drive write path was added.
Next allowed increment: 5 after Increment 3 is verified.

Increment: 3
Status: verified
Decision dependencies: Increments 2 and 4 complete; D1, D2, D7 configured in Auth0; D5 host/App
  origins and OAuth callback allowlists remain empty pending host-provided values.
Files changed: core/config.py; db/models.py; alembic/versions/20261127_0024_mcp_personal_access_tokens.py;
  services/mcp_auth.py; mcp/server.py; routes/mcp_connections.py; main.py; focused tests; docs.
Commands run: focused MCP/Auth0/PAT/protocol/migration tests; regression pytest; ruff check;
  application-config smoke; local embedding smoke.
Focused test results: Protected-resource metadata and unauthenticated 401 challenge passed; Auth0
  issuer/audience/signature/key-ID/scope/expiry validation and JWKS key rotation fixtures passed;
  verified-email user/workspace mapping, PAT hash-only/revocation/expiry, and migration roundtrip passed.
Regression results: 110 focused MCP, session, Add-to-Notes, LangChain, assistant, and retrieval tests passed.
Local-model result: Existing BAAI bge-small local embedding model loaded; 384-dimension smoke passed.
Warnings/failures: Alembic emitted path_separator deprecation warnings. Deployed Cursor access was
  confirmed by the project owner on 2026-11-28. Claude, ChatGPT, and generic-client smoke coverage
  remains follow-up verification.
Architecture/diagram impact: File map and state flow updated for the disabled-by-default MCP route.
Staged files: Pending final staging.
Exit gate evidence: Local protocol and security verification passed; the deployed Cursor MCP path is
  accessible. The initial Increment 3 completion gate is satisfied.
Next allowed increment: 5.

Increment: 5
Status: verified
Decision dependencies: Increments 3 and 4 complete.
Files changed: mcp/server.py; tests/test_mcp_auth.py; docs/ARCHITECTURE.md;
  docs/MCP_EXECUTION_PLAN.md.
Commands run: focused MCP/auth and Add-to-Notes pytest; ruff check; Markdown diff validation.
Focused test results: The MCP server advertises `add_to_notes` with proposal-only annotations;
  encrypted host content is passed to the existing proposal service and no Drive execution path exists.
Regression results: 10 focused MCP/auth and Add-to-Notes tests passed.
Local-model result: Not run; Increment 5 reuses the existing dispatcher and no local-model invocation
  is required for this adapter change.
Warnings/failures: Initial test command used the API directory and could not locate the root `.venv`;
  rerun from the repository root passed. No code failures remain.
Architecture/diagram impact: Updated the MCP adapter ownership and state-flow diagram for the
  encrypted proposal-only Add-to-Notes path.
Staged files: Pending final staging.
Exit gate evidence: Authenticated `notes:propose` callers can create persisted, reviewable update
  proposals from exact host content; the public MCP surface has no Drive execution path.
Next allowed increment: 6 and 7.
```

### Increment 2 — LangChain-backed knowledge service

Deliverables:

1. Add an MCP-neutral application service for grounded knowledge answers.
2. Pass only authorized, revision-checked, token-bounded evidence through the existing
   `BestFitGenerativeAiProvider` and `LangChainGenerativeAiProvider` path.
3. Use strict Pydantic structured output, reject unknown/inaccessible citations, and return a
   deterministic no-evidence result instead of general knowledge.
4. Preserve dispatcher-owned capability selection, quota, retries/fallback, encrypted audit, and
   usage reconciliation.

Verification: fake-model service tests, LangChain contract tests, citation validation, no-evidence
tests, and existing assistant regressions.

Exit gate: a direct service call returns a validated grounded answer through either retrieval path;
there is still no MCP route.

## Increments 3–5: MCP and Proposals

### Increment 3 — Auth0-authenticated read-only MCP

Deliverables:

1. Mount the configured Streamable HTTP endpoint and protected-resource metadata naming the Auth0
   issuer and canonical MCP resource URL. Return `401` challenges for invalid or absent tokens.
2. Add authenticated website APIs/UI to list connection metadata, direct default-host OAuth setup to
   Auth0, create a named personal token for supported manual-header hosts, reveal it once, and
   revoke connections. Do not implement or proxy OAuth authorization/token endpoints.
3. Discover/cache Auth0 JWKS and validate issuer/audience/signature/key ID/expiry/scopes/subject or personal-token hash/expiry/scopes, then
   map to the existing user/workspace; never accept identity in tool arguments.
4. Advertise only `ask_knowledge` with exact schemas, annotations, origin markers, bounded errors,
   request correlation, and rate limiting.
5. Keep the handler as input/output translation around the Increment 2 service.

Verification: MCP protected-resource discovery and `401` challenge; mocked Auth0 JWKS rotation;
issuer/audience/signature/key ID/scope/expiry rejection matrix; personal-token one-time reveal, hash-only
persistence, expiry/scope/revocation; two-workspace isolation; malformed input; cancellation; and
Claude, Cursor, ChatGPT, and generic-client smoke tests.

Exit gate: authenticated clients can call `ask_knowledge`; tests prove no cross-workspace or
general-knowledge result. Keep non-test/development exposure disabled.

### Increment 4 — Durable encrypted Add-to-Notes sessions

Deliverables:

1. Add the session model, migration, repository, lifecycle state machine, expiry, and cleanup.
2. Encrypt exact selected content and store only content-free hashes/metadata for audit and
   idempotency.
3. Enforce D4 limits and reject declared `ai_notes.ask_knowledge` origins.
4. Add opaque browser state and confirmation-token storage primitives without minting an
   executable token.

Verification: migration upgrade/downgrade, encryption, isolation, bounds, origin rejection,
expiry/cleanup, idempotency, and log-redaction tests.

Exit gate: owner-scoped sessions persist and expire safely; no model, approval, or Drive write path
is added.

### Increment 5 — Proposal-only `add_to_notes`

Deliverables:

1. Register `add_to_notes` and bind its input to an authenticated session.
2. Authorize every target and retrieve current headings/sections.
3. Generate token-bounded update proposals through the existing LangChain dispatcher.
4. Deterministically validate targets, patches, source use, citations, and expected revisions before
   persisting approvals grouped by note.
5. Return diffs and review metadata with no execution path.

Verification: LangChain contracts, injection fixtures, target authorization, revision binding,
partial proposal failure, quota accounting, and a test proving no Drive write method is called.

Exit gate: exact host-supplied content produces reviewable proposals for authorized notes, while all
exposed calls remain non-writing.

## Increments 6–8: Review and Writes

### Increment 6 — Secure browser review

Deliverables:

1. Add authenticated, CSRF-protected content review/edit, target selection, grouped diff,
   cancellation, and terminal-status routes.
2. Keep all sensitive content out of URLs and analytics; use short-lived opaque state.
3. Support URL elicitation plus an ordinary secure-link fallback.
4. Apply restrictive CSP, origin checks, cache prevention, and safe framing.

Verification: authorization, CSRF, origin/CSP, expiry/replay, XSS, accessibility smoke, and an
end-to-end review flow without execution.

Exit gate: non-App hosts can complete review and see every diff but cannot apply changes.

### Increment 7 — MCP App review enhancement

Deliverables:

1. Build and serve a minimal, Expo-independent `ui://` TypeScript resource.
2. Render exact supplied content, authorized targets, grouped diffs, partial failures, conflicts,
   and cancellation through narrow MCP calls.
3. Detect host capabilities and fall back completely to Increment 6.

Verification: component/build tests, result-resource linkage, selected-host conformance,
unsupported-capability fallback, and proof that the App cannot enumerate host transcripts.

Exit gate: the selected host renders the review experience and disabling App capability preserves
the complete browser workflow.

### Increment 8 — Narrow confirmation and deterministic writes

D3 requires both Increment 6 and Increment 7 to be verified before this increment begins.

Deliverables:

1. Mint a hashed, single-use confirmation token only from an explicit review UI approval event;
   bind it to user, workspace, session, exact proposal set, and expiry.
2. Register `confirm_add_to_notes` with stored identifiers only—never arbitrary content or patches.
3. Atomically claim same-note non-overlapping approvals and perform one existing-service Drive write
   per note, with at most three note groups in flight.
4. Persist independent executed/conflict/failed/recovery-required outcomes.
5. Return stored results for exact completed idempotent replays, reject changed replays, and never
   retry uncertain Drive outcomes automatically.

Verification: click binding, token forgery/expiry/replay, same-note atomicity, cross-note partial
success, revision conflicts, uncertain outcomes, concurrency, idempotency, and recovery tests.

Exit gate: only displayed and explicitly approved proposals can write, with complete per-note
results and no claim of global atomicity.

## Increment 9: Hardening and Release

Deliverables:

1. Add privacy-safe metrics/alerts for protocol/Auth0-JWKS validation failures, latency, LangChain attempts,
   quota/fallback, citation rejection, proposal outcomes, conflicts, recovery, and cleanup backlog.
2. Validate Auth0 tenant/API permissions, issuer/audience, signing-key rotation, dynamic-client-
   registration posture, production discovery, HTTPS, callbacks, origins, CSP, rate limits,
   retention, deployment, and immediate-disable/rollback runbooks.
3. Run all API, migration, MCP, browser, App, LangChain, assistant, and local-model checks.
4. Update `docs/ARCHITECTURE.md`, its Mermaid flow, README, and both MCP plan navigation maps to
   implemented behavior.
5. Deploy only after the complete automated and production-like verification matrix passes. Keep a
   tested global disable/rollback control without cohort or staged-rollout gates.

Exit gate: all completion criteria pass in a production-like environment and the release has a
tested global disable/rollback path.

## Verification Matrix

| Area | Minimum evidence before advancing |
| --- | --- |
| LangChain | Typed-output and provider contract tests; dispatcher retains quota/fallback ownership |
| Retrieval | Strategy tests, permission/revision checks, citation validation, regression evaluation |
| MCP protocol | Initialization, discovery, annotations, typed results, cancellation, safe errors |
| Identity | Auth0 issuer/audience/signature/key ID/expiry/scope checks; JWKS rotation; personal-token one-time reveal/hash/expiry/scope/revocation; subject/owner mapping; two-workspace isolation |
| Sessions | Encryption, bounds, expiry, cleanup, idempotency, origin rejection, log redaction |
| Review UI | Auth, CSRF, CSP/origins, XSS, accessibility, App-to-browser fallback |
| Writes | Explicit approval binding, atomic same-note batches, conflicts, replay, recovery |
| Operations | Metrics, rate limits, retention, key rotation, full pre-release verification, global disable/rollback |

Required command families must use `.venv`; exact commands are recorded per increment after files
exist. Documentation-only changes use Markdown/line-map validation and do not invent code tests.

## Work Log Template

Copy this block under the active increment when execution begins:

```text
Increment:
Status: not_started | in_progress | blocked | verified
Decision dependencies:
Files changed:
Commands run:
Focused test results:
Regression results:
Local-model result:
Warnings/failures:
Architecture/diagram impact:
Staged files:
Exit gate evidence:
Next allowed increment:
```

## Completion Criteria

- Only the three approved public tools are advertised.
- `ask_knowledge` uses authorized evidence only and returns validated citations or no evidence.
- `add_to_notes` accepts exact host-supplied content and creates reviewable proposals without a
  write side effect.
- `confirm_add_to_notes` executes only unexpired, displayed, explicitly approved stored proposals.
- Browser review works without MCP App support; the App falls back safely when unsupported.
- Workspace isolation, content encryption/expiry, revisions, conflicts, replay, partial success,
  uncertain outcomes, and recovery are covered by automated tests.
- LangChain remains inside the existing model contract and does not own permissions or mutations.
- Logs and metrics contain required actor/workspace or system correlation and no sensitive bodies.
- The complete verification matrix passes before release; no cohort gate is required.
- Architecture, diagrams, README, implementation plan, this execution plan, and deployed behavior
  agree.
