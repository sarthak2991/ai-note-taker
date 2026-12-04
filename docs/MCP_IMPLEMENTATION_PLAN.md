# AI Notes MCP Knowledge and Add-to-Notes Implementation Plan

> **Status:** Owner decisions recorded; ready for incremental execution.
> The application already uses LangChain for request-scoped assistant model calls. MCP extends that
> architecture as a delivery adapter; it does not introduce a second model stack or an agent loop.

## Plan Navigation Graph

```mermaid
flowchart TD
    A[Decisions and scope] --> A2[Recorded owner decisions]
    A2 --> A3[Auth0 authorization boundary]
    A3 --> B[Protocol and host boundaries]
    B --> C[Target architecture]
    C --> D[Tool contracts]
    D --> E[Knowledge retrieval routing]
    E --> F[Host-resolved context]
    F --> G[Multi-note proposal and approval]
    G --> H[Security and persistence]
    H --> I[Incremental execution plan]
    I --> J[Testing and verification]
    J --> K[Risks and mitigations]
    K --> L[Completion criteria]
```

## Quick Line Map

- Decisions and scope — line 43
- Recorded owner decisions — line 109
- Auth0 authorization boundary — line 148
- Protocol and host boundaries — line 170
- Target architecture — line 225
- Public MCP tool contracts — line 275
- Knowledge retrieval routing — line 440
- Host-resolved context — line 487
- Multi-note proposal and approval — line 541
- Security, identity, and persistence — line 578
- Proposed application state flow — line 642
- Files expected to change — line 683
- Incremental execution plan — line 755
- Testing and verification — line 975
- Risks and mitigations — line 1036
- Completion criteria — line 1058

## Decisions and Scope

### Requested outcome

Expose the existing AI Notes knowledge and update capabilities through a small remote MCP
surface so users can:

1. ask grounded questions about accessible notes and indexed documents; and
2. add information explicitly selected and supplied by the originating host to one or more
   existing notes only after reviewing and approving the proposed changes.

The MCP integration is an additional delivery adapter. FastAPI services remain responsible for
authorization, retrieval, proposal validation, revision checks, Drive writes, audit records, and
recovery. Google Drive remains canonical for user-visible note content.

The existing LangChain transport remains the only assistant model-call path. MCP knowledge answers
and Add-to-Notes proposals call application services, which invoke `LangChainGenerativeAiProvider`
through `BestFitGenerativeAiProvider`; MCP handlers never instantiate chat models directly.

### In scope

- Remote MCP over Streamable HTTP.
- Per-user access configured from the AI Notes website: standards-compliant OAuth for ChatGPT and
  the default cross-host flow, plus optional one-time-displayed personal access tokens for
  Claude/Cursor manual-header setup.
- `ask_knowledge` for grounded answers from notes and indexed supported documents.
- An internal retrieval-strategy router that chooses broad-document retrieval or normal Q&A
  retrieval without changing the requested operation.
- `add_to_notes` for accepting host-resolved context, choosing multiple destination notes,
  and generating independently reviewable section proposals.
- An MCP App for target selection, diffs, and approval when the host supports MCP Apps.
- A secure browser approval page when the host does not support MCP Apps.
- `confirm_add_to_notes` as a narrowly scoped execution tool for already-persisted proposals.
- Multi-note updates with atomic application inside each note and independent results across notes.
- Capability detection and graceful fallback across MCP hosts.
- Reuse of the current LangChain prompt, structured-output, provider-selection, quota, fallback,
  audit, and validation boundaries for every new model call.

### Explicitly out of scope

- General-knowledge answers. The originating host platform is assumed to provide them.
- Creating new notes through MCP.
- A public raw `search_notes` tool.
- Listing attachments, indexing jobs, or pending approvals as standalone MCP tools.
- Upload, import, re-index, trash, restore, revert, organization, rule, folder, tag, and topic tools.
- General-purpose approval, rejection, or CRUD tools.
- LangGraph, LangChain agents, autonomous multi-agent workflows, model-selected MCP tools, or a
  second top-level LLM intent router.
- A parallel non-LangChain assistant transport or MCP-specific chat-model factory.
- Reading or enumerating a host's entire conversation without the host explicitly supplying items.

### Public MCP surface

The initial server exposes exactly three tools:

| Tool | Side effect | Purpose |
| --- | --- | --- |
| `ask_knowledge` | Read-only | Retrieve private workspace evidence and return a grounded answer with citations. |
| `add_to_notes` | Proposal/session creation only | Accept exact host-resolved content and create update proposals for one or more notes. |
| `confirm_add_to_notes` | Writes approved changes | Execute only proposal IDs created by the associated Add-to-Notes session. |

Internal APIs and application services may be more granular, but they must not be advertised as
additional MCP tools in the initial release.

## Recorded Owner Decisions

The owner selected the following decisions on 2026-11-27. Concrete environment origins and callback
URLs remain deployment configuration, not an unresolved product decision.

| ID | Decision | Recommended default | Blocks |
| --- | --- | --- | --- |
| D1 | Supported MCP hosts | Claude, Cursor, and ChatGPT, plus a generic SDK client for protocol conformance. Keep the server and tool contracts host-neutral. | Host-specific validation in Increments 3 and 7. |
| D2 | Website setup and credentials | Users manage MCP connections from the AI Notes website. OAuth is required for ChatGPT and is the default cross-host flow. The website may also create a high-entropy personal access token for Claude/Cursor manual-header setup; show it once, store only its hash/prefix/metadata, and allow revocation. Never reuse Google or provider API keys. | Increment 3 authentication and website setup. |
| D3 | First-release approval UI | Require both the secure browser review flow and MCP App in the first release. The browser flow remains the mandatory capability fallback. | Increments 6–8 and release completion. |
| D4 | Selected-content storage and limits | Store host-supplied content in a dedicated encrypted, workspace-scoped MCP session in PostgreSQL—not in existing `AiMessage` rows. Limit each item to 20,000 characters, keep the 20-item/100,000-character session caps, expire active sessions after 30 minutes, and delete encrypted content after terminal completion or expiry. | Increment 4 schema/configuration. |
| D5 | Origins and callbacks | One canonical HTTPS API origin and explicit per-environment allowlists for host/App origins and OAuth callbacks; no wildcards. | Increments 3, 6, and 9 deployment verification. |
| D6 | Release approach | Do not use rollout cohorts or cohort gates. Release after all automated and production-like verification passes; retain a global disable/rollback control for incident response. | Increment 9 verification and release. |
| D7 | OAuth authorization server | Auth0 is the external OAuth/OIDC authorization server. AI Notes remains the MCP resource server and never issues OAuth access tokens. | Increments 3 and 9. |

### Decisions already fixed by this plan

- The public surface contains exactly `ask_knowledge`, `add_to_notes`, and
  `confirm_add_to_notes`.
- General knowledge, note creation, raw search, transcript enumeration, LangGraph, and agents are
  out of scope.
- Google Drive remains canonical; approval and write execution remain deterministic application
  operations outside LangChain.
- LangChain owns prompt/model structured generation only. The existing dispatcher continues to
  own provider eligibility, quotas, retries/fallback, audit, and usage reconciliation.
- Multi-note execution is atomic per note and independently reported across notes.

### Decision record

| Decision | Selected option | Owner | Date | Notes |
| --- | --- | --- | --- | --- |
| D1 Supported hosts | Claude, Cursor, ChatGPT, and generic conformance client | Project owner | 2026-11-27 | Host-neutral server; validate host differences. |
| D2 Website setup/authentication | OAuth plus optional one-time-displayed hash-only PAT | Project owner | 2026-11-27 | ChatGPT uses OAuth; manual PAT is for hosts supporting custom authorization headers. |
| D3 v1 approval UI | Browser review and MCP App both required | Project owner | 2026-11-27 | Browser remains the fallback. |
| D4 Limits/retention | 20,000 characters/item; encrypted dedicated DB session | Project owner | 2026-11-27 | Keep 20-item, 100,000-character, and 30-minute caps. |
| D5 Origins/callbacks | Recommended explicit allowlists | Project owner | 2026-11-27 | Concrete URLs remain environment configuration. |
| D6 Release approach | No rollout cohorts or cohort gates | Project owner | 2026-11-27 | Full verification plus global rollback control. |
| D7 MCP OAuth authority | Auth0 external authorization server | Project owner | 2026-11-27 | No Keycloak or self-hosted OAuth server is deployed. |

### Auth0 authorization boundary

Auth0 is the external OAuth/OIDC authorization server for MCP. It owns interactive login, consent,
authorization-code-with-PKCE exchanges, access-token issuance, signing keys, and user-facing
authentication policy. The AI Notes API is an OAuth resource server: it never proxies Auth0's
`/authorize` or `/oauth/token` endpoints and never mints OAuth access tokens.

The MCP endpoint must publish RFC 9728 protected-resource metadata naming the Auth0 issuer,
challenge unauthenticated requests with `401` and `WWW-Authenticate`, and validate Auth0 JWTs
against Auth0-discovered signing keys. Validation requires exact configured issuer, MCP API audience,
expiry, supported signing algorithm/key ID, required scope, and subject. The verified Auth0 subject
is mapped to the existing AI Notes user/workspace only at the backend boundary; actor/workspace IDs
from MCP tool arguments are never trusted.

Configure a separate Auth0 development/test tenant and a dedicated API resource whose identifier is
the canonical MCP URL, for example `https://api.example.com/mcp`. Start with `notes:read`, then add
`notes:propose` and `notes:confirm` only with the increment that exposes each operation. Auth0
Dynamic Client Registration is not enabled by default: it permits open registration, so any
host-specific registration or Client ID Metadata Document requirement must be assessed and recorded
before enablement. Google Drive OAuth and user AI-provider keys remain separate credentials and are
never exchanged for or accepted as Auth0/MCP credentials.

## Protocol and Host Boundaries

### What MCP can do portably

- Advertise tools with typed input and structured output schemas.
- Return grounded answers, citations, UI metadata, secure links, and proposal results.
- Render an MCP App in hosts that support the MCP Apps extension.
- Ask a capable host to open a secure browser flow through URL elicitation.
- Let an MCP App call MCP tools through the host.
- Mark `ask_knowledge` read-only and mark confirmation as a mutating operation through tool
  annotations.

### What MCP cannot assume

There is no portable MCP capability that lets the server enumerate the host's transcript, inspect
highlighted chat text, generate a list of conversation titles from undisclosed messages, or exclude
particular transcript entries itself. MCP Apps also do not automatically receive the whole host
conversation.

Therefore, conversation selection belongs entirely to the host:

1. The host identifies eligible conversation items already visible to it.
2. The user identifies the information they want, including references such as “the last suggestion”.
3. The host resolves that reference and excludes results originating from `ask_knowledge`.
4. The host supplies the exact resolved content directly to `add_to_notes`.

The server must never claim it inspected host messages that were not included in tool arguments.
It must not provide a conversation-item chooser in the MCP App or browser fallback.

### Excluding `ask_knowledge` results

Every `ask_knowledge` result must carry a stable origin marker in structured output and App metadata:

```json
{
  "origin": "ai_notes.ask_knowledge",
  "answer_id": "answer-uuid"
}
```

Tool descriptions instruct the host not to include items with that origin in `selected_content`.
The server rejects supplied content explicitly marked with that origin.
This is a protocol contract, not absolute enforcement: a host could copy the answer into an
unlabelled item. The approval preview remains the final safeguard.

### Host interaction modes

Use this fallback order:

1. MCP App destination selection, diff review, and approval.
2. URL elicitation to a secure browser approval page.
3. A normal secure HTTPS link in the tool result when URL elicitation is unsupported.

The tool result must state which mode was selected and what user action remains.

## Target Architecture

```mermaid
flowchart TD
    U[User] --> H[MCP host and agent]
    H -->|OAuth code + PKCE| A0[Auth0]
    A0 -->|JWT access token for MCP audience| MA[AI Notes MCP auth boundary]
    MA -->|authorized request| AK
    H -->|private workspace question| AK[ask_knowledge]
    AK --> KR{Retrieval strategy router}
    KR -->|document, section, table, equation constraints| SM[Broad document plus hybrid rerank]
    KR -->|ordinary semantic question| QA[Normal Q&A hybrid retrieval]
    SM --> AG[AssistantService grounded-answer contract]
    QA --> AG
    AG --> LCD[LangChain best-fit dispatcher]
    LCD --> PM[Eligible provider model]
    PM --> H

    H -->|exact host-resolved content| ATN[add_to_notes]
    ATN --> CAP{MCP Apps capability?}
    CAP -->|yes| APP[Embedded target, diff, approval UI]
    CAP -->|no| URL[Secure browser approval page]
    APP --> PS[Persist proposals and expected revisions]
    URL --> PS
    PS --> CATN[confirm_add_to_notes]
    CATN --> BATCH[Group section approvals by target note]
    BATCH -->|atomic within note; up to 3 notes concurrently| WS[Existing workspace and approval services]
    WS --> GD[Google Drive]
    GD --> RES[Per-note execution results]
    RES --> H
```

### Architectural rules

- MCP handlers are adapters and contain no Drive or retrieval business logic.
- Auth0 is the authorization server; the AI Notes MCP adapter is a resource server and validates,
  but never issues or forwards, OAuth tokens.
- Existing `AssistantService`, `RetrievalService`, `WorkspaceService`, and approval execution are
  extended or composed rather than duplicated.
- New grounded-answer and proposal generation reuses the existing request-scoped LangChain model
  factory and `BestFitGenerativeAiProvider`; MCP code does not import provider SDKs or build chains.
- LangChain receives only authorized, revision-checked, token-bounded evidence and deterministic
  instructions prepared by application services.
- LangChain callbacks must remain metadata-only. Prompts, selected host content, note bodies,
  credentials, and full model output never enter logs or external tracing.
- The model may propose content but may not grant access, select hidden sources, or approve writes.
- All supplied source IDs and target note IDs are re-authorized through the backend.
- Every write is tied to a persisted proposal and expected Drive revision.
- A request affecting multiple notes is not described as globally atomic.

## Public MCP Tool Contracts

### `ask_knowledge`

Purpose: answer a question only from accessible AI Notes notes and indexed supported documents.

Input schema:

```json
{
  "question": "What did we decide about authentication?",
  "source_ids": ["optional-note-or-attachment-id"],
  "scope": "workspace"
}
```

Rules:

- `question` is required and bounded to the existing assistant prompt limit.
- `source_ids` is optional. When present, retrieval is limited to those authorized sources.
- `scope` is `selected` when source IDs are supplied and otherwise defaults to `workspace`.
- The tool never answers from general model knowledge.
- No raw search tool is exposed. Search/retrieval is an internal step.
- The response includes only the evidence required to support the answer.

Structured output:

```json
{
  "origin": "ai_notes.ask_knowledge",
  "answer_id": "answer-uuid",
  "answer": "The project decided to ...",
  "citations": [
    {
      "source_id": "note-or-attachment-id",
      "source_type": "note",
      "name": "Architecture decisions",
      "revision_id": "drive-revision",
      "section_path": ["Authentication"],
      "line_start": 12,
      "line_end": 18,
      "excerpt": "Bounded evidence excerpt"
    }
  ],
  "retrieval_strategy": "broad_document"
}
```

`retrieval_strategy` is diagnostic metadata. It does not alter the operation or imply that a note
was created.

Tool annotations:

- `readOnlyHint: true`
- `destructiveHint: false`
- `idempotentHint: true`
- `openWorldHint: false`

### `add_to_notes`

Purpose: begin an Add-to-Notes session using exact content explicitly selected and supplied by the
host. It may persist an interaction session and proposals, but it does not write to Drive.

Initial-call input schema:

```json
{
  "selected_content": [
    {
      "source_label": "Deployment authentication suggestion",
      "content": "Exact bounded content supplied by the host",
      "role": "assistant",
      "origin": "host_conversation",
      "question": null,
      "answer": null
    }
  ],
  "instruction": "Add the selected decisions under the appropriate sections",
  "target_note_ids": []
}
```

Rules:

- Reject supplied content explicitly marked `ai_notes.ask_knowledge`.
- Require a non-empty `origin` on every selected item. `question` and `answer` must either both
  be supplied or both be omitted.
- `instruction` is optional; the host should pass the instruction from the prompt that triggered
  the tool call when one exists.
- Enforce per-item, item-count, and total-character limits before persistence.
- Store exact supplied content so the preview cannot silently change after receipt.
- Do not display a host-conversation chooser or permit the App to retrieve host transcript context.
- The user may edit the supplied content in the review UI before proposal generation.
- Resolve accessible notes and candidate sections internally; do not expose `list_notes` or
  `find_update_candidates` as public MCP tools.
- Support multiple selected destination notes.
- Use typed target/content extraction to resolve multiple notes mentioned in the instruction and
  to extract actionable content from both the instruction and supplied content.
- Use equal-weight semantic and lexical scores, sorted by combined score, with an 8-note-chunk
  retrieval cap and a 0.70 mapping threshold. Exclude source chunks already recorded in section
  provenance; group unmapped chunks as shared context and use the shared `General` note when no
  suitable target is found.
- Generate independently approvable section patches using the existing update path.
- Return no Drive success claim. The result is a session or proposal preview only.

Structured output contains:

- `session_id` and expiry;
- chosen interaction mode (`mcp_app`, `url_elicitation`, or `secure_link`);
- MCP App UI resource metadata or a short-lived secure URL;
- per-note proposal groups and diffs once generated;
- expected revision IDs;
- a statement that explicit approval is still required.

Tool annotations:

- `readOnlyHint: false`
- `destructiveHint: false`
- `idempotentHint: false`
- `openWorldHint: false`

### `confirm_add_to_notes`

Purpose: execute only persisted Add-to-Notes proposal groups after explicit user approval in the
MCP App or secure browser page.

Input schema:

```json
{
  "session_id": "add-session-uuid",
  "confirmation_token": "short-lived-one-time-token",
  "note_groups": [
    {
      "note_id": "note-1",
      "approval_ids": ["approval-1", "approval-2"]
    },
    {
      "note_id": "note-2",
      "approval_ids": ["approval-3"]
    }
  ]
}
```

Rules:

- The tool is public because the MCP App calls it through the host, but its schema is intentionally
  incapable of submitting arbitrary note content.
- Require a user-interaction token minted only after the user presses Approve in the rendered UI.
- Bind the session, token, proposal IDs, authenticated user, workspace, and allowed note groups.
- Reject unknown, already-decided, expired, cross-session, cross-user, or cross-workspace approvals.
- Group approvals by note and reuse the current atomic same-note batch execution.
- Process at most three distinct notes concurrently, matching the existing web behavior.
- Never automatically retry an uncertain Drive result.
- Return independent results for every target note.

Example output:

```json
{
  "session_id": "add-session-uuid",
  "overall_status": "partially_completed",
  "note_results": [
    {"note_id": "note-1", "status": "executed", "approval_ids": ["approval-1"]},
    {"note_id": "note-2", "status": "conflict", "approval_ids": ["approval-3"]}
  ]
}
```

Tool annotations:

- `readOnlyHint: false`
- `destructiveHint: true`
- `idempotentHint: false`
- `openWorldHint: true`

## Knowledge Retrieval Routing

### Decision

`ask_knowledge` may route between the broad document retrieval path currently used during
create-note evidence selection and the normal Q&A retrieval path. It must route retrieval only,
not route the request into `CREATE_NOTE` or any proposal operation.

Refactor the create-specific router into a reusable typed retrieval-strategy component:

```text
question
  -> extract explicit document/section/table/equation constraints
  -> explicit constraints present?
       yes: broad document filter -> hybrid rank -> cross-encoder rerank
       no:  permission-scoped Q&A hybrid retrieval -> equal-weight combined-score sort
  -> Drive-backed access and current-revision verification
  -> grounded Q&A generation
  -> validated citations
```

### Strategy selection

Choose `broad_document` when the question explicitly identifies one or more of:

- a document title;
- a heading or bounded section topic;
- a table;
- an equation; or
- another supported exact metadata constraint.

Choose `qa_hybrid` for broad questions, synthesis, semantic questions, or questions without reliable
metadata constraints.

Selected sources constrain both strategies. Selecting a document does not by itself force an
unrelated section filter; the router still extracts only constraints grounded in the question.

### Refactoring constraints

- Rename create-specific schemas and prompts only where they become genuinely shared.
- Preserve the existing create-note behavior and regression tests for the web application.
- Do not duplicate BM25, semantic ranking, cross-encoder, permission, or revision-check logic.
- Record the chosen strategy, candidate counts, and final evidence counts without logging content.
- If broad-document filtering produces no qualifying evidence, optionally fall back to authorized Q&A
  retrieval only when doing so does not violate an explicit document/section constraint.
- If no grounded evidence remains, return a clear no-evidence response instead of general knowledge.

## Host-Resolved Context

### Selection belongs to the host

The host platform owns its transcript. When the user asks to add prior conversation information,
the host resolves the user's reference and supplies only the selected content, excluding:

- `ask_knowledge` tool results and answers derived from them;
- tool-call plumbing and approval messages;
- secrets or system/developer instructions;
- content outside the current user's visible conversation.

The host may include a source label for display, but it is not a trusted identifier. The server
receives the exact content to be added and never receives or presents a menu of unselected
conversation items.

### MCP App flow

The App displays:

1. the exact host-supplied content in an editable preview;
2. suggested accessible destination notes and matching sections;
3. manual note and section selection controls;
4. one diff group per selected note;
5. per-note approval controls plus an Approve All control; and
6. explicit partial-success and conflict states.

The App labels the content as “Supplied by this chat host” and must not imply that it inspected or
enumerated the host conversation.

### Non-App host flow

If the host cannot render the App:

1. the host resolves the user's conversational reference and calls `add_to_notes` with exact
   selected content;
2. the tool returns a secure browser URL;
3. the browser page handles optional content editing, destination selection, diffs, and approval.

The secure browser page is the authoritative fallback. It must not present a host-conversation
chooser.

### Selected-content bounds

Implement these owner-approved configurable limits:

- at most 20 selected content items;
- at most 20,000 characters per selected item;
- at most 100,000 characters across one session; and
- a 30-minute active session lifetime.

Tests must verify the limits against provider context capacity. Truncate only for display; proposal
generation must use the complete encrypted stored content or reject the session as too large.

## Multi-Note Proposal and Approval

### Proposal generation

For every selected target note:

1. authorize the note against the authenticated workspace;
2. retrieve relevant current indexed sections or a heading outline;
3. combine the selected host content with applicable deterministic rules;
4. generate section-only proposals where possible;
5. validate that the model targeted only the selected note and supplied context;
6. persist one approval per independent section patch with the expected revision; and
7. return grouped diffs to the App or browser page.

The existing `submit_note_updates` behavior should be extended or wrapped rather than replaced.

### Confirmation semantics

- Within one note, selected non-overlapping section patches are claimed and applied atomically in
  one Drive write through the current batch approval service.
- Across notes, execution is independent because Google Drive does not provide a cross-file
  transaction.
- Run at most three distinct note groups concurrently, matching the web client.
- Return `executed`, `rejected`, `conflict`, `failed`, or `recovery_required` per note.
- `Approve All` means approve every displayed note group under these independent semantics; the UI
  must not call it globally atomic.
- If one note conflicts, do not roll back successful writes to other notes.
- If a cross-system result is uncertain, mark that note `recovery_required` and do not retry it.

### Idempotency

- Give each Add-to-Notes session and confirmation attempt an idempotency key.
- Atomically consume confirmation tokens.
- Treat a repeated completed confirmation as a read of the stored result when the exact idempotency
  key and proposal set match.
- Reject retries that alter the proposal set.

## Security, Identity, and Persistence

### MCP authentication

- Add an authenticated MCP setup page to the AI Notes website where users can view the endpoint,
  view the Auth0-backed OAuth connection requirements, create a named personal access token for supported manual-header hosts,
  review scopes/last use, and revoke a connection.
- Implement the MCP endpoint as an Auth0-protected resource over HTTPS for ChatGPT and the default
  cross-host flow. Publish protected-resource metadata naming the configured Auth0 issuer and
  canonical MCP resource, then return protocol-compliant `401` challenges.
- For Claude/Cursor manual setup, optionally accept a high-entropy personal access token in the
  standard bearer header. Display it exactly once and persist only a lookup prefix, strong hash,
  scopes, owner/workspace binding, created/expiry/last-used timestamps, and revocation state.
- Validate Auth0 JWT issuer, MCP audience, expiry, key ID/signature, scopes, and subject—or validate
  the personal token hash—at the HTTP boundary. Resolve the same user/workspace identity for both credential types; never
  accept actor or workspace IDs from tool arguments.
- Start with Auth0 permissions `notes:read`, `notes:propose`, and `notes:confirm`; do not grant a
  broad write scope.
- Keep Google OAuth credentials and AI provider keys server-side and encrypted.
- Never use a Google token, AI provider key, MCP token, or confirmation token interchangeably.

### Add session persistence

Add a durable, expiring session record rather than relying on in-process MCP state so multiple API
replicas and browser fallback work consistently. The record should contain:

- session ID;
- workspace and requesting user IDs;
- encrypted submitted selected content;
- source labels and supplied-content metadata;
- target note IDs and proposal approval IDs;
- interaction mode;
- created, expires, approved, and consumed timestamps;
- hashed one-time confirmation token;
- idempotency key and final per-note result metadata.

Do not store the originating host's entire transcript. Delete or cryptographically erase unneeded
selected content after expiry or final completion according to a documented retention policy.

### Approval URL

- Use an opaque, random, short-lived state value rather than embedding content or database IDs.
- Require normal user authentication on the approval page.
- Bind state to user, workspace, session, and intended action.
- Protect state-changing browser requests against CSRF.
- Invalidate the state after completion or cancellation.
- Apply a restrictive content security policy and prevent framing outside intended MCP hosts where
  practical.

### Logging

Every MCP and Add-to-Notes log must use a 4–5 word event description and include normalized
`actor_email`, workspace/household-equivalent ID, and a request, session, or operation correlation
ID as structured fields or stable `key=value` fields. Never log selected content, note bodies,
citations' full text, tokens, credentials, or proposal bodies.

Examples:

```text
Knowledge retrieval completed workspace_id=... actor_email=... request_id=...
Add session proposals created workspace_id=... actor_email=... session_id=...
Multi-note approval completed workspace_id=... actor_email=... session_id=...
```

## Proposed Application State Flow

This is proposed behavior and must be merged into `docs/ARCHITECTURE.md` only when implementation
changes runtime behavior.

```mermaid
stateDiagram-v2
    [*] --> MCPAuthorize
    MCPAuthorize --> ToolReady: OAuth or hashed PAT maps to workspace
    MCPAuthorize --> AuthFailed: token or scope rejected

    ToolReady --> AskKnowledge: host calls ask_knowledge
    AskKnowledge --> BroadRetrieval: explicit metadata constraints
    AskKnowledge --> QARetrieval: ordinary grounded question
    BroadRetrieval --> GroundedAnswer: authorized evidence found
    QARetrieval --> GroundedAnswer: authorized evidence found
    BroadRetrieval --> NoEvidence: no qualifying evidence
    QARetrieval --> NoEvidence: no qualifying evidence
    GroundedAnswer --> ToolReady: answer and citations returned

    ToolReady --> AddSession: host supplies exact selected content
    AddSession --> AppTargetSelection: MCP Apps supported
    AddSession --> BrowserTargetSelection: MCP Apps unsupported
    AppTargetSelection --> TargetSelection: user edits content and selects notes
    BrowserTargetSelection --> TargetSelection: user edits content and selects notes
    TargetSelection --> ProposalGeneration: user selects one or more notes
    ProposalGeneration --> ReviewDiffs: proposals grouped by note
    ReviewDiffs --> Cancelled: user cancels
    ReviewDiffs --> Confirm: user approves selected note groups
    Confirm --> NoteBatches: validate one-time token and approvals
    NoteBatches --> Executed: all note groups succeed
    NoteBatches --> Partial: independent note outcomes differ
    NoteBatches --> Conflict: every selected note conflicts
    NoteBatches --> RecoveryRequired: Drive outcome uncertain
    Executed --> ToolReady
    Partial --> ToolReady
    Conflict --> ToolReady
    RecoveryRequired --> ToolReady
    Cancelled --> ToolReady
```

## Files Expected to Change

Exact names may be adjusted during implementation, but preserve these boundaries.

### API and MCP adapter

- `apps/api/pyproject.toml`
  - Add and pin the official MCP Python SDK compatible with the selected protocol revision.
- `apps/api/src/ai_notes/main.py`
  - Mount the Streamable HTTP MCP endpoint and browser fallback routes without bypassing existing
    request correlation and safe error handling.
- `apps/api/src/ai_notes/mcp/server.py`
  - Configure the MCP server, capability metadata, tool registration, and MCP App resource.
- `apps/api/src/ai_notes/mcp/schemas.py`
  - Define tool inputs, structured outputs, selected-content bounds, and per-note results.
- `apps/api/src/ai_notes/mcp/tools.py`
  - Adapt authenticated tool calls to application services.
- `apps/api/src/ai_notes/mcp/auth.py`
  - Discover/cache Auth0 JWKS; validate Auth0 claims or website-issued personal access tokens and map both to the current
    user/workspace dependency model.
- `apps/api/src/ai_notes/api/routes/mcp_connections.py`
  - Let an authenticated website user create, list, and revoke MCP connections; reveal a new
    personal access token only in its creation response.
- `apps/api/src/ai_notes/api/routes/mcp_approval.py`
  - Serve secure browser selection, preview, approval, cancellation, and completion endpoints.

### Domain and persistence

- `apps/api/src/ai_notes/services/assistant.py`
  - Reuse shared retrieval strategy selection and multi-note update proposal generation.
- `apps/api/src/ai_notes/services/assistant_routes.py`
  - Keep operation typing separate from retrieval strategy typing.
- `apps/api/src/ai_notes/services/retrieval.py`
  - Expose composable broad-document and normal Q&A retrieval paths without duplicating ranking.
- `apps/api/src/ai_notes/services/mcp_knowledge.py`
  - Coordinate grounded knowledge answers without general-answer fallback and call the existing
    LangChain-backed generative provider through the application contract.
- `apps/api/src/ai_notes/services/add_to_notes.py`
  - Manage sessions, supplied content, LangChain-backed proposal requests, confirmation tokens,
    concurrency, and results.
- `apps/api/src/ai_notes/integrations/generative_ai.py`
  - Extend the model-independent route/capability contracts only if MCP routes cannot be expressed
    by the existing answer and update operations; do not add a second dispatcher.
- `apps/api/src/ai_notes/integrations/langchain_provider.py`
  - Reuse without MCP-specific branching where possible; add only contract-level tests needed for
    the new bounded grounded-answer or proposal input shape.
- `apps/api/src/ai_notes/db/models.py`
  - Add the expiring Add-to-Notes session model, hashed personal-access-token metadata, and
    relationships to approval records as needed.
- `apps/api/alembic/versions/<revision>_add_mcp_add_sessions.py`
  - Add the new durable session schema and indexes for expiry cleanup.
- `apps/api/src/ai_notes/core/config.py`
  - Add bounded MCP URL, Auth0 issuer/audience/JWKS-discovery/cache settings, token-expiry, session-expiry, selected-content-limit, and
    App-resource settings.

### MCP App

- `apps/mcp-ui/`
  - Add a small TypeScript MCP App bundle for supplied-content review, note/section selection, diff
    review, multi-note approval, conflict display, and capability-safe tool calls.
  - Keep it independent of the Expo delivery layer so it can be served as a `ui://` resource.

### Tests and documentation

- `apps/api/tests/test_mcp_auth.py`
- `apps/api/tests/test_mcp_tools.py`
- `apps/api/tests/test_mcp_add_to_notes.py`
- `apps/api/tests/test_assistant.py`
- `apps/mcp-ui/src/**/*.test.tsx`
- `docs/ARCHITECTURE.md`
- `README.md`

## Incremental Execution Plan

Each increment is a separately reviewable change. Complete its focused tests, regression checks,
work log, documentation impact check, and staging before beginning the next increment. A failed
exit gate returns work to the same increment; it does not justify starting a dependent increment.

### Execution overview

| Increment | Reviewable outcome | Depends on | Runtime exposure |
| --- | --- | --- | --- |
| 0 | Decisions, baseline, SDK/protocol spike | None | None |
| 1 | Shared typed retrieval strategy | 0 | Existing paths only |
| 2 | LangChain-backed grounded knowledge service | 1 | Internal service only |
| 3 | Auth0-authenticated read-only MCP server | 2, D1, D2, D5, D7 | `ask_knowledge` only |
| 4 | Durable encrypted Add-to-Notes session | 0, D4 | Internal/session API only |
| 5 | Proposal-only `add_to_notes` | 3, 4 | No Drive writes |
| 6 | Secure browser review flow | 5, D5 | Human review, no execution |
| 7 | MCP App enhancement | 5, D1, D3, D5 | Human review, no execution |
| 8 | Narrow confirmation and note writes | 6 and 7 | Approved writes only |
| 9 | Hardening and release | 3–8 | Production after verification |

### Increment 0 — Freeze decisions, baseline, and protocol compatibility

Deliverables:

1. Treat D1–D6 as recorded; collect only environment-specific origins/callback values for D5.
2. Capture current assistant, retrieval, citation, update-proposal, quota, latency, and provider
   fallback baselines with privacy-safe fixtures.
3. Pin a compatible official MCP Python SDK in the project `.venv` and lockfile.
4. Prove Streamable HTTP initialization, tool discovery, structured output, tool annotations,
   cancellation, and safe error mapping in an isolated test harness.
5. Confirm that the selected SDK can mount under FastAPI without bypassing request correlation or
   application lifespan management.

Verification: dependency lock check, existing LangChain compatibility tests, and isolated MCP
protocol tests. No route is mounted in the application.

Exit gate: SDK/protocol evidence is recorded, baseline artifacts are reproducible, and D5
environment values needed for deployed testing are identified.

### Increment 1 — Extract the shared typed retrieval strategy

Deliverables:

1. Extract metadata-constraint parsing and the `broad_document`/`qa_hybrid` decision into a typed
   application component.
2. Reuse existing retrieval methods; do not copy BM25, semantic, reranking, permission, or revision
   logic.
3. Preserve current create-note broad-document retrieval and web Q&A behavior.
4. Emit privacy-safe strategy and candidate-count logs with workspace and actor context.

Verification: focused parser/router tests plus create-note, retrieval, and assistant regressions.

Exit gate: existing callers behave identically and a service caller can request either authorized,
revision-checked evidence path without invoking a model.

### Increment 2 — Add the LangChain-backed grounded knowledge service

Deliverables:

1. Add `McpKnowledgeService` behind an application-facing interface, with no MCP SDK types in its
   contract.
2. Pack only authorized evidence and call the existing `BestFitGenerativeAiProvider` backed by
   `LangChainGenerativeAiProvider`.
3. Use the existing answer structured-output contract or a small route-specific Pydantic schema;
   do not parse free-form model output in an MCP handler.
4. Reject unknown or inaccessible citations and return a deterministic no-evidence result rather
   than general knowledge.
5. Preserve dispatcher-owned model eligibility, quotas, fallback, audit, and usage reconciliation.

Verification: fake-model service tests, LangChain provider contract tests, citation validation,
no-evidence behavior, and assistant regressions.

Exit gate: a direct service call returns a grounded structured answer through either retrieval
strategy, with no MCP transport and no behavior change to existing assistant routes.

### Increment 3 — Expose Auth0-authenticated read-only MCP

Deliverables:

1. Mount Streamable HTTP at the configured endpoint with protected-resource metadata that names
   the configured Auth0 issuer and canonical MCP resource URL.
2. Add the authenticated website connection setup and revocation UI/API. Direct ChatGPT/default
   host OAuth setup to Auth0; do not implement an authorization server or proxy `/authorize` or
   `/oauth/token`. Retain one-time-displayed, hash-only personal tokens for Claude/Cursor
   manual headers.
3. Discover and cache Auth0 JWKS, then validate Auth0 issuer/audience/signature/key ID/expiry/
   scopes/subject or the personal-token hash/expiry/scopes;
   map both to the existing user/workspace dependency without accepting identity in tool input.
4. Advertise only `ask_knowledge`, with exact schemas, annotations, origin markers, bounded errors,
   and request correlation.
5. Keep handlers thin: translate MCP input/output and call `McpKnowledgeService`.
6. Add per-user rate limiting and content-free operational events.

Verification: MCP protected-resource discovery and `401` challenge; mocked Auth0 JWKS rotation;
wrong issuer/audience/signature/key ID/scope/expiry; token creation reveals the
secret once; only a hash remains; revoked/expired/wrong-scope token rejection; two-workspace
isolation; malformed inputs; cancellation; and Claude, Cursor, ChatGPT, and generic-client smoke
tests.

Exit gate: an authenticated client can call `ask_knowledge`; cross-workspace and general-knowledge
results are impossible in automated tests. Keep the route disabled outside test/development.

### Increment 4 — Add durable encrypted sessions without model calls

Deliverables:

1. Add the Add-to-Notes session schema, migration, repository, lifecycle state machine, expiry, and
   cleanup.
2. Encrypt exact selected content at rest and store only content-free hashes/metadata for audit and
   idempotency.
3. Enforce D4 limits and reject declared `ai_notes.ask_knowledge` origins.
4. Add one-time opaque browser state and confirmation-token storage primitives, but do not mint an
   executable token.

Verification: migration upgrade/downgrade, encryption, isolation, bounds, origin rejection,
expiry/cleanup, idempotency, and log-redaction tests.

Exit gate: sessions can be safely created, read by their owner, expire, and be cleaned up; no
LangChain call, approval creation, or Drive write exists in this increment.

### Increment 5 — Add proposal-only `add_to_notes`

Deliverables:

1. Register `add_to_notes` and bind its input to an authenticated session.
2. Authorize every target note, retrieve current headings/sections, and build token-bounded update
   inputs from exact selected content and deterministic rules.
3. Generate proposals through the existing LangChain-backed dispatcher and update schema; never
   grant access, choose hidden targets, or approve a proposal with model output.
4. Validate note IDs, section patches, source use, citations, and expected Drive revisions before
   persisting approval records grouped by note.
5. Return diffs and UI/fallback metadata but provide no execution path.

Verification: fake and LangChain contract tests, prompt-injection fixtures, target authorization,
revision binding, multi-note partial proposal failure, quota accounting, and proof that no Drive
write method is called.

Exit gate: host-supplied content creates independently reviewable, persisted proposals for
authorized notes, and every exposed call remains non-writing.

### Increment 6 — Ship the secure browser review path

Deliverables:

1. Add authenticated, CSRF-protected routes for exact-content review/editing, target selection,
   proposal generation, grouped diffs, cancellation, and terminal status.
2. Use short-lived opaque URL state; never place selected content, note content, credentials, or
   tokens in URLs or analytics.
3. Return URL elicitation metadata when supported and an ordinary HTTPS link otherwise.
4. Apply restrictive CSP, origin checks, cache prevention, and safe framing policy.

Verification: route authorization, CSRF, origin/CSP, expiry/replay, XSS fixtures, accessible UI
smoke tests, and end-to-end review without execution.

Exit gate: a non-App MCP host can complete content/target review and see every diff, but cannot yet
apply one.

### Increment 7 — Add the MCP App enhancement

This increment may run after Increment 5 in parallel with browser-flow work. D3 requires both this
App and the browser fallback for v1; the App must not become the only approval path.

Deliverables:

1. Build and serve a minimal `ui://` TypeScript resource independent of Expo.
2. Detect host capabilities and display exact supplied content, accessible targets, grouped diffs,
   partial failures, conflicts, and cancellation.
3. Call only the narrow MCP tools through the host and fall back to Increment 6 when App capability
   or resource rendering is unavailable.

Verification: component tests, bundle/build checks, tool-result linkage, host conformance smoke,
unsupported-capability fallback, and no host-transcript enumeration.

Exit gate: a selected host renders the review experience, and disabling App capability produces a
complete browser fallback.

### Increment 8 — Enable narrow confirmation and deterministic writes

Deliverables:

1. Mint a hashed, single-use confirmation token only after an explicit App or browser approval
   event and bind it to the user, workspace, session, exact proposal set, and expiry.
2. Register `confirm_add_to_notes`; it accepts stored IDs/tokens only, never arbitrary note content
   or patches.
3. Atomically claim same-note, non-overlapping approvals and apply one Drive write per note through
   the existing approval service.
4. Execute at most three note groups concurrently and persist independent `executed`, `conflict`,
   `failed`, or `recovery_required` outcomes.
5. Make an exact completed idempotency replay return the stored result; reject altered replays and
   never retry an uncertain Drive outcome automatically.

Verification: explicit-click binding, forged/expired/replayed token tests, same-note atomicity,
cross-note partial success, revision conflict, uncertain outcome, concurrency bound, and recovery.

Exit gate: only displayed, explicitly approved proposals can write, with complete per-note results
and no false cross-note atomicity.

### Increment 9 — Harden, document, and release

Deliverables:

1. Add dashboards/alerts for protocol errors, Auth0/JWKS validation failures, latency, LangChain provider attempts,
   quota/fallback, citation rejection, proposal outcomes, conflicts, recovery, and cleanup backlog.
2. Validate Auth0 tenant/API permissions, issuer/audience, signing-key rotation, client registration
   posture, production discovery metadata, HTTPS origins, callbacks, CSP, rate limits, retention,
   and deployment/runbook rollback.
3. Run the full API, migration, MCP, App, browser, LangChain compatibility, and existing assistant
   regression suites.
4. Run available local models from `.local/models` through the existing `.venv` local-lab path for
  representative retrieval and Q&A smoke cases; do not download a replacement model unless none is
   present and the project execution rules require it.
5. Update `docs/ARCHITECTURE.md`, its Mermaid flow, repository file map, README connection/setup,
   and this plan's navigation map to implemented reality.
6. Deploy only after all automated and production-like verification passes. Retain a tested global
   disable and rollback path, but do not add cohort or staged-rollout gates.

Exit gate: all completion criteria pass in a production-like environment and the release retains a
tested global disable/rollback path.

## Testing and Verification

### Unit tests

- Retrieval strategy parsing and validation.
- Broad-document selection for explicit document, heading, table, and equation questions.
- Q&A hybrid selection for broad semantic questions.
- No general-knowledge fallback when evidence is absent.
- Selected-content origin rejection, count/size limits, encryption, expiry, and cleanup.
- Confirmation token hashing, binding, single use, and expiry.
- Same-note approval grouping and overlapping-section rejection.
- Per-note idempotency and uncertain-outcome recovery.

### Integration tests

- MCP initialization, tool discovery, annotations, structured outputs, and error results.
- Auth0 protected-resource challenge; wrong issuer/audience/signature/key ID/scope/expiry; JWKS
  cache and signing-key rotation; personal-token one-time reveal, hash-only
  persistence, scope/expiry/revocation; and workspace isolation for both credential types.
- `ask_knowledge` against authorized notes and indexed attachments.
- Add-to-Notes session creation with selected content supplied by a simulated host.
- MCP App resource delivery and tool-result linkage.
- URL/browser fallback with login, CSRF, expiry, cancellation, and replay rejection.
- Multi-note success with one Drive write per note.
- Partial success where one note conflicts and another succeeds.
- At most three distinct notes execute concurrently.
- `recovery_required` is returned without retry after an uncertain Drive result.

### Regression tests

- Existing web create-note broad-document retrieval remains unchanged.
- Existing web Notes Q&A citations remain valid.
- Existing update candidate selection and multi-note proposals remain valid.
- Existing same-note atomic batch approval and stale-section rebase behavior remain valid.
- Existing Google Drive scope and workspace permission checks remain valid.

### UI tests

- Exact supplied content, source label, role, and origin label render correctly.
- The App does not render a host-conversation chooser.
- Users can edit selected content before proposal generation.
- Multiple notes and sections can be selected.
- Diffs are grouped by note and approval semantics are accurately described.
- Approve, Approve All, cancel, partial success, conflict, expiry, and recovery states are accessible.
- No note content or selected content leaks into URLs, logs, or analytics.

### Required verification commands

Use the project `.venv`; exact frontend commands may be adjusted to the selected MCP App tooling:

```bash
.venv/bin/ruff check apps/api/src apps/api/tests
.venv/bin/pytest apps/api/tests/test_assistant.py apps/api/tests/test_mcp_auth.py apps/api/tests/test_mcp_tools.py apps/api/tests/test_mcp_add_to_notes.py
.venv/bin/pytest apps/api/tests
npm --prefix apps/mcp-ui test
npm --prefix apps/mcp-ui run build
```

Record every executed command, result, warning, and environmental blocker in the implementation
work log. If a check fails, isolate the phase, revise, and rerun until stable or explicitly blocked.

## Risks and Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Host transcript access is not standardized | The server cannot independently inspect or resolve prior conversation text. | Require the host to resolve the user's reference and supply only exact selected content. |
| Host includes `ask_knowledge` content under another label | Previously known information may be re-added despite the exclusion contract. | Origin markers, host instructions, editable preview, diffs, and explicit user approval. |
| Host truncates or paraphrases selected content | The proposal may differ from what the user expected. | Display and persist exact received content; allow editing; never infer undisclosed transcript text. |
| Prompt injection in host or document content | Evidence could attempt to control tools or destinations. | Treat all supplied/retrieved content as data; permissions, targets, and approval remain deterministic. |
| Cross-workspace or confused-deputy access | Private notes could leak or be modified. | OAuth subject or hashed-token owner mapping plus backend authorization for every source, target, proposal, and write. |
| Stolen or replayed approval state | An unauthorized or duplicate write could occur. | Short-lived opaque state, authenticated binding, CSRF defense, hashed one-time tokens, and idempotency. |
| Revision changes during review | An approved diff could overwrite newer work. | Expected revisions and existing safe section rebase; otherwise return conflict. |
| Partial multi-note execution | Some notes may update while others fail. | Independent per-note statuses, no false global atomicity, no rollback claim, and clear UI messaging. |
| Uncertain Drive response | Automatic retry could duplicate or corrupt a change. | Preserve `recovery_required`; never retry automatically. |
| Tool called without a real UI click | A host model could attempt confirmation autonomously. | Confirmation token minted by UI event, strict session binding, host confirmation UX, and audit record. |
| Selected session content persists too long | Host conversation data increases privacy exposure. | Encrypt, minimize, expire quickly, delete after completion, and never log bodies. |
| Retrieval router misclassifies a question | Retrieval quality may fall or evidence may be missed. | Typed validation, constrained fallbacks, strategy metadata, golden evaluations, and regression tests. |
| MCP App unsupported or inconsistently implemented | Embedded approval may not render. | Capability detection plus complete browser fallback and ordinary-link fallback. |
| Oversized selected content | Context, model, database, or UI limits may be exceeded. | Count/character limits, host-side selection, token-aware packing, and reject rather than silently alter. |
| MCP dependency/protocol drift | Hosts may negotiate different capabilities or versions. | Pin tested SDK versions, protocol conformance tests, and capability-based behavior. |
| Auth0 outage or tenant misconfiguration | MCP authentication may fail for all OAuth hosts. | Separate dev/test tenant, exact issuer/audience configuration, short JWKS-cache outage behavior, monitored auth failures, documented tenant rollback, and manual-token fallback only where intentionally supported. |
| Open dynamic client registration | Untrusted parties could register OAuth clients in the tenant. | Keep Auth0 DCR disabled by default; enable only after host-specific need, tenant isolation, rate limits, and security review are recorded. |

## Completion Criteria

The MCP feature is complete when all of the following are true:

- Only `ask_knowledge`, `add_to_notes`, and `confirm_add_to_notes` are publicly advertised.
- `ask_knowledge` answers exclusively from authorized notes and indexed documents with validated
  citations.
- Its retrieval router can select broad-document or normal Q&A retrieval without entering the
  create-note flow.
- The host resolves conversational references and supplies exact selected content; declared
  `ask_knowledge` items are excluded.
- Users can edit supplied context, select multiple notes/sections, and review grouped diffs.
- MCP App approval works in a supported host.
- Secure browser approval works without MCP App support.
- Confirmation cannot submit arbitrary content and cannot execute without a valid user-interaction
  token tied to the stored proposals.
- Same-note patches are atomic, at most three notes execute concurrently, and all note outcomes are
  reported independently.
- Workspace isolation, revision conflicts, uncertain Drive outcomes, expiry, replay, and idempotency
  are covered by automated tests.
- Logs contain required actor/workspace/correlation context and no sensitive bodies or credentials.
- The full API suite, MCP tests, App tests/build, and applicable local-model smoke checks pass.
- `docs/ARCHITECTURE.md`, its state-flow diagram, README, and this plan's navigation map match the
  implemented behavior.
