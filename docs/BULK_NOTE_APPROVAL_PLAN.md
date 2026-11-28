# Bulk Note Approval and Proposal Editing Plan

> **Status:** Implemented, including the post-review safeguards. Changes remain unstaged until verification is complete.

## Plan Navigation Graph

```mermaid
flowchart TD
    A[Outcome and decisions] --> B[Current behavior]
    B --> C[Target user flow]
    C --> D[API and domain contract]
    D --> E[Mobile review panel]
    E --> F[Persistence and safety]
    F --> G[Implementation sequence]
    G --> H[Tests and verification]
    H --> I[Resolved review safeguards]
    I --> J[Documentation and rollout]
```

## Quick Line Map

- Outcome and decisions — line 33
- Current behavior and affected code — line 70
- Target user flow — line 86
- API and domain contract — line 134
- Mobile review panel — line 206
- Persistence, conflicts, and observability — line 233
- Implementation sequence — line 258
- Tests and verification — line 277
- Resolved review safeguards — line 332
- Documentation and rollout — line 373

## Outcome and Decisions

Replace the current single-proposal approval experience with a shared, proposal-group review
workflow for both update-note and create-note proposals:

- Each pending section proposal has a checkbox; only checked proposals are eligible to apply.
- The user submits one **Approve selected changes** action for an update note. The client sends the
  reviewed proposal IDs and checked proposal IDs together, preserving the existing one-Drive-write
  guarantee for selected non-overlapping patches.
- Before this action is sent, a confirmation states that all unchecked proposals in that reviewed
  note will be rejected. Confirming applies the checked proposals and rejects the unchecked ones.
- Create-note proposals use this same review UI and edit panel. A create proposal is its own group;
  it has one checkbox and the same explicit confirmation before execution.
- The user can open an **Edit** panel for a proposal, change its editable content, save it, then
  include or exclude it with its checkbox.
- Remove the single approval decision API and per-card Approve/Reject controls. Rejection occurs
  only as the confirmed unchecked portion of a submitted group.

### Scope assumptions to confirm during implementation

For updates, the editor changes generated section-patch content only. For creates, it changes the
generated note content and proposed name. In both cases, the editor does not alter the target,
destination/scope, patch section, patch operation, citations, expected Drive revision, or proposal
provenance. The server reconstructs the effective proposal from immutable stored fields.

### Out of scope

- Automatic approval or direct Drive writes from the edit panel.
- Changing proposal generation, retrieval, citations, or Drive ownership.
- Removing recovery handling for interrupted Drive writes.

### MCP security invariants

MCP support is explicitly in scope. The implementation must preserve, rather than redesign, MCP
authentication, owner/workspace checks, origin-bound CSRF, no-store/CSP/frame protections, and the
single-use confirmation-token security model while extending its reviewed/selected decision payload.

## Current Behavior and Affected Code

The relevant architecture is described in `docs/ARCHITECTURE.md`: section updates are persisted as
independent approvals, and the approval service can atomically claim same-note updates, apply all
non-overlapping patches, and write the note once.

| Area | Current behavior | Planned change |
| --- | --- | --- |
| `WorkspacePanel.tsx` | Renders every pending approval card with individual Approve/Reject controls plus an all-notes action. | Render shared update/create proposal groups with checkboxes, edit controls, selected counts, and an unchecked-means-reject confirmation. |
| `approval-actions.ts` | Filters pending note approvals, groups them, and provides a concurrency helper for all notes. | Add pure selection/group helpers; retain bounded concurrency only if cross-note “approve selected in all notes” remains a deliberate UI action. |
| `client.ts` | Exposes both `decideApproval` and `decideNoteApprovals`. | Remove the single-decision client method; rename/document the retained bulk method around selected note proposals. |
| `routes/assistant.py` | Provides `POST /approvals/{id}/decision` and `POST /approvals/batch-decision`. | Remove the single-decision route and replace the batch contract with reviewed/selected IDs; add a safe proposal-edit endpoint. |
| `services/assistant.py` | Executes one proposal or atomically batches same-note section patches. | Make grouped approval the only execution boundary; atomically reject reviewed unchecked proposals and add constrained replacement validation for update/create edits. |
| `ApprovalRequest` | Persists immutable generated proposal JSON and approval execution state. | Persist validated user edits with audit metadata without overwriting the original generated proposal. |
| MCP review/confirmation | Displays linked Add-to-Notes proposals and mints a single-use token bound to displayed approval IDs. | Use the same group/checkbox/edit/confirm semantics; bind the token to the complete reviewed and selected sets. |

## Target User Flow

```mermaid
sequenceDiagram
    participant U as User
    participant M as Mobile review panel
    participant A as Assistant API/service
    participant D as Google Drive

    A-->>M: Pending proposals grouped by target note
    U->>M: Check one or more proposals for a note
    opt Edit a proposal
        U->>M: Open Edit panel and change proposed content
        M->>A: Save validated replacement for pending proposal
        A-->>M: Updated pending proposal and preview
    end
    U->>M: Approve selected changes for this group
    M-->>U: Confirm checked apply; unchecked reject
    U->>M: Confirm
    M->>A: Group decision with reviewed and checked approval IDs
    A->>A: Claim reviewed IDs; validate same note and no overlap
    A->>D: Write merged content once with revision check
    A-->>M: Executed statuses or actionable conflict/recovery state
```

1. Pending `update_note` approvals are shown under their target note, while each `create_note`
   proposal appears in the same component as its own proposal group.
2. Every proposal starts unchecked. The UI indicates the selected count and disables approval when
   zero proposals are selected or a request is in progress.
3. The proposal preview remains readable beside the checkbox. An Edit control opens a dedicated
   panel (modal/bottom sheet on native and an accessible panel/modal on web). Updates show the
   existing content read-only and the proposed section content in a multiline editable input;
   creates show editable title and content inputs.
4. Saving an edit validates and persists the replacement while the approval is still pending, then
   returns the user to the same note group with its selection retained.
5. On Approve, a confirmation names the number of selected proposals that will be applied and the
   number of unchecked proposals that will be rejected. Cancelling changes nothing. Confirming
   sends the complete reviewed set and its checked subset; it never silently rejects a proposal
   that was not displayed in the group.
6. The API applies selected update patches in one write and marks the reviewed unchecked update
   approvals rejected in the same decision workflow. A selected create proposal executes once;
   its one-item group has no unchecked peer to reject.
7. MCP App and browser-fallback review use the identical group, edit, and confirmation semantics;
   their confirmation action remains protected by the existing origin-bound CSRF and single-use
   token checks.
8. Non-note approvals and `recovery_required`/`failed` records retain their existing specialized
   displays until their workflows are separately redesigned.

## API and Domain Contract

### Remove the single approval flow

Remove `ApprovalDecisionRequest` and `POST /api/v1/assistant/approvals/{approval_id}/decision`.
The implementation keeps a narrow, non-routed `decide_approval` compatibility adapter for existing
internal callers and persisted test/integration code; it delegates approvals to the group service
and cannot be called by the new mobile or MCP clients. The mobile client’s old wrapper is retained
only as a deprecated group-endpoint adapter and rejects individual rejection. Do not weaken the
MCP token/session binding.

Replace `POST /api/v1/assistant/approvals/batch-decision` with an intent-specific group-decision
endpoint (or version it if deployed-client compatibility requires that), used for both update and
create groups. Its request must contain the complete reviewed set plus the selected subset, for
example:

```json
{
  "reviewed_approval_ids": ["a", "b", "c"],
  "selected_approval_ids": ["a", "c"],
  "decision": "approve_selected_reject_unselected"
}
```

The service calculates `reviewed - selected` server-side and rejects those approvals only after the
user has confirmed the UI message. It must reject a request with a selected ID outside the reviewed
set, duplicate IDs, empty selection, or a reviewed set that does not exactly match the pending
proposals that were returned for that group. The latter prevents silently deciding a newly arrived
or undisplayed proposal.

For update groups, invariants remain:

- 1–100 unique reviewed IDs, all pending, all owned by the authenticated workspace.
- All records target the same note and are `update_note` section-patch proposals.
- No overlapping normalized sections.
- Atomic status claim before the Drive call, one revision-checked `update_note` write for the
  selected set, rejection statuses for the unselected set, and existing conflict/recovery behavior.

For a create group, the same endpoint accepts exactly one reviewed/selected pending `create_note`
approval and executes it once. It rejects mixed operations or target groups. Do not retain an
individual rejection endpoint: this makes the server contract match the confirmed UI decision and
prevents an accidental return to per-proposal execution.

### Edit endpoint

Add `PATCH /api/v1/assistant/approvals/{approval_id}/proposal` for a pending note-update or
create-note approval. The request is operation-specific: an update supplies only `patch_content`;
a create supplies `name` and `content`. It must reject blank content unless the original operation
explicitly permits an empty value. The service must:

1. Authorize workspace ownership and require `pending` status.
2. Load and validate the stored proposal before changing it.
3. Permit an update replacement only for exactly one editable, non-remove section patch, and a
   create replacement only for a single create-note proposal; reject other proposal shapes with a
   stable public error.
4. Rebuild and validate the proposal using the original immutable fields, preserving citations,
   target, section, operation, expected revision, and generated preview context.
5. Record an audit-safe edit event and return the standard `ApprovalResponse`.

The server, rather than the client, reconstructs proposal JSON so the client cannot submit altered
citations, IDs, target sections, destinations, scopes, or revision constraints.

### MCP parity

Apply this contract to `routes/mcp_review.py`, the MCP App `ui://` resource, and the browser
fallback. The review response must expose each complete group and its editable fields, not merely a
flat approval-ID list. When the user confirms, mint the hash-only single-use token against the
session ID, the exact ordered/canonicalized `reviewed_approval_ids`, and the exact selected subset.
`confirm_add_to_notes` must consume that stored decision and delegate to the group-decision service;
it must not accept caller-supplied IDs or use a legacy single-approval execution path. Cancellation,
regeneration, expiration, CSRF, no-store/CSP/frame protections, and ownership checks remain intact.

## Mobile Review Panel

Implement the shared panel in small components rather than expanding `WorkspacePanel.tsx` further;
reuse it from the MCP App review resource and the secure browser fallback:

- `ProposalReviewGroup`: update-note title or create-note destination, pending proposal count,
  selected count, Select all/Clear controls, list of proposal rows, and the group approve button.
- `ProposalSelectionRow`: controlled checkbox, compact before/proposed preview, and Edit action.
- `ProposalEditPanel`: receives a proposal ID and operation-specific display values; owns the
  update-content or create-name/content draft, saves through the typed client function, exposes
  validation/API errors accessibly, and clears its draft when dismissed.
- `approval-actions.ts`: pure functions for eligible proposal filtering, grouping, and pruning stale
  selected IDs after refresh. Unit-test these helpers.

Store checked IDs as `Set<string>` (or an immutable serializable equivalent appropriate for React
state), scoped by proposal group. When refresh changes approval status, remove IDs no longer
pending. Use accessible labels that include the proposal section/name and expose checked state to
screen readers. Editing must not auto-check an item; selection stays an explicit user decision.

On group approval, open a confirmation dialog rather than dispatching immediately. Its body must
say, in plain language, “Approve **X** selected change(s). **Y** unchecked change(s) will be
rejected.” It must identify the note/destination, give equal visual weight to Cancel and Confirm,
and invoke the group endpoint only after an explicit confirm action.

Do not keep the current “Approve all note changes” wording. Do not add a cross-note action in this
change: each confirmation must make the rejected unchecked count unambiguous for one group.

## Persistence, Conflicts, and Observability

Add a migration only if edit provenance is stored in new columns. Preferred shape:

- Keep `ApprovalRequest.proposal` as the original generated proposal.
- Add nullable `edited_proposal`, `edited_at`, and `edited_by_user_id` fields (or a dedicated
  append-only `approval_edits` table if edit history is required beyond the latest revision).
- At execution, choose the validated edited proposal when present; the original remains available
  for audit and comparison.

The edited proposal remains subject to existing stale-section validation and merge/rebase checks.
The edit endpoint must not execute a Drive operation or reset an approval in `executing`, `executed`,
`failed`, `recovery_required`, or `rejected` state.

The group decision must reach a terminal outcome for every reviewed approval. If the selected update
write conflicts before Drive execution, restore the entire reviewed set to pending—none may become
rejected. Once a write reaches an uncertain external outcome, preserve the current recovery-required
guarantee and never report unselected items rejected unless their status transition was durably
committed under the same claimed group decision.

Use existing `AssistantService._log` conventions. New household/workspace-scoped logs must include
the workspace/household identifier and normalized actor email through the existing context helper;
use short messages such as “Proposal edit saved” and “Selected batch approved”. Never log proposal
or note content, citations with content, provider credentials, or tokens.

## Implementation Sequence

1. Re-read the approval and MCP call graph; list every caller of the single-decision route/service
   and confirmation-token format before deletion or migration.
2. Add the proposal-edit persistence migration and SQLAlchemy model fields, including a downgrade
   path consistent with the project’s Alembic conventions.
3. Implement validated update/create edit methods and routes; make execution resolve the effective
   (original or edited) proposal while preserving all group invariants.
4. Implement the reviewed/selected group-decision service with confirmed-unchecked rejection,
   then remove the public single-decision API/service/client route and update all internal callers.
5. Refactor the mobile review UI into shared update/create groups with controlled checkboxes, the
   edit panel, and the explicit confirmation dialog; remove per-card Approve/Reject and the
   blanket all-pending action.
6. Update the MCP review response, MCP App resource, browser fallback, confirmation-token binding,
   and confirmation service to use the exact same group decision.
7. Update architecture descriptions and both Mermaid state-flow diagrams in
   `docs/ARCHITECTURE.md` to show select → optional edit → note-scoped bulk approval → one write.
8. Run focused checks, then the relevant API and mobile test suites; fix regressions before rollout.

## Tests and Verification

### API/domain tests

- A confirmed group decision accepts the complete reviewed set plus its selected subset, applies
  selected same-note patches in one Drive update, and rejects the reviewed unchecked proposals.
- Cancelling the client confirmation sends no request and leaves every proposal pending.
- A request whose reviewed set is incomplete, contains undisplayed/new IDs, has a selected ID
  outside that set, or has no selected IDs fails without any status or Drive change.
- Mixed-note, duplicate, missing, non-pending, non-note, full-document, and overlapping-section
  requests fail without a Drive write.
- Allowed update and create edits persist, preserve immutable proposal fields/citations, and are
  used by the later group execution.
- Disallowed edits (wrong workspace, terminal/executing state, invalid proposal shape, altered
  structure, destination/scope mutation, or invalid content) fail safely.
- Stale edited patches follow the same safe-rebase or conflict behavior as generated patches.
- The deleted single-decision route returns 404 and has no remaining first-party caller.
- MCP review and browser confirmation expose the same editable group model; their confirmation
  token remains token-bound and single-use for the exact reviewed and selected ID sets, applies
  selected proposals only, and rejects the confirmed unchecked set.

### Mobile tests

- Selection is initially empty, toggles independently, supports select/clear, and is pruned after
  a refresh for both update and create groups.
- The approve control is disabled with none selected; its confirmation accurately reports selected
  and unchecked/rejected counts, and Cancel has no side effects.
- Confirm sends complete reviewed plus checked subsets for its group, never a cross-note set.
- The shared edit panel initializes update and create drafts correctly, saves only allowed editable
  fields, reports errors, and does not alter selection implicitly.
- Terminal/recovery approvals remain visible in their existing safe states.

### Commands to run during implementation

Use the project `.venv`, without running or downloading a local model:

```sh
./.venv/bin/pytest apps/api/tests/test_assistant.py apps/api/tests/test_mcp_add_sessions.py
cd apps/mobile && npm run typecheck && npm test && npm run lint
```

The implementation was verified with:

- `./.venv/bin/pytest -q apps/api/tests/test_assistant.py apps/api/tests/test_mcp_add_sessions.py` —
  72 passed.
- `cd apps/api && PYTHONPATH=../.. ../../.venv/bin/pytest -q tests` — 258 passed, 4 existing
  Alembic deprecation warnings. `PYTHONPATH=../..` is required so the repository-level
  `evaluation` package is importable.
- `cd apps/mobile && npm run typecheck && npm test && npm run lint` — typecheck, 28 tests, and lint
  passed.
- `cd apps/api && ../../.venv/bin/alembic heads` — `20261128_0027` is the migration head.

The plan navigation graph and line map were refreshed after implementation. All changes remain
unstaged.

## Resolved Review Safeguards

The following post-implementation review findings are resolved and covered by focused API and
mobile checks.

### Require a complete reviewed note group

`decide_approval_group` now loads every pending `update_note` approval for the target note before
claiming and requires an exact ID-set match with `reviewed_approval_ids`. A partial or stale reviewed
set receives a refresh-required conflict. The narrow non-routed legacy adapter retains its documented
single-decision compatibility behavior.

### Make the MCP review UI operational

The MCP App resource now uses the authenticated `review_add_to_notes` action bridge to persist
proposal edits and mint a confirmation token, then invokes `confirm_add_to_notes` with the same
reviewed and selected IDs. The secure review link remains available for hosts without MCP App tool
actions.

### Preserve a path for other pending operations

The mobile grouping helper now presents every pending supported operation. Update proposals remain
note-scoped groups; create and other operations are isolated, non-editable one-proposal groups that
use the existing safe execution path.

### Return a recoverable MCP conflict response

`confirm_add_to_notes` now catches stale conflicts after group execution restores proposals to
pending, persists a token-bound privacy-safe conflict result, and returns it on replay. This avoids
an unhandled error after consuming a confirmation token and tells the user to refresh/review again.

## Documentation and Rollout

Update `docs/ARCHITECTURE.md` only with the implementation, not while this is a proposal: it is the
runtime source of truth today. The future diagrams must show shared create/update review groups,
checkboxes, optional editing, explicit unchecked-rejection confirmation, the per-note single write,
and MCP review/token flow using the same decision before existing conflict/recovery branches.

Ship behind a short-lived feature flag or staged deployment if the application has a suitable
configuration boundary. Monitor only privacy-safe metrics: batch size, successful note writes,
validation failures, stale conflicts, recovery-required outcomes, and edit-save failures. Roll back
by hiding the new review panel and restoring the prior compatible client only if the retained API
contract has not yet been removed; after removal, rollback must use a prepared compatible release,
not a database downgrade during an active approval.
