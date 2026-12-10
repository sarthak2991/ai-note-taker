# UI Reference

This document records the current Expo UI in `apps/mobile/src`. UI coding agents should compare each requested UI change with the implemented result and update the change record below. The code remains the source of truth when this reference is stale.

## Current screens and surfaces

| Surface | Current behavior | Source |
| --- | --- | --- |
| Signed-out home | AI Notes header, notification control, introductory hero, Connect Google Drive action, setup feedback, and three workflow cards. | `src/app/index.tsx` |
| Signed-in home | API loading/status feedback, connected workspace, notifications, and internal tools. | `src/app/index.tsx` |
| Workspace | Drive note selection and sync, re-index controls, note list and note-viewer side panel in modals, linked conversation cards, assistant Q&A/Create/Update flows, document attachments, actionable Drive citations in a read-only Markdown viewer, external web citations, compact proposal rows with accessible selection checkboxes, Edit actions, colored add/remove/replace action pills, tightly spaced current and resulting target-section previews, and explicit apply confirmation. | `src/components/WorkspacePanel.tsx`, `src/components/proposal-preview.ts` |
| Key settings | Authenticated route for provider and LlamaParse keys, model enablement, and OCR tier preferences; provides return navigation and notifications. | `src/app/keys.tsx`, `src/components/KeyConfigurationPanel.tsx` |
| Internal tools | Tabs for logs, ingestion inspection, and Docker operations for allowed users. | `src/components/InternalToolsPanel.tsx` |
| Shared feedback | API status control, toast and notification panel, Markdown display, and common theme tokens. | `src/components/StatusCard.tsx`, `src/notifications.tsx`, `src/components/MarkdownText.tsx`, `src/theme.ts` |

## UI change record

For each future UI change, add an entry with the request, affected surface, actual implementation, verification, and any gap between requested and delivered behavior. Update the current-screens table when the visible UI changes.

| Request | Affected surface | Change delivered | Verification | Remaining gap |
| --- | --- | --- | --- | --- |
| Baseline inventory of existing UI | All surfaces above | Documented current screens from source inspection; no UI code changed. | Compared route and component descriptions with `docs/ARCHITECTURE.md`. | None identified. |
| Approved note conversation viewer | Workspace | Note rows open a side-panel note viewer; approved note-linked conversations render as cards and open to show their persisted messages. `Use` remains an explicit assistant-grounding action and `Re-index` remains separate. | Backend note-conversation endpoint plus mobile typecheck/tests. | Conversation cards are available only after an approval is successfully applied; rejected proposals are intentionally absent. |
| Approved Drive citation viewer | Workspace | Assistant citations with a note or attachment ID open a separate read-only viewer using authorized APIs and `MarkdownText`. Attachment text is returned only for the current Drive revision; loading, pending, unavailable, unsupported, and failed states are shown. Web citation URLs still open externally. | API attachment-viewer tests, focused Vitest client/component tests, mobile typecheck/lint, and Playwright test discovery; full browser execution was blocked by unavailable local Expo ports. | Browser execution remains to be rerun when the local Expo web server ports are available. |
| Retryable interrupted approvals | Workspace | Recovery cards now offer explicit `Reconcile and retry` and `Dismiss safely` actions. Retry reconciles the durable Drive operation identity before reusing the approval group; no automatic retry is performed. | Focused API tests, client tests, and TypeScript typecheck. | Full browser execution remains to be rerun when the local Expo web server ports are available. |
| Compact proposal review | Workspace | Each proposal is a compact selectable row with an accessible checkbox and Edit action. Updates show a green Add, red Remove, or orange Replace pill; the current target section and exact resulting section are previewed with compact spacing, including no extra bottom margin after Markdown headings. Removals state that the section will be absent. Creates show the proposed note. The group action reads “Apply selected changes,” and explicit confirmation states that unchecked changes will be rejected. Edit and interrupted-change recovery actions remain available. | Mobile TypeScript check and lint passed; Vitest passed (46 tests, including 5 preview-helper cases). Playwright could not start the workspace spec because Expo ports 8082, 8083, and 18572 were unavailable. | Browser-level assertions remain unverified until an Expo web server can start. |

The visual application state flow diagram remains accurate; approval routing, confirmation, and persistence behavior are unchanged.
