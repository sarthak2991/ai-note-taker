# UI Reference

This document records the current Expo UI in `apps/mobile/src`. UI coding agents should compare each requested UI change with the implemented result and update the change record below. The code remains the source of truth when this reference is stale.

## Current screens and surfaces

| Surface | Current behavior | Source |
| --- | --- | --- |
| Signed-out home | AI Notes header, notification control, introductory hero, Connect Google Drive action, setup feedback, and three workflow cards. | `src/app/index.tsx` |
| Signed-in home | API loading/status feedback, connected workspace, notifications, and internal tools. | `src/app/index.tsx` |
| Workspace | Drive note selection and sync, re-index controls, note list and note-viewer side panel in modals, linked conversation cards, assistant Q&A/Create/Update flows, document attachments, proposal review and confirmation. | `src/components/WorkspacePanel.tsx` |
| Key settings | Authenticated route for provider and LlamaParse keys, model enablement, and OCR tier preferences; provides return navigation and notifications. | `src/app/keys.tsx`, `src/components/KeyConfigurationPanel.tsx` |
| Internal tools | Tabs for logs, ingestion inspection, and Docker operations for allowed users. | `src/components/InternalToolsPanel.tsx` |
| Shared feedback | API status control, toast and notification panel, Markdown display, and common theme tokens. | `src/components/StatusCard.tsx`, `src/notifications.tsx`, `src/components/MarkdownText.tsx`, `src/theme.ts` |

## UI change record

For each future UI change, add an entry with the request, affected surface, actual implementation, verification, and any gap between requested and delivered behavior. Update the current-screens table when the visible UI changes.

| Request | Affected surface | Change delivered | Verification | Remaining gap |
| --- | --- | --- | --- | --- |
| Baseline inventory of existing UI | All surfaces above | Documented current screens from source inspection; no UI code changed. | Compared route and component descriptions with `docs/ARCHITECTURE.md`. | None identified. |
| Approved note conversation viewer | Workspace | Note rows open a side-panel note viewer; approved note-linked conversations render as cards and open to show their persisted messages. `Use` remains an explicit assistant-grounding action and `Re-index` remains separate. | Backend note-conversation endpoint plus mobile typecheck/tests. | Conversation cards are available only after an approval is successfully applied; rejected proposals are intentionally absent. |
