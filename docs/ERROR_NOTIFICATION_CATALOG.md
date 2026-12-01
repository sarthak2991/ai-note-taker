# Error Notification Catalogue

## Plan Navigation Graph

```mermaid
graph TD
    A[Purpose and decision] --> B[Delivery rules]
    B --> C[Error catalogue]
    C --> D[Message-writing rules]
    D --> E[Implementation acceptance criteria]
```

Quick line map: Purpose and decision (15); Delivery rules (29); Error catalogue (45); Message-writing rules (77); Implementation status (85).

## Purpose and decision

This document defines the user-facing error messages to approve before replacing the current inline error text in the mobile app. It covers the API's approved public errors, client transport errors, Google onboarding, workspace actions, and operational tools.

Proposed product decision:

- An error creates a persistent entry in the notification panel, opened from a notification button in the app header.
- The app shows one error toast at a time for **5 seconds** as immediate feedback. If a new toast arrives before the current one expires, it replaces the visible toast and starts its own five-second timer. The earlier notification remains in the panel; toast replacement or timeout does not remove any panel entry.
- The toast contains the title and short message only. The panel retains the action, timestamp, severity, and safe support reference when available.
- An error should no longer appear as general-purpose inline page text. Keep inline validation only when it identifies a specific field and tells the user how to correct it. Keep an operation's loading/retry state where it is necessary to complete that operation.
- No provider response, OAuth detail, token, file content, or raw server exception may be shown in either surface.

The notification system is implemented for the shared React Native web, iOS, and Android app. It maps public API codes to approved copy, shows one five-second toast at a time, retains notifications in the panel, deduplicates repeated entries, and keeps safe API request IDs as support references. Feature-specific retry controls remain where they already exist; the panel does not yet run a retry action itself.

## Delivery rules

| Situation | Toast | Notification panel | Inline UI |
| --- | --- | --- | --- |
| Recoverable action failure | Error, 5 seconds; one visible toast, replaced immediately by a newer toast | Yes, unread until opened/dismissed | Only the action's retry affordance |
| User-correctable form/input issue | Warning, 5 seconds | Yes | Field-specific guidance remains by the field |
| Temporary progress/queued result | Success or info, 5 seconds | No by default | Existing progress state may remain |
| Access denied or sign-in expired | Error, 5 seconds | Yes | A visible Sign in / Retry control may remain |
| Fatal startup/API availability failure | Error, 5 seconds when the UI can render it | Yes after panel is available | Status/retry screen remains, because it is the recovery path |

Each panel entry should contain:

1. Severity (`error` or `warning`), title, and user message.
2. The action that failed (for example, `Save note`), local timestamp, and a `Retry` action only if retrying is safe.
3. The API `request_id` as a copyable “Support reference” when one exists. Do not expose HTTP status, stack traces, OAuth/provider diagnostics, credentials, or content.

## Error catalogue

| Trigger / public code | Toast title | User message | Panel context and action |
| --- | --- | --- | --- |
| Network cannot reach API | Connection problem | We couldn’t reach AI Notes. Check your connection and try again. | Action name; `Retry`. |
| API health check timed out | Connection timed out | AI Notes took too long to respond. Check the server address and try again. | `Check connection`; `Retry`. |
| `invalid_request` (400) | Couldn’t complete request | We couldn’t complete that request. Review your changes and try again. | Action name; no blind retry if submitted data is invalid. |
| `sign_in_required` (401) | Sign in required | Your session has ended. Sign in again, then retry your action. | `Sign in`; preserve any safe unsent draft locally where supported. |
| `access_denied` (403) | Access denied | You don’t have permission to do that. | Action name; no retry. |
| `not_found` (404) | Item unavailable | This item is no longer available. Refresh your workspace and try again. | Affected item type; `Refresh`. |
| `conflict` (409) | Changes need refreshing | This item changed elsewhere. Refresh it before trying again. | Affected item; `Refresh`. Never overwrite without a new explicit save. |
| `payload_too_large` (413) | File is too large | This file is too large to upload. Choose a smaller file and try again. | File name only; no retry. |
| `validation_failed` (422) | Check your information | Some information is missing or invalid. Review the highlighted fields and try again. | Action name; field errors remain inline if the API can safely identify them. |
| `rate_limited` (429) | Please wait | Too many requests were sent. Wait a moment, then try again. | Action name; retry becomes available after the server-provided wait when available. |
| `upstream_unavailable` (502) | Connected service unavailable | A connected service is unavailable right now. Try again shortly. | Action name; `Retry`. |
| `service_unavailable` (503) | Service temporarily unavailable | AI Notes is temporarily unavailable. Try again shortly. | Action name; `Retry`. |
| `internal_error` (500) | Feature-specific service error | We’re having a temporary problem with _[feature]_. No action is needed right now; we’re working on it. | The title names the failed feature and the panel retains the support reference. |
| Unknown client failure | Feature-specific error | We couldn’t _[action]_. If this continues, share the support reference with us. | The title names the failed feature. Avoid claiming an ownership cause that the client cannot establish. |
| AI preference validation/configuration failure | Check AI preferences | Some AI preferences are unavailable or invalid. Configure only models with saved credentials, review model and OCR settings, then try again. | `Save AI preferences`; panel retains the support reference when supplied. |
| Confirmed internal failure while saving AI preferences | We couldn’t save AI preferences | We’re having a temporary problem saving your AI preferences. Please try again shortly. | Use this ownership language only for a confirmed `500 internal_error`; retain the support reference. |
| Google sign-in cancelled/failed | Google sign-in didn’t finish | We couldn’t complete Google sign-in. Try again when you’re ready. | `Connect Google Drive`; `Try again`. A deliberate cancellation should create no error notification. |
| Google Drive root setup/provisioning failed | Google Drive setup failed | We signed you in, but couldn’t finish setting up your AI Notes folder. Retry setup. | `Set up Google Drive`; `Retry setup`. |
| Google Drive picker unavailable/failed | File picker unavailable | We couldn’t open Google Drive to choose files. Try again. | `Choose files`; `Try again`. |
| Save, restore, move, trash, create, or sync action fails | Changes weren’t saved | We couldn’t save your changes to Google Drive. Your last confirmed version is unchanged. | Specific action and item name where safe; `Retry`. Use “sync” rather than “save” for manual sync. |
| Upload or indexing queue fails | File couldn’t be prepared | We couldn’t prepare this file for indexing. Try again shortly. | File name and action; `Retry`. |
| Unsupported source type | File type not supported | This file type can’t be indexed. Choose a supported file and try again. | File name and supported-type link/help when available; no retry. |
| Indexing still in progress | File is still indexing | This file is still being indexed. You can use it when indexing finishes. | File name; informational entry only, not error severity. |
| Re-indexing/extraction fails | Couldn’t index file | We couldn’t index this file. Try re-indexing it shortly. | File name and safe job/error code only if it has user-facing meaning; `Re-index`. |
| Assistant request or proposal generation fails | Assistant request failed | We couldn’t complete the assistant request. Your notes were not changed. Try again shortly. | Mode/action and Support reference; `Retry`. Do not restate raw API text beside the prompt. |
| No eligible sources / too many sources / no update target | Choose sources or a note | Select at least one eligible source and the required note, then try again. | Exact local condition; no retry button—return focus to selection. |
| Proposal apply/dismiss/edit fails | Proposal wasn’t updated | We couldn’t update this proposal. No unconfirmed changes were applied. | Proposal action; `Retry`. |
| AI preference, rule, or encrypted credential save/remove fails | Settings weren’t saved | We couldn’t save your settings. Try again. | Settings section; `Retry`. Never name or reveal credential values. |
| Internal-tools list/load operation fails | Couldn’t load details | We couldn’t load these operational details. Try again. | Tool name; `Retry`. Keep allowlist/permission handling separate. |
| Live deployment-operation stream ends/fails | Live updates interrupted | We lost the live operation updates. Refresh to see the latest status. | Operation/service name; `Refresh`. |

## Message-writing rules

- Start with the outcome, then the next useful action. Avoid technical causes unless the user can act on them.
- Prefer “we” for system failures and name the user’s object only when doing so is safe and useful.
- Use “unchanged” only when the operation is known not to have been applied. Otherwise say that the result is unknown and instruct the user to refresh.
- A server-provided public message is input to this catalogue, not text that feature code should render directly. The notification layer owns final wording.
- Every API error title names the feature or action involved. Confirmed internal `500` failures and unavailable services say that no action is needed now; connection, validation, configuration, access, and conflict errors give the matching recovery action.
- Deduplicate identical errors caused by one action, refresh the timestamp/count, and keep the newest entry first. Repeated errors may show `Occurred 3 times` in the panel; do not repeat toasts more than once every 5 seconds.
- Show only one toast at a time. A newly emitted toast replaces the currently visible toast immediately and receives a fresh five-second timeout; retain both notifications in the panel.

## Implementation status

- Complete: a shared notification store accepts typed safe errors from the API client and local feature failures.
- Complete: the top-level app renders a notification button, unread count, accessible panel, and “Clear all” control.
- Complete: a toast is accessible, lasts five seconds, and is replaced immediately by a newer toast while panel entries persist.
- Complete: generic error text was removed from onboarding, workspace, assistant, ingestion, Docker, and internal-log panels. Recovery controls remain with their operations.
- Complete: API `code` and `request_id` are preserved as structured metadata and support references.
- Complete: focused tests cover public API mapping and repeated-notification deduplication.
- Deferred: notification-panel retry routing requires each action to supply a safe retry callback. Existing Retry controls remain available for API status and Drive setup.
