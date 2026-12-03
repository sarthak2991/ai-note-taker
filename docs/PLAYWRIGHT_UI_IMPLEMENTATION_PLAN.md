# Playwright UI Implementation Plan

## Plan Navigation Graph

```mermaid
graph LR
  A[Scope and baseline] --> B[Test-first implementation]
  B --> C[Required test cases]
  C --> E[UI implementation after test handoff]
  E --> F[Verification]
```

Quick line map: Scope and baseline — 15; Test-first implementation — 21; Required test cases — 27; UI implementation after authorization — 35; Verification — 41.

## Scope and baseline

The approved home and Configure keys pages are the design baseline. Preserve their existing design and cover conditional states explicitly; change the note and attachment selection panels, composer chip alignment, and refresh authentication behavior as specified. Playwright covers the Expo web experience; native platforms still require separate verification.

Relevant code: `apps/mobile/src/app/index.tsx`, `apps/mobile/src/app/keys.tsx`, `apps/mobile/src/components/WorkspacePanel.tsx`, `apps/mobile/src/components/KeyConfigurationPanel.tsx`, `apps/mobile/src/auth/use-google-onboarding.ts`, and `apps/mobile/src/auth/session-storage.ts`. Existing frontend tests use Vitest; Playwright is not yet configured.

## Test-first implementation

1. Add Playwright as a development dependency, browser installation instructions, a dedicated configuration and script in `apps/mobile`, and a reproducible Expo web server setup. Keep existing Vitest tests separate.
2. Use deterministic API fixtures and browser session setup based on the actual session storage format. Mock external Google and API calls; never use real credentials. Exercise loading, authorized, unauthorized, configured, and unconfigured states without depending on live services.
3. Add accessible, user-facing selectors and stable desktop and mobile viewport settings. Use focused layout and behavior assertions; screenshots are not required.

## Required test cases

- Home and keys: verify approved layout and navigation; cover visible and hidden elements for relevant feature and credential configuration states, including empty and populated states.
- Choose note panel: assert that it contains notes and a Select button only; tapping a note must not itself trigger selection or navigation. Verify selection through the Select button.
- Attachment panel: open “Attach indexed document”; assert that the selection action is a Select button, and verify document attachment works through it. Verify selected chips align with the composer placeholder and entered text using bounding boxes with a small pixel tolerance at both viewports.
- Session refresh: seed a valid session, refresh home, delay session validation, and assert the login surface never flashes while restoration is pending and the authenticated workspace returns. For a missing or rejected session, assert the login surface appears; distinguish authorization failures from temporary network errors in the test expectations.
- Keys: navigate from home to Configure keys and back; verify configured and unconfigured controls and conditional elements without exposing key values.

## UI implementation after authorization

Make the Choose note panel contain notes and a Select button only, with no tap action on notes; keep a Select button as the attachment panel's selection action. Align chips with composer text and preserve attachment functionality and the approved design. Restore and validate the session before choosing the authenticated or login surface; handle unauthorized sessions by showing login, and keep transient service failures distinguishable. Keep the keys page design intact and retain existing conditional behavior.

Update the application state flow diagram in `docs/ARCHITECTURE.md` after runtime behavior changes. Respect existing unrelated work in the affected files.

## Verification

After UI implementation, run the relevant Playwright suite and fix UI failures, rerunning until green or a documented blocker remains. Run the existing frontend tests, lint, and typecheck as applicable, and record commands and results. Do not run local models for verification.
