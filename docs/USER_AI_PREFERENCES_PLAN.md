# User AI Preferences Implementation Plan

> **Status:** In progress — preference persistence, API, model filtering, OCR tier
> plumbing, mobile controls, tests, and architecture updates are implemented.
> Provider usage-balance integration remains follow-up work; existing PDFs can be
> reprocessed only through the existing explicit user re-index action.
>
> **Goal:** Let a signed-in user enable or disable eligible LLM models for their
> own assistant calls and choose an OCR effort from the UI, while persisting both
> settings as one typed, versioned preference object rather than separate database
> rows.

## Plan Navigation Graph

```mermaid
flowchart TD
    A[Scope and decisions] --> B[Preference data contract]
    B --> C[Database migration and domain service]
    C --> D[LLM eligibility and dispatch]
    C --> E[OCR conversion policy]
    D --> F[API contract]
    E --> F
    F --> G[Mobile settings UI]
    G --> H[Tests and verification]
    H --> I[Documentation and rollout]
```

## Quick Line Map

- Scope and decisions — line 40
- Target preference contract — line 90
- Implementation phases — line 133
- File-by-file implementation checklist — line 203
- API and UI behavior — line 232
- Test and verification matrix — line 275
- Risks, rollout, and open decisions — line 293
- State-flow update — line 312
- External sources — line 335

## Scope and Decisions

### Requested capabilities

1. Allow a user to enable or disable the LLM models used for their assistant
   requests.
2. Let the user select OCR effort in the UI for their PDF extraction.
3. Persist these choices together as a database object rather than as a row per
   preference or model.

### Recommended ownership and storage

Use a single `users.ai_preferences` JSON document column (JSONB on deployments
that choose the PostgreSQL-specific type), defaulting to an empty object, with
application-level Pydantic validation and a `schema_version`.
This is the appropriate owner because provider credentials are already personal
(`AiProviderCredential` belongs to `User`) and both requested choices affect the
current user's calls. Do not put API keys, provider responses, document content,
or quota state in this object.

Do **not** create a preference row for each provider/model. A JSON document is a
better fit for a small, bounded, user-owned settings document that is read and
written together. Retain normalized tables for credentials, quota ledgers, audit
records, and any future setting that must be queried or reported across users.

Keep `Workspace.default_create_instruction` in its existing column: it is a
workspace-wide authoring default, not a personal execution preference.

### Credentials must remain separate

Do not store credentials in `users.ai_preferences`. Although encrypted credential
ciphertext could technically be nested inside JSONB, it would weaken the existing
`AiProviderCredential` boundary: one credential per provider, independent
encryption/decryption, replacement and revocation, uniqueness constraints, and
credential-only access paths. Keep that table for secrets; store only model IDs,
OCR tier, non-secret version metadata, and user-interface choices in the JSONB
preference document. The preferences API must never return credential material.

### Safety boundary

The preference is an allowlist intersection, never an authority escalation:

`effective models = server-supported ∩ route-capable ∩ credential-configured ∩ user-enabled`

The server remains the source of truth for supported providers/models, vision
capability, structured-output eligibility, quota, cooldown, and global incident
disables. The UI may display only models the server says are selectable. If the
intersection is empty, return a stable, actionable API error; never silently use
a model the user disabled.

## Target Preference Contract

Use this externally safe representation. Omitted fields preserve defaults, which
makes additions backward compatible.

```json
{
  "schema_version": 1,
  "llm": {
    "enabled_models": {
      "groq": ["openai/gpt-oss-20b"],
      "gemini": ["gemini-2.5-flash"]
    }
  },
  "ocr": {
    "effort": "fast"
  }
}
```

Contract rules:

- `enabled_models` is a map of provider IDs to unique model IDs. Absence means
  “use every server-eligible model for that provider”; an explicit empty list
  means “disable this provider.” The client must submit an explicit map for any
  provider the user has edited.
- The API canonicalizes IDs, removes duplicates, rejects unknown provider/model
  pairs, and rejects a request that leaves no enabled eligible model for a route
  the user is attempting to save for. It does not expose or persist secrets.
- `ocr.tier` is a closed LlamaParse Parse v2 enum: `fast`, `cost_effective`,
  `agentic`, or `agentic_plus`. It replaces the ambiguous product term
  “effort”; map the selected tier in exactly one adapter method.
- If a user has no `ocr.tier` preference, default to `fast`. This preserves the
  current worker behavior and gives existing and newly created users a
  predictable lowest-cost baseline.
- The UI should disclose the current published Parse v2 rate: 1, 3, 10, or 25
  credits/page respectively. It must present this as an estimate because extras,
  cache reuse, plan changes, and other activity using the same key can alter the
  actual bill.
- The effective OCR choice is snapshotted into extraction policy/versioning so a
  changed effort triggers re-extraction rather than mixing derived content from
  different policies.

## Implementation Phases

### 1. Confirm provider and product semantics

- Update the conversion call from its current hard-coded `tier="fast"` to the
  validated Parse v2 `tier` argument. The available values are `fast`,
  `cost_effective`, `agentic`, and `agentic_plus`; do not conflate these Parse
  tiers with the separate Extract product's legacy mode/Max-effort concepts.
- Verify the installed `llama-cloud>=1,<2` client accepts each tier and confirm
  which tiers can return the Markdown output required by the ingestion pipeline.
  Do not enable a tier that cannot satisfy this output contract.
- Decide whether model selections apply to all assistant routes, including
  retrieval/topic/rule helper calls, or only user-facing answer/create/update.
  Recommended: apply them to every personal-key assistant request that goes
  through `BestFitGenerativeAiProvider`; retain separately configured ingestion
  chunk-card models unless product explicitly wants users to control indexing
  cost and quality too.
- Confirm the desired empty-selection experience. Recommended: allow users to
  disable every provider, show “No enabled model with a saved credential,” and
  block new assistant requests with a clear error.

### 2. Add the typed preference domain boundary

- Add Pydantic request, stored, and response models in a focused preferences
  module (for example `services/user_ai_preferences.py`). Include defaulting,
  strict enum/model validation, and a pure function that computes effective
  enabled model IDs from server capability data.
- Add a migration that creates nullable-or-defaulted `users.ai_preferences`
  JSONB, backfills `{}`, and makes the schema explicit in `db/models.py`.
  Prefer `server_default='{}'::jsonb` plus `nullable=False`; use SQLAlchemy's
  PostgreSQL JSONB type rather than a serialized text column.
- Add a small service to read, validate, canonicalize, update, and serialize the
  preference document. Preserve unknown future keys internally only if a
  deliberate forward-compatibility policy is chosen; otherwise reject them
  explicitly to avoid silently ignored settings.
- Add privacy-safe logs for writes and effective-dispatch rejections, including
  `workspace_id` and normalized `actor_email`; log selected provider/model IDs
  and OCR effort only, never keys, prompts, files, or OCR output.

### 3. Enforce model preferences at dispatch

- Refactor `_langchain_assistant_providers` / assistant service construction so
  the request path can obtain the current user's preference and filter the
  already-built, capability-scoped adapters before best-fit ranking.
- Preserve existing provider credential checks, quota reservations, cooldowns,
  route structured-output requirements, vision eligibility, audit behavior, and
  fallback logic. Fallback may use only another user-enabled model.
- Make filtering request-scoped. Do not mutate cached global provider lists or
  settings, because one user's toggle must not affect another user.
- Return a stable `no_enabled_eligible_model` error that tells the UI to direct
  the user to AI settings. Record the provider/model rejection reason in the
  existing safe operational/audit path without raw request content.

### 4. Apply OCR preference in the worker

- Pass the source owner's validated OCR preference from the extraction worker
  into `LlamaParseDocumentConverter`; keep the converter's default compatible
  with existing behavior for users with no preference document.
- Centralize conversion of the product enum to the verified LlamaParse request
  field. Keep `ai_kit` provider-neutral where possible: either pass a neutral
  `OcrOptions` value or isolate LlamaParse-specific mapping in the adapter.
- Include the effective OCR setting in the extractor policy/version or a
  deterministic extraction fingerprint persisted with the extraction. Queue a
  clean re-extraction when a user changes effort, using existing job
  idempotency/revision safeguards. Existing completed documents remain readable
  until replacement extraction succeeds.
- Define change scope before implementation: recommended default is future
  imports plus an explicit “reprocess PDFs” action, rather than automatically
  reprocessing every historical PDF on each toggle.

## File-by-File Implementation Checklist

The first implementation slice should be delivered in this order:

1. `apps/api/src/ai_notes/db/models.py` — add the non-secret `User.ai_preferences`
   JSON document column. Keep `AiProviderCredential` unchanged and continue encrypting
   provider keys there.
2. `apps/api/alembic/versions/20261129_0028_user_ai_preferences.py` — add the
   additive migration with an empty-object default and reversible downgrade.
3. `apps/api/src/ai_notes/services/user_ai_preferences.py` — define the typed
   schema, `fast` default, Parse v2 tier enum, canonicalization, and request-safe
   enabled-model map.
4. `apps/api/src/ai_notes/integrations/generative_ai.py` and
   `apps/api/src/ai_notes/services/assistant.py` — filter the cached provider
   candidates per request, preserving credentials, quotas, fallbacks, and audit.
5. `apps/api/src/ai_notes/api/routes/assistant.py` — expose authenticated read
   and replace endpoints with capability metadata and no secret material.
6. `packages/ai_kit/src/ai_kit/documents.py` and `apps/api/src/ai_notes/worker.py`
   — pass the validated OCR tier to LlamaParse; default missing preferences to
   `fast`.
7. `apps/mobile/src/api/client.ts` and
   `apps/mobile/src/components/WorkspacePanel.tsx` — load/save model toggles and
   OCR tier controls, keeping the server response canonical after each save.
8. `apps/api/tests/`, `packages/ai_kit` tests if present, and
   `apps/mobile/tests/` — cover schema, migration, dispatch filtering, tier
   mapping/defaults, API redaction, and client request paths.
9. `docs/ARCHITECTURE.md` — update the runtime narrative and Mermaid state flow
   only after the implementation and verification pass.

## API and UI Behavior

### API

- Add authenticated `GET /api/v1/assistant/user/ai-preferences` returning the canonical
  preference document plus a server-generated `available_models` capability list
  (provider, model, supported routes, vision flag, and credential status; never
  credentials).
- Add authenticated `PUT /api/v1/assistant/user/ai-preferences` using replace semantics
  for the versioned document, or `PATCH` with a narrowly defined merge contract.
  Recommended: `PUT` of the complete canonical document with an `updated_at` or
  integer version for optimistic concurrency, preventing two open clients from
  overwriting each other silently.
- Maintain the current workspace AI-settings endpoint for the default create
  instruction. Do not overload it with personal execution preferences.
- Add an authenticated usage-summary endpoint only after confirming the
  LlamaCloud real-time usage API contract for a personal key. Return provider
  balance/reset data when available, app-attributed month-to-date pages/credits,
  and estimated remaining pages by tier; never return invoices or credentials.

### Mobile UI

- Add an “AI preferences” section in `WorkspacePanel.tsx`, alongside the
  existing credential and workspace AI settings controls.
- Render provider groups and model toggles from `available_models`; distinguish
  “credential missing,” “unsupported for this route,” and “disabled by you.”
- Provide an OCR-effort selector with short cost/quality helper copy only after
  the provider values are verified. Label it “OCR tier” and show Fast (1),
  Cost-effective (3), Agentic (10), and Agentic Plus (25) credits/page. Disable
  it when no LlamaParse credential is configured, while preserving the user's
  prior value.
- Show two distinct usage cards: “This app this month” (durable internal ledger,
  exact for successful jobs recorded here) and “Estimated pages remaining”
  (provider balance divided by the selected tier's credits/page). State that the
  latter is not a guarantee because the key's organization can use credits
  outside this app, balance may refresh asynchronously, and auto-reload or plan
  policy can change it. If provider balance is unavailable, show only the app
  ledger and the per-tier cost—not a fabricated monthly-page allowance.
- Load preferences with the existing workspace bootstrap, save explicitly, show
  success/error status accessibly, and refresh the canonical server response
  after save. Never optimistically alter the dispatcher without a successful API
  response.

## Test and Verification Matrix

| Area | Coverage |
| --- | --- |
| Preference schema/service | Defaults, canonicalization, invalid/unknown model IDs, duplicate IDs, enum rejection, and forward-version handling. |
| Migration | Upgrade from current schema preserves users and creates `{}`; downgrade follows repository migration policy. |
| API | Authentication, response redaction, validation errors, full update, stale-write conflict, and unchanged workspace settings endpoint. |
| Dispatcher | Enabled models are considered; disabled models never receive calls or fallback attempts; missing credentials/capabilities remain excluded; empty intersection produces the stable error. |
| Worker/OCR | Default `fast` behavior is unchanged, verified effort maps to the documented client request, setting is per source owner, and changed policy creates the expected reprocessing path. |
| Usage summary | Per-job provider usage is reconciled after completion; balance/reset failures degrade to the app ledger; tier estimates use 1/3/10/25 credits per page and never promise a fixed allowance. |
| Mobile client/UI | Typed client request/response tests, provider toggles, OCR selection, loading/error states, and accessible labels. |
| Regression | Existing assistant, worker, credential, quota, audit, migration, and mobile test suites continue to pass. |

Run the focused API and mobile tests with the repository `.venv` / existing npm
environment, then the relevant broader suites. Do not invoke or download a local
Qwen model for verification. Capture commands and outcomes in the implementation
work log or pull request.

## Risks, Rollout, and Open Decisions

- **OCR output compatibility:** Parse v2 provides four tiers, but the implementation
  must verify Markdown-output compatibility for each before enabling it. The
  current code hard-codes `tier="fast"` while requesting Markdown.
- **Confirmed product decisions:** credentials remain in the encrypted
  `AiProviderCredential` table; an absent OCR preference uses the `fast` tier.
- **JSONB querying:** JSONB is correct for bounded personal settings, but move a
  field to a first-class column/table if it later drives fleet-wide analytics,
  authorization, billing, or indexed filtering.
- **Configuration drift:** reject selections removed from the server allowlist
  and return the current canonical preferences so the UI can explain and repair
  them.
- **Cost control:** model opt-in does not bypass quota ledgers or global disables.
  OCR changes should disclose their cost/latency consequences before save.
- **Rollout:** deploy the additive migration first; release API read support with
  defaults; release UI writes; then enable request/worker enforcement behind a
  feature flag with metrics for empty-intersection errors and extraction results.

## State-Flow Update

When implementation completes, update `docs/ARCHITECTURE.md`'s Mermaid state
flow to add this path:

```mermaid
flowchart LR
    U[Signed-in user] --> UI[Mobile AI preferences UI]
    UI --> API[Preferences API]
    API --> P[(User ai_preferences JSONB)]
    P --> D[Request-scoped model eligibility filter]
    D --> L[Best-fit LLM dispatcher]
    P --> W[Extraction worker]
    W --> O[LlamaParse OCR policy]
    L --> A[Quota, audit, and safe operational events]
    O --> A
```

The corresponding preference path is now represented in `docs/ARCHITECTURE.md`.
New PDF jobs snapshot a Parse v2 OCR tier in their app-level extraction-policy
version. Existing PDFs retain their current extraction until the user explicitly
chooses Re-index; provider balance integration remains planned follow-up work.

## External Sources Confirmed 2026-11-29

- [LlamaParse pricing](https://developers.llamaindex.ai/llamaparse/general/pricing/):
  Parse v2 tiers cost 1, 3, 10, and 25 credits per page; cache reuse and other
  options can change an individual job's effective cost.
- [LlamaParse billing and usage](https://developers.llamaindex.ai/llamaparse/general/billing/):
  the provider tracks organization-level monthly credits and reset dates, offers
  real-time usage data, and exposes final job credits through `expand=usage`.
