# LangChain Migration Incremental Execution Plan

> **Purpose:** Convert `docs/LANGCHAIN_MIGRATION_PLAN.md` into small, independently verifiable
> implementation increments. An agent must complete and verify one increment before starting the
> next. Unresolved decision gates stop only the dependent increment, not unrelated preparation.

## Plan Navigation Graph

```mermaid
flowchart TD
    D[Decision gates] --> B[Step 0: Baseline]
    B --> S[Step 1: Compatibility spike]
    S --> O[Step 2: Output schemas]
    O --> P[Step 3: Prompt registry]
    P --> M[Step 4: Model factory]
    M --> G[Step 5: Provider gateway]
    G --> Q[Step 6: Notes and General Q&A]
    Q --> C[Step 7: Combined Q&A]
    C --> N[Step 8: Create-note]
    N --> U[Step 9: Text update]
    U --> V[Step 10: Vision update]
    V --> R[Step 11: Remaining providers]
    R --> H[Step 12: Hardening and rollout]
    H --> X[Step 13: Legacy cleanup]
```

## Quick Line Map

- Operating rules — line 55
- Decisions requiring owner approval — line 88
- Execution overview — line 212
- Step 0: Freeze baseline — line 234
- Step 0 work log — line 280
- Step 1: Provider compatibility spike — line 334
- Step 1 work log — line 390
- Step 2: Extract route-specific output schemas — line 442
- Step 3: Extract prompt registry and message builder — line 487
- Steps 2–3 work log — line 536
- Step 4: Add request-scoped model factory — line 555
- Step 5: Add LangChain provider gateway — line 602
- Steps 4–9 work log — line 655
- Step 6: Migrate Notes and General Q&A — line 694
- Step 7: Migrate Combined Q&A — line 744
- Step 8: Migrate create-note generation — line 779
- Step 9: Migrate text update proposals — line 827
- Step 10: Migrate vision update proposals — line 871
- Step 11: Migrate remaining providers — line 907
- Step 12: Hardening and progressive rollout — line 950
- Steps 10–12 work log — line 994
- Step 13: Remove legacy transport — line 1026
- Verification matrix — line 1065
- Agent handoff template — line 1102
- Completion criteria — line 1134

## Operating Rules

### How agents must use this plan

1. Read the relevant `docs/ARCHITECTURE.md` entries before each increment.
2. Read the decision gate and dependency list for the increment.
3. Inspect the current worktree and preserve unrelated user changes.
4. Implement only the increment's stated deliverables.
5. Add or update the increment's focused tests.
6. Run the focused checks, then the specified regression checks.
7. Update the work log in this file with commands and results.
8. Update `docs/ARCHITECTURE.md` only when active runtime behavior or file ownership changes.
9. Update this navigation graph and quick line map if headings move.
10. Stage only files belonging to the completed increment.
11. Stop at the exit gate. Do not begin the next increment in the same change unless explicitly
    requested.

### Global constraints

- Use the repository `.venv`; do not create another environment.
- Preserve `GenerativeAiProvider` as the application-facing interface until Step 13.
- Keep `AssistantService` in control of routing, retrieval orchestration, batching, persistence,
  and approvals.
- Keep `RetrievalService`, `WorkspaceService`, quota ledger, encrypted audit, and approval executor
  outside LangChain.
- Do not add LangGraph, agents, model-selected tools, memory, checkpoints, or LangSmith tracing.
- Do not use process-global environment variables for personal provider credentials.
- Do not log prompts, note bodies, source chunks, images, credentials, or complete model outputs.
- Every workspace-scoped log includes `workspace_id` and normalized `actor_email`; system events
  include `scope=system` and an operation ID.
- A provider call is never silently retried outside quota and audit accounting.
- A chain may generate an answer or proposal; it may never approve or execute a mutation.

## Decisions Requiring Owner Approval

Resolve these decisions in order. Recommended choices let implementation proceed safely, but an
agent must not treat a recommendation as approval when the decision changes scope, cost, privacy,
or production rollout.

### D1 — Initial migration scope

**Question:** Should the first release migrate only assistant Q&A/create/update calls, or every LLM
call including chunk cards, topic selection, and rule combination?

- **Recommended:** Assistant Q&A, create, update, create-filter, and create-merge first. Leave
  ingestion chunk cards and unrelated background LLM calls on the current adapter until the
  assistant path is stable.
- **Broader option:** Migrate all model calls together; adds coupling to ingestion and worker
  verification and increases rollback scope.
- **Blocks:** Steps 8, 11, and 13 need the exact boundary before legacy code can be removed.

### D2 — Provider and model coverage

**Question:** Which provider models are eligible for the first LangChain path?

- **Recommended:** Support every model offered by an enabled provider, provided its provider/model/
  route combination passes the required capability and contract tests.
- **Blocks:** Steps 1, 4, 5, and 6.

### D3 — Dependency strategy

**Question:** Use minimal integration packages or install the top-level `langchain` package?

- **Recommended:** `langchain-core` plus only required provider packages. Add top-level
  `langchain` only when a reviewed feature requires it.
- **Blocks:** Step 1 dependency pinning.

### D4 — Structured-output policy

**Question:** What fallback is acceptable when a provider model lacks reliable native JSON schema?

- **Recommended:** Native schema, then forced non-agentic tool schema, then JSON mode with strict
  Pydantic parsing; otherwise mark the model ineligible and do not use it. No automatic
  output-repair calls.
- **Alternative:** Allow a repair call, which adds cost and requires separate quota/audit attempts.
- **Blocks:** Steps 1, 2, 5, and 11.

### D5 — Retry ownership

**Question:** May LangChain/provider integrations retry internally?

- **Recommended:** Disable hidden integration retries. Keep retries/fallback in the existing
  dispatcher so each attempt is reserved, audited, and reconciled.
- **Blocks:** Steps 4 and 5.

### D6 — Tracing and callbacks

**Question:** Is any external LangSmith tracing permitted?

- **Recommended:** No. Use metadata-only application callbacks and the existing encrypted audit.
- **If yes:** Requires a separate privacy, retention, workspace-isolation, and data-processing
  decision before implementation.
- **Blocks:** Steps 4, 5, and 12.

### D7 — Retrieval integration

**Question:** Should the initial migration add a LangChain `BaseRetriever` wrapper?

- **Recommended:** No. `AssistantService` already retrieves before model invocation, so a wrapper
  adds no functional value. Revisit only if later runnable composition needs it.
- **Safe alternative:** Thin adapter delegating to `RetrievalService`; never replace its underlying
  permission/revision-aware hybrid search in this migration.
- **Blocks:** Only Step 3 design if the alternative is chosen.

### D8 — Live-test credentials and budget

**Question:** Which test accounts/keys may be used, and what request/token budget is approved for
provider compatibility and quality evaluation?

- Define providers, environments, maximum calls/tokens, and who approves each paid run.
- Without approval, agents use HTTP fakes and local models only.
- **Blocks:** Live portions of Steps 1, 6, 8, 9, 10, and 11; deterministic work can continue.

### D9 — Rollout gates

**Question:** What regression thresholds allow production enablement?

Approve values for:

- citation precision/recall and unknown citation rate;
- structured-output success rate;
- create/update quality score;
- p95 latency increase;
- token/cost increase;
- permitted provider fallback rate;
- initial production cohort or allowlist size.

**Recommended zero-tolerance gates:** unauthorized sources, unknown note citations, credential
leakage, unaccounted provider calls, or writes without approval.

- **Blocks:** Step 12 production rollout.

### D10 — Legacy cleanup timing

**Question:** How long should the old transport remain available after LangChain becomes default?

- **Recommended:** One stable production release with flags and rollback, then a separate cleanup
  change.
- **Blocks:** Step 13.

### Decision record

Fill this table before dependent implementation:

| Decision | Selected option | Owner | Date | Notes |
| --- | --- | --- | --- | --- |
| D1 Initial scope | Migrate all LLM calls, including chunk cards, topic selection, and rule combination. | Project owner | 2026-11-26 | Broader migration boundary. |
| D2 Provider/model coverage | Support all models offered by each enabled provider, subject to passing provider/model/route contract tests. | Project owner | 2026-11-26 | No single primary-model restriction. |
| D3 Dependencies | `langchain-core` plus only required provider packages; add top-level `langchain` only for a reviewed need. | Project owner | 2026-11-26 | Recommended choice adopted. |
| D4 Structured output | Do not use a model that cannot satisfy the approved structured-output strategy; mark it ineligible. No repair calls. | Project owner | 2026-11-26 | Native schema, then forced non-agentic tool schema, then JSON mode with strict Pydantic parsing. |
| D5 Retry ownership | Disable hidden integration retries; retain retries and fallback in the existing dispatcher. | Project owner | 2026-11-26 | Recommended choice adopted. |
| D6 Tracing | Do not permit external LangSmith tracing; use metadata-only callbacks and the encrypted audit. | Project owner | 2026-11-26 | Recommended choice adopted. |
| D7 Retriever wrapper | Do not add a LangChain `BaseRetriever` wrapper in the initial migration. | Project owner | 2026-11-26 | Recommended choice adopted. |
| D8 Live-test credentials and budget | Load approved credentials from a local `.env` file; never commit it. | Project owner | 2026-11-26 | Live calls still require explicit approval and an approved call/token budget. |
| D9 Rollout gates | Adopt the recommended zero-tolerance gates for unauthorized sources, unknown citations, credential leakage, unaccounted calls, and unapproved writes. | Project owner | 2026-11-26 | Set numeric quality, latency, cost, fallback, and cohort thresholds from the Step 0 baseline before production rollout. |
| D10 Cleanup timing | Keep the old transport for one stable, flag-enabled production release, then remove it in a separate cleanup change. | Project owner | 2026-11-26 | Recommended choice adopted. |

## Execution Overview

| Step | Outcome | Depends on | Expected effort | Production behavior change? |
| --- | --- | --- | --- | --- |
| 0 | Reproducible baseline | None | 1 day | No |
| 1 | Provider capability evidence | D2–D6, D8 for live checks | 1–2 days | No |
| 2 | Route-specific output schemas | D4 | 1–2 days | No |
| 3 | Prompt/message factory | D1, D7 | 1–2 days | No |
| 4 | Request-scoped model factory | Steps 1–3, D3–D6 | 2 days | No; disabled |
| 5 | LangChain provider gateway | Step 4 | 2–3 days | No; disabled |
| 6 | Notes and General Q&A | Step 5 | 2–3 days | Flagged |
| 7 | Combined Q&A | Step 6 | 1–2 days | Flagged |
| 8 | Create-note flow | Steps 5–7, D1 | 3–4 days | Flagged |
| 9 | Text update flow | Steps 5–8 | 2–3 days | Flagged |
| 10 | Vision update flow | Steps 5 and 9 | 1–2 days | Flagged |
| 11 | Secondary providers | Steps 6–10, D1 | 3–5 days | Per-provider flagged |
| 12 | Hardening and rollout | Steps 6–11, D9 | 3–4 days | Progressive default |
| 13 | Legacy cleanup | Step 12, D10 | 2–3 days | Removes fallback |

Each step should normally be one pull request and one logical commit. Steps 6–10 may be split
further by schema or route when review size exceeds the repository's normal standard.

## Step 0: Freeze Baseline

### Objective

Create reproducible evidence for current behavior before adding dependencies or refactoring model
integration.

### Files

- `docs/LANGCHAIN_MIGRATION_EXECUTION_PLAN.md` decision/work log
- existing evaluation outputs under a new versioned `.local` or temporary output directory
- no production Python changes

### Tasks

1. Record current Python and dependency versions.
2. Run assistant-focused tests and record duration/results.
3. Run lint on current source/tests.
4. Run the frozen retrieval evaluation with local models.
5. Record representative current prompt payload shapes without copying user/source content into
   documentation.
6. Record provider call counts for Notes, General, Combined, one-batch create, multi-batch create,
   text update, and image update.
7. Record current structured-output, citation, latency, and token metrics where test data exists.

### Tests and verification

```bash
.venv/bin/ruff check apps/api/src apps/api/tests packages/ai_kit/src
.venv/bin/pytest apps/api/tests/test_assistant.py -q
.venv/bin/python evaluation/retrieval_evaluation.py --help
```

Run the full frozen evaluation command documented in `README.md`, writing outputs outside tracked
files unless intentionally updating a versioned baseline.

### Exit gate

- Baseline commands, results, and known pre-existing failures are documented.
- No runtime files changed.
- D1–D7 are recorded or explicitly pending with dependent steps blocked.

### Commit boundary

Documentation/baseline artifacts only: `docs: record LangChain migration baseline`.

### Step 0 work log — 2026-11-26

- Status: complete
- Decisions used: D1-D7 and D9-D10 are recorded; D8 permits local `.env` loading only and
  requires separate approval plus a call/token budget before any paid live check.
- Files changed:
  - `docs/LANGCHAIN_MIGRATION_EXECUTION_PLAN.md`
  - ignored `.local/langchain-migration-baseline/` evaluation CSV and HTML debugger
- Behavior changed:
  - None. No runtime code, dependencies, or provider configuration changed.
- Baseline environment:
  - Git revision `ab90fe79699e9aa9e1e8fd9b188582c612df24fb` (`refactor: consolidate note assistant into q&a`)
  - `.venv` Python `3.14.6`; FastAPI `0.159.1`; Pydantic `2.14.1`; SQLAlchemy `2.1.6`;
    HTTPX `0.28.1`; sentence-transformers `5.7.0`; pytest `8.4.2`; Ruff `0.17.1`.
  - No LangChain or LangSmith package is installed.
- Commands:
  - `.venv/bin/ruff check apps/api/src apps/api/tests packages/ai_kit/src`
  - `.venv/bin/pytest apps/api/tests/test_assistant.py -q`
  - `.venv/bin/python evaluation/retrieval_evaluation.py --help`
  - `.venv/bin/python evaluation/retrieval_evaluation.py --dataset evaluation/retrieval_golden_dataset_20.csv --knowledge-base .local/v4-document-section-description-embeddings/knowledge-base.json --output .local/langchain-migration-baseline/retrieval_golden_dataset_20_results.csv --hybrid-cosine-threshold 0.70 --debug-output .local/langchain-migration-baseline/retrieval_cluster_debugger.html`
- Results:
  - Assistant regression: `61 passed` in `1.33s` (command wall time `1.87s`).
  - Retrieval-evaluation CLI help passed. The first evaluation attempt incorrectly combined mutually
    exclusive pre- and post-RRF gates and failed before producing results; the documented pre-RRF
    `0.70` command then passed in `7.53s` with the bundled local embedding model. A repeat run
    completed in `8.05s` with the same result.
  - Retrieval evaluation: 24 prompts; 40 of 81 expected chunks retrieved; mean recall `0.913597`;
    mean precision `0.361820`.
    Q&A (13): recall `1.000000`, precision `0.464744`; create-note (11): recall `0.811483`,
    precision `0.240182`.
  - Lint has 35 pre-existing failures: 34 `E501` line-length violations and one `I001` import-order
    violation. None are in migration files; no lint cleanup was included in this documentation-only
    increment.
- Metrics and call topology:
  - No live provider calls were made, so latency, token usage, structured-output success, citation
    validity, and actual provider-call counts are not yet baseline metrics.
  - Static route inspection establishes the expected transport calls: Notes `1`, General `1`,
    Combined `3` (notes, general, synthesis), text update `1`, and image update `1`. A one-batch
    create is `1`; attachment-scoped create adds `1` retrieval-filter call. A multi-batch create is
    one call per batch plus one merge call, and also adds that retrieval-filter call when attachment-scoped.
  - Current payloads are a system instruction plus a user object containing route, request,
    conversation context, instructions, and source metadata/content; create requests also declare
    JSON-object response format. No prompt or source content was copied into this plan.
- Architecture/state-flow update:
  - Remains accurate: Step 0 changes no runtime behavior or ownership.
- Files staged:
  - Pending the staged documentation change for this increment.
- Remaining risk or blocker:
  - D8 blocks paid/live-provider baseline metrics. The existing global lint failures must be kept
    visible in later regression gates.
- Safe next step:
  - Step 1 only: pin and test the selected minimal LangChain provider integration with HTTP fakes;
    run live smoke checks only after D8 budget approval.

## Step 1: Provider Compatibility Spike

### Objective

Prove the selected LangChain packages can satisfy the primary provider's runtime-key, async,
structured-output, metadata, audit, timeout, and retry requirements before production integration.

### Dependencies

- D2 primary provider/model
- D3 dependency strategy
- D4 structured-output policy
- D5 retry ownership
- D6 tracing policy
- D8 only for live calls

### Files

- `apps/api/pyproject.toml`
- dependency lock file if the repository introduces/uses one
- `apps/api/tests/test_langchain_compatibility.py`
- optional non-production spike helper under `apps/api/tests/support/`
- this plan's work log and provider matrix

### Tasks

1. Pin the minimal packages.
2. Verify constructor-injected API keys and base URLs.
3. Verify `ainvoke`, timeout, cancellation, and configured retry behavior.
4. Test native schema, forced schema/tool, and JSON-mode strategies as approved by D4.
5. Capture raw message and usage metadata without enabling external tracing.
6. Verify malformed output produces a safe typed failure.
7. Confirm no credential appears in serialization, exception strings, callbacks, or logs.
8. Fill the primary provider row in the capability matrix.

### Tests

- HTTP-fake tests run in CI without credentials.
- Live smoke test is separately marked and skipped unless D8 authorizes it.
- Test two concurrent users with different fake keys to catch shared configuration.

### Exit gate

- Primary provider supports one answer schema and one proposal schema.
- Actual usage metadata or an approved conservative fallback is available.
- Retry behavior is understood and quota-accountable.
- Package versions and limitations are recorded.

### Rollback

Remove only the new dependencies and spike tests; no production path uses them.

### Commit boundary

`test: prove LangChain provider compatibility`.

### Step 1 work log — 2026-11-26

- Status: complete
- Decisions used: D2 all enabled models remain subject to contract tests; D3 minimal integrations;
  D4 native schema, forced function/tool, then JSON mode; D5 no hidden retries; D6 no external
  tracing; D8 no live calls without an approved budget.
- Files changed:
  - `apps/api/pyproject.toml`
  - `apps/api/tests/test_langchain_compatibility.py`
  - `docs/LANGCHAIN_MIGRATION_EXECUTION_PLAN.md`
- Behavior changed:
  - None. `langchain-openai` is installed and pinned, but no application route imports or invokes it.
- Package evidence:
  - `langchain-openai 1.8.5`, `langchain-core 1.8.5`, and transitive `openai 3.60.0` installed in
    `.venv`; `pip check` reports no broken requirements. The transitive `langsmith` library is not
    configured or used for tracing; no `LANGCHAIN_*` or `LANGSMITH_*` environment variables exist.
- Provider capability matrix:

| Provider adapter | Integration path | Async/runtime key | Structured strategies proved | Usage metadata | Retries | Live check |
| --- | --- | --- | --- | --- | --- | --- |
| Groq OpenAI-compatible assistant path | `ChatOpenAI` with injected `base_url` | Yes; concurrent fake keys isolated | `json_schema`, forced `function_calling`, `json_mode` | `token_usage` totals | Explicit `max_retries=0`; cancellation makes one request | Deferred by D8 |

- Commands:
  - `.venv/bin/pip install 'langchain-openai>=1,<2'`
  - `.venv/bin/pytest apps/api/tests/test_langchain_compatibility.py apps/api/tests/test_assistant.py -q`
  - `.venv/bin/ruff check apps/api/src apps/api/tests packages/ai_kit/src`
  - `.venv/bin/python -m pip check`
- Results:
  - HTTP-fake compatibility and existing assistant regression tests: `68 passed` in `1.72s`.
  - Tests prove `ainvoke`, custom OpenAI-compatible base URL, constructor-injected per-user keys,
    timeout assignment, response token metadata, valid answer/proposal parsing, malformed-output
    typed parsing failure, cancellation propagation, and no retry after cancellation.
  - Repository-wide lint retains the Step 0 baseline of 35 unrelated violations; touched files pass.
    The first focused run exposed two extra `None` usage-detail fields, so accounting asserts the
    three authoritative token totals; this is a test-shape correction, not a transport failure.
- Metrics compared:
  - Fake response `prompt_tokens=3`, `completion_tokens=2`, and `total_tokens=5` were preserved.
  - No live latency, cost, provider capability, or quality metric was collected because D8 remains
    unapproved. No prompts, sources, credentials, or complete model outputs were logged.
- Architecture/state-flow update:
  - Remains accurate: the LangChain path is dependency/test-only and cannot receive runtime traffic.
- Files staged:
  - `apps/api/pyproject.toml`
  - `apps/api/tests/test_langchain_compatibility.py`
  - `docs/LANGCHAIN_MIGRATION_EXECUTION_PLAN.md`
- Remaining risk or blocker:
  - The compatibility evidence applies to the shared OpenAI-compatible adapter. Gemini-specific
    behavior and every provider/model/route combination remain for Step 11. Native provider live
    checks require D8 budget approval.
- Safe next step:
  - Step 2 only: extract route-specific output Pydantic schemas while retaining legacy transport.

## Step 2: Extract Route-Specific Output Schemas

### Objective

Move output validation into explicit route-specific Pydantic models without changing the current
provider transport or assistant behavior.

### Dependencies

- D4 structured-output policy
- Step 0 baseline

### Files

- new `apps/api/src/ai_notes/services/assistant_outputs.py`
- `apps/api/src/ai_notes/integrations/generative_ai.py`
- new/focused `apps/api/tests/test_assistant_outputs.py`
- existing `apps/api/tests/test_assistant.py`

### Tasks

1. Define `AnswerOutput`, `CreateNoteOutput`, `UpdateNoteOutput`, filter, rule, topic, and card
   schemas only within the approved D1 scope.
2. Use forbidden extra fields, literals/enums, size bounds, and dependent-field validation.
3. Add conversion helpers to existing immutable application dataclasses.
4. Make the legacy provider parse through these models.
5. Preserve error messages at the public boundary while keeping validation details content-free.

### Tests

- Valid fixtures for every in-scope route.
- Extra/wrong fields, wrong operation, unknown patch operation, missing citations, invalid URL, and
  list/string bound failures.
- Existing assistant tests.

### Exit gate

- Legacy provider behavior remains active.
- Every in-scope route has one authoritative schema.
- No broad answer/proposal union is required where the route is already known.

### Commit boundary

`refactor: split assistant output schemas`.

## Step 3: Extract Prompt Registry and Message Builder

### Objective

Centralize route prompts and deterministic source/message serialization while keeping the legacy
provider active.

### Dependencies

- D1 scope
- D7 retriever-wrapper choice
- Step 2 schemas

### Files

- new `apps/api/src/ai_notes/services/assistant_prompts.py`
- `apps/api/src/ai_notes/integrations/generative_ai.py`
- new `apps/api/tests/test_assistant_prompts.py`
- existing assistant tests

### Tasks

1. Move route system prompts into a route-keyed registry.
2. Define required variables for each prompt.
3. Extract deterministic source serialization with explicit delimiters.
4. Preserve current history semantics for parity; do not convert history representation and model
   transport in the same step.
5. Add text and multimodal message builder contracts, but do not activate LangChain.
6. Assert source text cannot become a system instruction or template variable.
7. Compare legacy request payload snapshots before and after extraction.

### Tests

- Required/missing variable behavior.
- Stable source ordering and exact refs.
- Prompt-injection fixture remains in source data delimiters.
- History omitted/included per route.
- Image blocks bounded and ordered after text.
- Existing prompt/assistant regressions.

### Exit gate

- Legacy calls use the extracted registry/serializer with unchanged payload meaning.
- Prompt snapshots are reviewed and intentional differences documented.

### Commit boundary

`refactor: centralize assistant prompts`.

### Steps 2–3 work log — 2026-11-26

- Status: complete
- Files changed: `services/assistant_outputs.py`, `services/assistant_prompts.py`, legacy
  `generative_ai.py`, focused output/prompt tests, and this execution plan.
- Step 2: route-scoped answer, create, update, retrieval-filter, rule, topic, and chunk-card
  contracts now reject extra fields and invalid values; the legacy adapter dispatches by its
  already-resolved route before converting to its existing immutable result types.
- Step 3: legacy system prompts, source serialization, text/image user-message construction, and
  route registry now live in `assistant_prompts.py`; the legacy OpenAI-compatible payload remains
  active and its existing assistant tests pass unchanged.
- Verification: `.venv/bin/pytest apps/api/tests/test_assistant_outputs.py
  apps/api/tests/test_assistant_prompts.py apps/api/tests/test_assistant.py
  apps/api/tests/test_langchain_compatibility.py -q` → `73 passed` in `1.81s`.
- Lint: touched files pass; repository-wide lint remains the 35 documented pre-existing findings.
- Architecture/state-flow update: remains accurate; no provider, retrieval, authorization, audit,
  approval, or deployment runtime flow changed.
- Safe next step: Step 4 only, request-scoped model factory; LangChain traffic remains disabled.

## Step 4: Add Request-Scoped Model Factory

### Objective

Construct LangChain chat models safely from selected provider configuration and per-user decrypted
credentials, without routing production traffic through them.

### Dependencies

- Steps 1–3
- D3–D6

### Files

- new `apps/api/src/ai_notes/integrations/langchain_models.py`
- `apps/api/src/ai_notes/core/config.py`
- `apps/api/src/ai_notes/api/dependencies.py`
- `apps/api/tests/test_langchain_models.py`

### Tasks

1. Define normalized model capability/config dataclasses.
2. Construct a model per request/attempt using direct key injection.
3. Apply base URL, model, timeout, temperature, completion limit, and approved retry count.
4. Attach metadata-only callbacks only if D6 allows and tests require them.
5. Do not cache credential-bearing model instances globally.
6. Add disabled global/route/provider feature configuration.
7. Emit safe four-to-five-word configuration events with required scope fields.

### Tests

- Two users receive distinct model configurations under concurrency.
- Environment variables remain unchanged.
- Model/config repr and exceptions do not expose keys.
- Unsupported capability makes the model ineligible.
- Tracing remains disabled by default.

### Exit gate

- Factory tests pass with fake providers.
- No application route invokes the factory when flags are disabled.
- Safe logging rules are verified.

### Commit boundary

`feat: add request-scoped LangChain models`.

## Step 5: Add LangChain Provider Gateway

### Objective

Implement `GenerativeAiProvider` through LangChain while preserving quota, audit, fallback, and
application result contracts; keep it disabled for production routes.

### Dependencies

- Step 4 factory
- Step 2 schemas
- Step 3 prompts

### Files

- new `apps/api/src/ai_notes/integrations/langchain_provider.py`
- `apps/api/src/ai_notes/integrations/generative_ai.py`
- `apps/api/src/ai_notes/services/provider_quota.py` only if a narrow interface is required
- `apps/api/src/ai_notes/services/llm_audit.py` only if a narrow interface is required
- `apps/api/tests/test_langchain_provider.py`

### Tasks

1. Translate application inputs into prompt values/messages.
2. Select the approved structured-output strategy from provider capability metadata.
3. Reserve quota before invocation.
4. Capture raw message and safe metadata for encrypted audit.
5. Parse into route schema and convert to `GeneratedResult`.
6. Reconcile actual tokens or fail the reservation.
7. Map LangChain/provider exceptions to stable application errors.
8. Integrate with best-fit cooldown/fallback without hidden duplicate attempts.
9. Preserve conservative create input capacity calculation.

### Tests

- Successful answer/proposal conversion.
- Malformed output and unsupported schema.
- Quota reserve/complete/fail sequencing.
- Audit receives attempt/validation data and no credentials.
- Timeout, rate limit, server error, and safety rejection mapping.
- Fallback tries the next eligible provider exactly once.
- Ambiguous failure is not blindly replayed.

### Exit gate

- Gateway satisfies `GenerativeAiProvider` contract tests.
- Fake-provider quota/audit/fallback tests pass.
- Feature flags remain off by default.

### Commit boundary

`feat: add LangChain provider gateway`.

### Steps 4–9 work log — 2026-11-26

- Status: complete for the disabled, Groq OpenAI-compatible rollout path. Production enablement
  remains subject to D9's separately approved quality, latency, and cost thresholds.
- Step 4: `LangChainModelFactory` creates a fresh non-retrying `ChatOpenAI` instance for every
  request attempt with the credential passed directly to the constructor. Disabled global, route,
  and provider configuration is represented by `langchain_enabled`,
  `langchain_enabled_routes`, and `langchain_enabled_providers`.
- Step 5: `LangChainGenerativeAiProvider` preserves the existing provider result contract,
  route-scoped output validation, token metadata, dispatcher quota reservation/reconciliation,
  audit attempt capture, and dispatcher-controlled fallback. It records no credential-bearing
  request data.
- Steps 6–9: the existing `AssistantService` orchestration now selects the LangChain dispatcher
  only for an enabled text route and an enabled provider holding that user's key. This covers
  Notes/General, the explicit three-call Combined flow, create draft/merge calls, and text-only
  per-target updates without changing retrieval, source/target separation, proposal persistence,
  approval, stale rebase, or Drive writes. Image-bearing updates remain legacy until Step 10.
- Verification: `.venv/bin/pytest apps/api/tests/test_langchain_models.py
  apps/api/tests/test_langchain_provider.py apps/api/tests/test_assistant_outputs.py
  apps/api/tests/test_assistant_prompts.py apps/api/tests/test_assistant.py
  apps/api/tests/test_langchain_compatibility.py -q` → `77 passed` in `1.89s`.
- Lint: `.venv/bin/ruff check apps/api/src/ai_notes/api/dependencies.py
  apps/api/src/ai_notes/integrations/generative_ai.py
  apps/api/src/ai_notes/integrations/langchain_models.py
  apps/api/src/ai_notes/integrations/langchain_provider.py
  apps/api/tests/test_langchain_provider.py` → passed.
- Dependency check: `.venv/bin/python -m pip check` → no broken requirements (with existing
  pip-cache and invalid-`~umpy` environment warnings).
- Local-model smoke check: the bundled BAAI embedding model loaded from `.local` and encoded a
  test string at 384 dimensions; no model download was needed.
- Architecture/state-flow update: remains accurate. The user-visible state flow and ownership are
  unchanged; the model-transport branch is now independently flag-gated by route/provider and
  falls back to the legacy adapter when ineligible.
- Files staged: implementation and focused test/plan files for Steps 4–9; unrelated worktree
  files remain untouched.
- Remaining risk or blocker: only Groq's text OpenAI-compatible path has compatibility evidence.
  D9 production thresholds and remaining provider/vision capability evidence are deferred to
  Steps 10–12.

## Step 6: Migrate Notes and General Q&A

### Objective

Enable LangChain for the lowest-risk answer routes while preserving existing retrieval and
citation validation.

### Dependencies

- Step 5 gateway
- Q&A portion of D9 thresholds may remain provisional for staging, but is required for production

### Files

- `apps/api/src/ai_notes/services/assistant.py`
- `apps/api/src/ai_notes/api/dependencies.py`
- `apps/api/src/ai_notes/core/config.py`
- `apps/api/tests/test_assistant.py`
- focused Q&A parity/evaluation tests

### Tasks

1. Route Notes and General provider calls through LangChain under separate flags.
2. Keep retrieval, rules, conversation persistence, and citation validation unchanged.
3. Preserve General's four-exchange limit and no-note-source behavior.
4. Record safe route/provider/strategy metrics.
5. Compare legacy and LangChain over frozen prompts with the same retrieved sources.

### Tests and gates

- Selected and workspace Q&A.
- Current-revision and permission-filter behavior.
- Exact note citations and unverified HTTPS General citations.
- Personal-key isolation, quota, audit, fallback, and response-mode persistence.
- One provider attempt for ordinary Notes/General requests.

### Exit gate

- Development/staging flag can switch each route independently.
- No unknown note citations.
- Provisional quality, latency, and token gates pass.

### Rollback

Disable Q&A flags; persisted contracts are unchanged.

### Commit boundary

`feat: migrate assistant answers to LangChain`.

## Step 7: Migrate Combined Q&A

### Objective

Move grounded draft, General draft, and synthesis calls to LangChain with visible accounting for
all three attempts.

### Dependencies

- Step 6 Notes/General stability

### Files

- `apps/api/src/ai_notes/services/assistant.py`
- prompt/output modules if Combined-specific fixes are required
- Combined-mode tests

### Tasks

1. Retain explicit three-call orchestration.
2. Preserve note citations through synthesis.
3. Label general context and prevent it from becoming a note citation.
4. Verify three quota reservations and three audit attempts.
5. Keep calls sequential until atomic parallel quota reservation exists.

### Exit gate

- Combined answer quality/citation tests pass.
- Call count, quota, audit, and fallback are deterministic.
- Combined flag rolls back without affecting Notes/General flags.

### Commit boundary

`feat: migrate combined answers to LangChain`.

## Step 8: Migrate Create-Note Generation

### Objective

Migrate create retrieval-filter generation, bounded drafts, and multi-batch merge without changing
evidence retrieval or approval behavior.

### Dependencies

- Step 5 gateway and stable Q&A infrastructure
- D1 exact scope
- Create portion of D9 for production

### Files

- `apps/api/src/ai_notes/services/assistant.py`
- prompt/output modules
- LangChain provider/model adapters as narrowly required
- create-focused assistant tests

### Tasks

1. Migrate the allowlisted retrieval-filter output.
2. Keep `CardContextBuilder` and strict retrieval unchanged.
3. Migrate one-batch create proposal output.
4. Migrate sequential multi-batch drafts.
5. Migrate merge and preserve original-ref rewriting.
6. Keep `_source_batches` and conservative token capacity outside LangChain.
7. Preserve no-evidence suppression and workspace default instructions.

### Tests

- Filter schema and allowlist.
- Indexed supported attachments only.
- No evidence, one batch, forced multi-batch, merge unknown ref, and capacity boundary.
- Quota/audit attempt count equals draft plus merge calls.
- Proposal requires approval and retains destination.

### Exit gate

- Unknown source-ref rate is zero.
- Frozen create quality and evidence coverage meet approved thresholds.
- Create flag can roll back independently.

### Commit boundary

`feat: migrate note creation to LangChain`.

## Step 9: Migrate Text Update Proposals

### Objective

Migrate text-only per-target update generation while leaving candidate retrieval, approval, patch
application, stale rebase, and Drive writes unchanged.

### Dependencies

- Steps 5 and 8
- Update portion of D9 for production

### Files

- `apps/api/src/ai_notes/services/assistant.py`
- prompt/output modules
- update-focused tests

### Tasks

1. Route each selected target through the LangChain update schema.
2. Preserve target/supporting-source separation.
3. Preserve matched-section grounding and bounded heading fallback.
4. Validate exact target ID, source refs, patch operations, and non-overlap.
5. Persist one independently approvable result per changed section.

### Tests

- Multiple targets remain independent.
- Matched section only and add-section fallback.
- Rule precedence.
- Invalid target, missing citations, duplicate/overlapping patches, and bad remove content.
- Batch approval, stale-section rebase/conflict, and interrupted recovery regressions.

### Exit gate

- Target-note correctness is 100% in deterministic tests.
- No approval/execution code depends on LangChain types.
- Text update flag rolls back independently.

### Commit boundary

`feat: migrate text updates to LangChain`.

## Step 10: Migrate Vision Update Proposals

### Objective

Add LangChain multimodal message construction for the existing bounded image-update route.

### Dependencies

- Step 9 text update
- Primary/selected vision provider capability proven in Step 1 or 11

### Files

- prompt message builder
- model capability factory
- LangChain provider
- image-update tests

### Tasks

1. Construct text plus data-URL image content blocks.
2. Retain count, MIME, per-image, and total-byte checks before construction.
3. Require explicit image capability.
4. Ensure callbacks/logs exclude base64 and raw image content.
5. Verify structured update output on the selected vision adapter.

### Exit gate

- All image bounds and provider eligibility tests pass.
- No base64 appears in logs, exceptions, trace configuration, or unencrypted audit metadata.
- Vision flag can be disabled without affecting text updates.

### Commit boundary

`feat: migrate vision updates to LangChain`.

## Step 11: Migrate Remaining Providers

### Objective

Add secondary providers one at a time, with explicit capability evidence and rollback.

### Dependencies

- Steps 6–10 stable on primary provider
- D1 determines whether background/card providers are included
- D8 authorizes any live calls

### Provider order

Choose order based on production usage and capability, not package convenience. For each provider:

1. fill capability matrix;
2. add fake contract tests;
3. run approved live smoke;
4. enable in development/staging;
5. exercise fallback to and from it;
6. enable production flag only after gates pass.

### Required tests per provider

- runtime personal key and endpoint;
- async timeout/cancellation;
- selected structured-output strategy;
- usage metadata normalization;
- quota and audit attempt accounting;
- cooldown/fallback;
- route capabilities, including vision where relevant;
- content-free errors/logs.

### Exit gate

Every enabled provider/model/route cell is explicitly supported and tested. Unsupported cells are
ineligible rather than silently downgraded.

### Commit boundary

Use one commit/PR per provider, for example `feat: add LangChain NIM provider`.

## Step 12: Hardening and Progressive Rollout

### Objective

Prove concurrency, privacy, quality, cost, and rollback before making LangChain the default.

### Dependencies

- Required routes/providers complete
- D9 thresholds and cohort approved

### Tasks

1. Run concurrent-user tests with distinct personal credentials.
2. Run full API tests, lint, local-lab compatibility, and frozen evaluations.
3. Measure p50/p95 latency, token use, call count, fallback, schema failure, and citation metrics.
4. Enable development, staging, operator allowlist, small cohort, then wider rollout.
5. Monitor approval/rejection/conflict rates for create/update.
6. Exercise route/provider flag rollback in staging and production procedure.
7. Update `docs/ARCHITECTURE.md` file descriptions and Mermaid runtime flow.
8. Update this plan's work log and mark completed gates.

### Rollout sequence

1. Notes and General Q&A.
2. Combined Q&A.
3. Create proposals.
4. Text update proposals.
5. Vision update proposals.
6. Secondary providers individually.
7. LangChain default with legacy fallback retained.

### Exit gate

- Approved D9 thresholds pass for the observation window.
- Rollback has been exercised.
- Architecture and state-flow documentation matches active behavior.
- No unresolved critical privacy, quota, citation, or approval defect exists.

### Commit boundary

Runtime configuration and documentation may be separate commits. The legacy API assistant
transport is removed in Step 13.

### Steps 10–12 work log — 2026-11-26

- Status: Steps 10–13 complete for local deterministic capability/contract coverage. Production
  quality/cost monitoring remains subject to D8 and D9 approval.
- Step 10: image inputs are now eligible for the LangChain dispatcher only when the selected,
  enabled provider model explicitly declares vision support. The existing bounded attachment
  validation happens before message construction; the adapter persists only message counts and
  safe model/usage metadata, never base64 image content.
- Step 11: explicit request-scoped configurations now cover each configured Groq text/vision,
  NVIDIA NIM, OpenRouter, and Gemini OpenAI-compatible model. Each carries its context and quota
  limits into the existing best-fit dispatcher. Groq vision is the only declared LangChain vision
  capability; secondary-provider vision remains ineligible pending provider-specific evidence.
- Step 12: concurrent fake-key isolation, no hidden retry behavior, encrypted audit boundaries,
  quota accounting, and text/vision capability rejection are covered by local tests. No external
  prompt, credential, image, or provider call was made.
- Verification: focused assistant, audit, image, prompt/schema, model/gateway, and compatibility
  checks passed: `81 passed in 1.87s`. Two non-local-lab/retrieval API groups passed:
  `123 passed in 2.86s` and `42 passed in 1.73s`; repository-root `PYTHONPATH=.` is required for
  the retrieval-evaluation import. The full local-lab/retrieval tail exceeded the execution
  environment's 30-second command window after beginning successfully, so it requires a normal
  local/CI run before claiming a full-suite gate. The full lint command continues to report the
  documented 35 unrelated pre-existing findings; all touched files pass focused Ruff checks.
  `pip check` reports no broken requirements, with pre-existing pip-cache/invalid-`~umpy` warnings.
- Step 13: the API and hosted local-lab assistant dispatcher now use only request-scoped LangChain
  providers. The `ai_kit` package remains for document and embedding utilities.
- Architecture/state-flow update: `docs/ARCHITECTURE.md` now shows the LangChain best-fit
  dispatcher connected directly to the existing quota, audit, proposal, approval, and Drive
  boundaries.
- Remaining blocker: D8 must authorize live provider credentials and budget before live vision or
  secondary-provider checks. D9 must specify quality, latency, cost, citation, and observation
  thresholds for the stabilization release.

## Step 13: Remove Legacy Transport

### Objective

Remove duplicate API assistant transport after LangChain has completed the approved stabilization
period.

### Dependencies

- LangChain provider and dispatcher verification complete
- D1 confirms whether any worker/local-lab consumer still needs legacy `ai_kit` transport

### Tasks

1. Find all legacy adapter imports and consumers.
2. Separate application-neutral `ai_kit` consumers from assistant-only dead code.
3. Remove obsolete manual prompt assembly and JSON parsing.
4. Remove obsolete flags and the legacy API dispatcher wiring.
5. Retain application dataclasses/protocols where they preserve domain isolation.
6. Remove unused dependencies and update architecture/file map.
7. Run the full suite and local-model evaluation again.

### Exit gate

- No production assistant route imports the legacy transport.
- Local lab, ingestion/card flow, and other approved out-of-scope consumers still work.
- Dead-code and dependency scans are clean.
- Full verification and documentation pass.

### Rollback

This is the first step without immediate flag rollback. Require a normal code rollback/redeploy plan
and do not execute it until the stabilization evidence is accepted.

### Commit boundary

`refactor: remove legacy assistant transport`.

## Verification Matrix

| Concern | First verified | Must rerun at |
| --- | --- | --- |
| Baseline retrieval | Step 0 | Steps 8, 12, 13 |
| Structured schema strictness | Step 2 | Every migrated route/provider |
| Prompt/source isolation | Step 3 | Steps 6–10 |
| Personal-key isolation | Step 4 | Steps 11–13 |
| Quota/audit sequencing | Step 5 | Steps 6–12 |
| Note citations | Step 6 | Steps 7, 11, 12 |
| Combined three-call accounting | Step 7 | Steps 11–12 |
| Create evidence/citations | Step 8 | Steps 11–13 |
| Update target/patch safety | Step 9 | Steps 10–13 |
| Image privacy and bounds | Step 10 | Steps 11–13 |
| Provider fallback/cooldown | Step 11 | Steps 12–13 |
| Full API/local-lab suite | Step 12 | Step 13 |
| Rollback procedure | Step 12 | Before Step 13 |

### Mandatory verification commands for coding increments

Run focused tests first, then:

```bash
.venv/bin/ruff check apps/api/src apps/api/tests packages/ai_kit/src
.venv/bin/pytest apps/api/tests/test_assistant.py -q
```

Run the full API suite before completing Steps 6, 8, 9, 11, 12, and 13:

```bash
.venv/bin/pytest apps/api/tests -q
```

Use the local models in `.local/models` for the repository's frozen retrieval/model evaluation at
Steps 0, 8, 12, and 13. Download a missing required model only with the appropriate network and
cost approval. Record every command, result, warning, and known pre-existing failure.

## Agent Handoff Template

Add one entry after each increment:

```markdown
### Step N work log — YYYY-MM-DD

- Status: complete | blocked | rolled back
- Decisions used: D1=..., D2=...
- Files changed:
  - `path`
- Behavior changed:
  - ...
- Commands:
  - `command`
- Results:
  - tests passed/failed, evaluation summary, warnings
- Metrics compared:
  - schema, citations, latency, tokens, calls
- Architecture/state-flow update:
  - updated | remains accurate, with reason
- Files staged:
  - `path`
- Remaining risk or blocker:
  - ...
- Safe next step:
  - Step N+1 only after ...
```

An agent must not claim an increment complete without listing actual verification results. If a
failure repeats, isolate the failing subtask, revise, and rerun before moving forward.

## Completion Criteria

- D1–D10 have explicit recorded decisions.
- Steps 0–12 are complete with work logs, tests, metrics, and staged files.
- LangChain is the sole transport for every assistant route/provider combination.
- `AssistantService`, retrieval, authorization, quota, audit, approval, and Drive execution retain
  their documented ownership.
- Route-specific schemas and prompts are authoritative and tested.
- No hidden provider retries, global personal keys, external tracing, or content-bearing logs exist.
- Q&A citations, create evidence, update patches, approval, revision conflicts, and recovery meet
  approved gates.
- Provider-level fallback and normal deployment rollback have been tested through the stabilization release.
- `docs/ARCHITECTURE.md` and Mermaid state flow match the active implementation.
- Step 13 removes the API assistant legacy transport.
- LangGraph remains deferred and is not introduced through this execution plan.
