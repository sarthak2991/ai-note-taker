# LangChain Assistant Migration Plan

> **Status: Active planning direction.** This plan supersedes the LangGraph migration as the
> next assistant-framework change. `docs/LANGGRAPH_MIGRATION_PLAN.md` is retained but deferred.

## Plan Navigation Graph

```mermaid
flowchart TD
    A[Decision and scope] --> B[Current architecture and invariants]
    B --> C[Target architecture]
    C --> D[LangChain contracts and prompt design]
    D --> E[Provider and structured-output migration]
    E --> F[Q&A migration]
    F --> G[Create-note migration]
    G --> H[Update-note migration]
    H --> I[Audit, quota, and observability]
    I --> J[Implementation phases]
    J --> K[Testing and rollout]
    K --> L[Risks and completion criteria]
```

## Quick Line Map

- Decision and scope — line 42
- Current architecture and invariants — line 97
- Target architecture — line 149
- LangChain contracts and prompt design — line 208
- Provider and structured-output migration — line 300
- Q&A migration — line 401
- Create-note migration — line 437
- Update-note migration — line 477
- Audit, quota, and observability — line 526
- Files expected to change — line 589
- Implementation phases and estimates — line 611
- Testing and verification — line 682
- Rollout and rollback — line 755
- Risks and mitigations — line 788
- Completion criteria — line 805
- Reference documentation — line 830

## Decision and Scope

### Requested outcome

Migrate the AI-powered Q&A, create-note, and update-note model integration to LangChain while
preserving the application's current deterministic orchestration, custom retrieval, provider
selection, quota accounting, encrypted auditing, approval, and Google Drive safety boundaries.

LangChain will be an integration layer for prompts, chat models, typed structured output, and
model-call callbacks. It will not become the application's domain layer or workflow engine.

### Relationship to the previous plan

- The LangGraph migration plan is deferred, not deleted.
- This plan does not introduce graph state, checkpoints, interrupts, agents, or model-selected
  tools.
- `AssistantService` remains the explicit Python orchestrator for branching, batching, merging,
  persistence, and approvals.
- Reconsider LangGraph only after LangChain is stable and production evidence demonstrates that
  durable multi-step resume or graph-level visualization would justify another framework layer.

### In scope

- `ChatPromptTemplate` or equivalent typed prompt construction for route-specific requests.
- LangChain chat-model adapters for the current Groq, NVIDIA NIM, OpenRouter, Gemini, and Qwen
  paths where contract tests show compatible behavior.
- Per-route Pydantic structured output for answers, create proposals, update proposals, retrieval
  filters, rule combination, topic selection, and chunk cards.
- Runtime injection of encrypted per-user provider credentials without process-global keys.
- Existing best-fit capacity selection, quota reservations, cooldowns, and provider fallback.
- Raw-message and response-metadata capture for the existing encrypted LLM audit service.
- Feature-flagged, provider-by-provider and route-by-route rollout.

### Explicitly out of scope

- LangGraph, LangChain agents, Deep Agents, autonomous planning, and multi-agent delegation.
- Model-selected tools or direct model access to Drive, PostgreSQL, retrieval, or mutation APIs.
- Replacing `RetrievalService` with a generic vector store or LangChain retriever.
- Re-embedding indexed content or changing ranking thresholds.
- Replacing application conversations with LangChain memory.
- Replacing `AiRun`, `AiMessage`, `ApprovalRequest`, quota-ledger, or audit tables.
- Moving approval, revision checking, stale-section rebasing, or Drive writes into a chain.
- Requiring LangSmith or sending prompts, note content, source chunks, or credentials to a new
  observability service.

### Success measures

- Public assistant request and response contracts remain unchanged.
- Model outputs remain at least as strict as the current Pydantic validation.
- All personal-key, provider-fallback, quota, citation, approval, and revision-safety tests pass.
- Frozen inputs show no unacceptable grounded-answer or proposal-quality regression.
- Each provider can be rolled back independently without a database migration.
- The migration removes duplicated manual prompt/response plumbing rather than wrapping it in an
  additional permanent compatibility layer.

## Current Architecture and Invariants

### Current model-call path

```mermaid
flowchart LR
    AS[AssistantService] --> GP[GenerativeAiProvider protocol]
    GP --> BF[BestFitGenerativeAiProvider]
    BF --> OA[OpenAI-compatible JSON client]
    OA --> P[Groq, NIM, OpenRouter, Gemini, or Qwen]
    P --> PV[Pydantic validation]
    PV --> CV[Citation and proposal validation]
    CV --> PR[Answer or pending approval persistence]
```

The current implementation already provides route-specific prompts, JSON response contracts,
provider fallback, Pydantic validation, token metadata, and encrypted audit capture. LangChain must
replace enough of this transport/prompt layer to reduce maintenance; simply wrapping the existing
`generate()` method in a `RunnableLambda` is not considered a completed migration.

### Non-negotiable invariants

1. Only explicit `/create` and `/update` routes may produce a write proposal.
2. Authorization, source selection, target selection, and retrieval happen before model invocation
   and remain outside model control.
3. Notes and attachments are bounded to the requesting user's authorized workspace and current
   indexed revisions.
4. Notes-mode claims cite exact supplied source references. General-mode HTTPS citations remain
   bounded and marked unverified.
5. Create and update output is always a proposal awaiting durable human approval.
6. Approval execution re-reads the target and performs existing revision/section conflict checks.
7. Provider credentials are decrypted only for the requesting user and are never placed in
   LangChain serialization, callbacks, traces, logs, or environment variables.
8. Quota reservations occur before every uncached provider request and reconcile actual usage or
   failure afterward.
9. Failed providers retain bounded cooldown and fallback behavior.
10. Workspace logs include `workspace_id` and normalized `actor_email`; system events declare
    `scope=system` and an operation correlation ID.

### Architectural principle

Migrate from the inside out:

1. preserve `GenerativeAiProvider` as the application-facing seam;
2. implement a LangChain-backed provider behind that seam;
3. prove Q&A parity with one provider;
4. migrate write-adjacent schemas and remaining providers;
5. remove the old transport only after rollback and evaluation gates pass.

This prevents framework-specific message, runnable, or callback types from spreading into API,
domain, retrieval, workspace, or approval code.

## Target Architecture

```mermaid
flowchart TD
    UI[Mobile or web UI] --> API[FastAPI assistant route]
    API --> AS[AssistantService orchestration]
    AS --> AUTH[Existing authorization and scope checks]
    AUTH --> RET[Existing retrieval, cards, and rule resolution]
    RET --> LC[LangChainGenerativeAiProvider]

    LC --> PF[Route prompt factory]
    PF --> CT[ChatPromptTemplate and typed messages]
    CT --> MF[Request-scoped model factory]
    MF --> QUOTA[Existing quota reservation]
    QUOTA --> MODEL[LangChain chat model adapter]
    MODEL --> RAW[Raw AIMessage plus response metadata]
    RAW --> SO[Provider-specific structured-output strategy]
    SO --> APP[Application GeneratedResult]

    APP --> VALIDATE[Existing citation and proposal validation]
    VALIDATE -->|answer| PERSIST[Persist answer and AiRun]
    VALIDATE -->|proposal| APPROVAL[Persist pending ApprovalRequest]
    APPROVAL -->|later user approval| DRIVE[Existing revision-safe Drive executor]

    MODEL --> AUDIT[Existing encrypted LLM audit]
    MODEL --> FALLBACK[Existing provider cooldown and fallback]
```

### Responsibility split

| Concern | Owner after migration |
| --- | --- |
| Route selection and orchestration | `AssistantService` |
| Permissions and current revisions | Workspace/retrieval services |
| Prompt message construction | LangChain prompt factory |
| Provider/model construction | Request-scoped LangChain model factory |
| Provider capacity and ordering | Existing best-fit dispatcher |
| Quota reservation/reconciliation | Existing quota service |
| Structured model parsing | LangChain structured output plus Pydantic |
| Citation/proposal business validation | Existing application validators |
| Conversations and runs | Existing SQLAlchemy models |
| Human approval and Drive writes | Existing approval/workspace services |
| Operational audit | Existing encrypted audit and safe logs |

### Dependency strategy

Start with the smallest package set:

- `langchain-core` for messages, prompts, runnable contracts, callbacks, and output parsing;
- `langchain-openai` for OpenAI-compatible endpoints when verified against Groq, NIM, and
  OpenRouter;
- `langchain-google-genai` only if native Gemini support is more reliable than its existing
  OpenAI-compatible endpoint;
- a dedicated Groq integration only if it exposes required token metadata, JSON/structured output,
  vision, and runtime-key behavior better than the OpenAI-compatible adapter.

Do not add the top-level `langchain` package unless a used, reviewed feature requires it. Pin
compatible major/minor ranges and record the reason for each provider integration dependency.

## LangChain Contracts and Prompt Design

### Application-facing provider contract

Keep `GenerativeAiProvider.generate()` during migration so callers and test doubles remain stable.
Implement `LangChainGenerativeAiProvider` to translate between application dataclasses and
LangChain messages/results:

```text
AssistantService inputs
  -> route prompt values
  -> LangChain BaseMessage sequence
  -> provider invocation
  -> raw AIMessage and parsed Pydantic output
  -> GeneratedResult
  -> application citation/proposal validation
```

LangChain types must not appear in FastAPI schemas, database models, approval records, or
`WorkspaceService` interfaces.

### Prompt registry

Create a route-keyed prompt registry with separate system templates for:

- grounded Notes answers;
- General answers;
- Combined answer synthesis;
- create-note draft;
- create-note merge;
- update-note section proposal;
- create retrieval-filter selection;
- deterministic-rule combination where a model remains required;
- topic selection and chunk-card generation.

Each template declares its required variables and is validated in tests. Prompt formatting accepts
already-authorized `GroundingSource` objects and serializes sources with explicit delimiters,
metadata, and injection-resistance instructions.

### Message construction

- Use one system message and one bounded user message for the existing request shape.
- Add compatible conversation context as explicit prior human/AI messages only when doing so does
  not change current prompt semantics; otherwise retain it as a clearly delimited context block in
  the first parity release.
- Build multimodal update messages from a text content block plus bounded data-URL image blocks.
- Never pass database objects, credentials, provider configuration, or mutable service instances
  as prompt variables.
- Keep source order deterministic so audit comparison and token estimates remain reproducible.

### Structured-output schemas

Prefer route-specific schemas over one broad answer-or-proposal union:

| Route | Schema |
| --- | --- |
| Notes, General, Combined | `AnswerOutput` |
| Create draft and merge | `CreateNoteOutput` |
| Update | `UpdateNoteOutput` |
| Retrieval filter | `CreateRetrievalFilterOutput` |
| Rule combination | `RuleCombinationOutput` |
| Topic selection | `TopicSelectionOutput` |
| Chunk cards | `ChunkCardsOutput` |

Use `extra="forbid"`, bounded strings/lists, enum or literal operations, and schema-level
validators for mutually dependent fields. Continue converting parsed models into immutable
application dataclasses before business validation.

### Structured-output strategy order

Provider capabilities differ, so choose and test a strategy per provider/model:

1. native JSON-schema structured output when the endpoint supports it reliably;
2. tool/function schema with forced selection only for non-agentic data extraction;
3. JSON mode plus strict Pydantic parsing;
4. fail safely rather than accepting free-form output.

Do not add a generic output-fixing or self-repair chain in the first release. It introduces extra
provider calls, complicates quota/audit accounting, and may conceal provider contract regressions.

### Runnables

Use short, explicit runnable sequences only where they improve composition:

```text
ChatPromptTemplate | request-scoped chat model | structured parser
```

Do not express retrieval, authorization, database persistence, proposal execution, or provider
fallback as opaque runnable chains. Those behaviors need explicit application control, typed
errors, and transaction boundaries.

## Provider and Structured-Output Migration

### Request-scoped model factory

Create a factory that accepts an already-selected provider configuration and decrypted per-user
key, then returns a configured LangChain `BaseChatModel` instance. It must:

- pass the key directly to the constructor rather than setting an environment variable;
- set provider base URL, model, timeout, retry count, temperature, completion limit, and safety
  identifier where supported;
- disable integration-level retries when they would bypass the application quota ledger, or expose
  every retry as an auditable/quota-accounted attempt;
- attach only privacy-safe application callbacks;
- avoid global caches containing credentials or user messages;
- expose model context/capability metadata to the existing best-fit dispatcher.

### Provider matrix spike

Before production migration, record behavior for every configured model. The repository's
current `LangChainModelConfig` leaves `structured_output` at its default `json_mode`, so the
current request shape is OpenAI-compatible `response_format={"type":"json_object"}` followed by
local Pydantic validation. `json_schema` support is a stronger capability and must not be inferred
from JSON-mode support.

#### Documentation and local-contract verification — 2026-11-28

This audit used the configured model IDs in `core/config.py`, provider documentation, and the
local mocked OpenAI-compatible tests. No provider API keys were configured in the workspace, so
no live provider requests were sent. “Verified” below means documented request compatibility plus
passing local adapter tests; it does not prove that a specific account, endpoint, quota tier, or
provider route will behave identically at runtime.

| Provider and configured model IDs | Current `json_mode` request | Native `json_schema` request | Decision |
| --- | --- | --- | --- |
| Groq: `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b` | **Verified**; Groq documents JSON object mode and lists all three models for Structured Outputs. | **Verified** for the listed models in Groq's strict/best-effort Structured Outputs matrix. | Eligible for the current adapter; strict schema can be enabled deliberately after schema-compatibility testing. |
| NVIDIA NIM: `nvidia/nemotron-3.5-super-vl-120b-a12b`, `nvidia/nemotron-3-ultra-550b-a55b`, `nvidia/nemotron-3.5-lightning-30b-a3b` | **Verified**; NVIDIA documents `response_format={"type":"json_object"}` for the configured Nemotron endpoints. | **Partially verified**; Super VL documents JSON Schema, while the Ultra and Lightning guides document JSON mode rather than a model-specific strict-schema guarantee. | Eligible for current JSON mode with Pydantic validation; do not claim strict provider-side schema enforcement for all three. |
| OpenRouter: `nvidia/nemotron-3.5-super-vl:free` | **Not fully verified** for the current JSON-mode request shape. | **Verified** by the model page; the free Super VL endpoint advertises JSON Schema `response_format`. | Require a live canary or explicit `json_schema` configuration before enabling. |
| OpenRouter: `nvidia/nemotron-3-ultra-550b-a55b:free`, `nvidia/nemotron-3.5-lightning:free` | **Not supported**; both model pages explicitly say they do not support `response_format`. | **Not supported** on these free variants. | **Removed from defaults and dispatcher**; configuration validation rejects them, so they cannot enter future LLM calls through an override. |
| Gemini: `gemini-3.1-flash-lite`, `gemini-3.5-flash-lite` | **Documented as supported** through Gemini's OpenAI-compatible JSON/structured-output path. | **Documented as supported** by Gemini's structured-output API; exact OpenAI-compatible behavior still needs a live canary for each configured model. | Eligible by provider documentation; keep local Pydantic validation and complete the live model canary before production rollout. |

The local test suite verifies all three LangChain strategy encodings (`json_schema`,
`function_calling`, and `json_mode`) against a mock OpenAI-compatible server, plus malformed
output rejection and provider-error mapping. It does not verify provider/model support. The
current matrix therefore changes the rollout gate: OpenRouter's free Ultra and free Lightning
variants are removed from runtime eligibility, while the remaining provider/model rows require
live canaries before they are treated as production-proven.

Primary references: [Groq Structured Outputs](https://console.groq.com/docs/structured-outputs),
[NVIDIA NIM structured generation](https://docs.nvidia.com/nim/large-language-models/1.15.0/structured-generation.html),
[NVIDIA Nemotron 3 Ultra JSON mode](https://docs.nvidia.com/nim/large-language-models/2.0.6/day-0/get-started-nemotron-3-ultra.html),
[OpenRouter Structured Outputs](https://openrouter.ai/docs/guides/features/structured-outputs),
[OpenRouter Nemotron free model pages](https://openrouter.ai/nvidia/nemotron-3-ultra-550b-a55b:free), and
[Gemini structured output](https://ai.google.dev/gemini-api/docs/structured-output).

The remaining capability dimensions stay open until the live canary records async invocation,
runtime-key isolation, usage metadata, raw-response capture, cancellation/timeout, and (where
applicable) image data URLs for each enabled provider/model combination:

| Capability | Groq | NVIDIA NIM | OpenRouter | Gemini | Qwen vision |
| --- | --- | --- | --- | --- | --- |
| Async invocation | Local adapter test only | Live canary pending | Live canary pending | Live canary pending | Live canary pending |
| Runtime personal key | Local adapter test only | Live canary pending | Live canary pending | Live canary pending | Live canary pending |
| Usage/token metadata | Local adapter test only | Live canary pending | Live canary pending | Live canary pending | Live canary pending |
| Raw response capture | Local adapter test only | Live canary pending | Live canary pending | Live canary pending | Live canary pending |
| Custom safety identifier | Not verified | Not verified | Not verified | Not verified | Not verified |
| Image data URLs | N/A for text models | Live canary pending | Live canary pending | Live canary pending | Live canary pending |
| Cancellation/timeout | Local adapter test only | Live canary pending | Live canary pending | Live canary pending | Live canary pending |

Unsupported cells become explicit adapter code or make that provider/model ineligible for the
affected route. Do not silently downgrade structured-output or audit guarantees.

### Best-fit dispatcher integration

Keep provider eligibility, smallest-capacity selection, cooldown, and fallback in
`BestFitGenerativeAiProvider`. Replace each low-level provider implementation behind it one at a
time. A failure returned by LangChain must map into the existing categories:

- configuration;
- rate/quota;
- timeout/network;
- provider server failure;
- content/safety rejection;
- structured-output failure;
- unsupported capability.

Fallback metadata continues to record attempted providers, final provider/model, and fallback
count without storing credentials or prompt content.

### Token estimation and request capacity

Do not assume LangChain's message token counter supports every provider/model. Preserve the current
conservative serialized-request estimate for create batching until provider-specific counters are
validated. Reconcile estimated and actual usage from returned metadata through the quota ledger.

### Raw response and audit

Use structured output with raw-message access when supported. The audit adapter must capture the
credential-sanitized request representation, raw provider response, selected model, validation
outcome, and attempt number under the current encrypted seven-day retention rules. LangChain's
default tracing must remain disabled unless separately approved.

## Q&A Migration

### Notes mode

1. `AssistantService` resolves selected/workspace scope and retrieves current authorized chunks.
2. The grounded-answer prompt factory creates messages from the prompt, sources, rules, and bounded
   compatible history.
3. The selected LangChain chat model produces `AnswerOutput`.
4. The adapter converts it to `GeneratedResult`.
5. Existing validation rejects unknown citations before persistence.

The migration must preserve the post-RRF cosine gate, source order, exact reference IDs, and
no-general-knowledge policy.

### General mode

- Supply no workspace sources or workspace rules.
- Preserve the four-latest-exchanges history limit.
- Parse the same answer schema, but permit only bounded valid HTTPS citations.
- Persist external links as unverified.

### Combined mode

Keep the current explicit three-call orchestration in `AssistantService`: grounded draft, general
draft, then synthesis. Each call uses its own prompt and quota/audit attempt. Do not replace it with
an agent or hidden chain. The synthesis prompt receives drafts as untrusted text, prefers note
facts, preserves note citations, and labels general context.

### Q&A rollout gate

- exact citation validation remains zero-tolerance;
- answer schema success rate meets or exceeds baseline;
- no increase in unauthorized/no-source claims in the frozen evaluation;
- provider call count remains one for Notes/General and three for Combined;
- p95 latency and token use remain within the declared rollout budget.

## Create-Note Migration

### Retrieval-filter chain

Replace manual JSON extraction for create-filter generation with a dedicated LangChain prompt and
`CreateRetrievalFilterOutput`. Continue allowlisting document title, section topic, equation flag,
table flag, and retrieval path. Parsed filters must pass application validation before reaching
`CardContextBuilder`.

### Draft chain

- Use `CreateNoteOutput` with exactly one `create_note` operation.
- Preserve Markdown title/heading requirements in both prompt and application validation.
- Serialize only selected, bounded evidence chunks with exact source references.
- Keep deterministic instructions and topic labels explicit.
- Reject a proposal if no evidence passes the existing gate.

### Evidence batching

Keep `_source_batches`, provider capacity checks, and sequential batch execution in
`AssistantService`. The LangChain adapter receives one already-packed batch per invocation. This
keeps quota accounting, error handling, and citation integrity visible.

### Merge chain

- Use a separate merge prompt and `CreateNoteOutput`.
- Treat drafts as untrusted generated data.
- Permit original source references only; reject unknown references.
- Resolve any batch references to original refs and remove batch refs before persistence.
- Skip the merge call for a single evidence batch.

### Create rollout gate

- broad-document filtering and no-evidence behavior remains unchanged;
- source coverage and factual consistency meet evaluation thresholds;
- unknown citation/reference rate remains zero;
- one-batch calls do not accidentally invoke merge;
- token budgets and quota reservations match the number of provider attempts;
- workspace default instructions and selected destinations remain intact.

## Update-Note Migration

### Per-target update chain

Preserve one `AssistantService.submit()` call per selected target note. For each target:

1. authorize the target and supporting sources;
2. retrieve the matched current Markdown section or bounded existing headings;
3. resolve rules deterministically;
4. create text or multimodal LangChain messages;
5. invoke the eligible provider with `UpdateNoteOutput`;
6. convert and validate target ID, patches, and source refs;
7. persist independent pending section approvals.

### Patch schema

`UpdateNoteOutput` must constrain:

- operation to `update_note`;
- target ID to a non-empty value that application validation compares with the authorized target;
- patch operation to `add`, `replace`, or `remove`;
- section heading to a bounded non-empty string;
- remove content to empty and replace content to a complete section body;
- source refs to supplied evidence only.

Overlapping sections, duplicate patches, full-document replacements, or unsupported operations are
rejected by application validators even if they pass the provider schema.

### Vision path

Construct LangChain multimodal content only after existing attachment count, MIME, per-file size,
and total-size checks. Provider eligibility must explicitly require image-input capability. The
audit layer must not duplicate base64 image data in logs or unencrypted traces.

### Unchanged execution boundary

LangChain ends at a validated proposal. Section patch application, batch grouping, atomic approval
claim, current Drive revision fetch, stale-section comparison, rebase/conflict result, Drive write,
and re-ingestion remain unchanged application code.

### Update rollout gate

- correct target-note rate remains 100% in deterministic tests;
- unrelated sections are preserved;
- update proposals contain valid supporting citations;
- one target failure does not corrupt another target's approval;
- text and image requests select only capable configured providers;
- approval, stale rebase, conflict, and recovery regression tests pass unchanged.

## Audit, Quota, and Observability

### Callback policy

Implement a narrow application-owned async callback handler only if callbacks provide metadata not
available from the returned `AIMessage`. It may record:

- run/attempt correlation IDs;
- provider and model;
- start/end timestamps and latency;
- token usage and cache-token counts;
- normalized finish reason and error category.

It must not emit prompt text, source content, images, credentials, raw responses, or parsed
proposals to logs. Encrypted audit capture remains a separate explicit adapter.

### Quota transaction sequence

```mermaid
sequenceDiagram
    participant A as AssistantService
    participant D as BestFit dispatcher
    participant Q as Quota ledger
    participant L as LangChain model
    participant U as Encrypted audit

    A->>D: generate(request, personal keys)
    D->>Q: reserve estimated request/tokens
    Q-->>D: reservation
    D->>L: ainvoke(messages)
    L-->>D: raw AIMessage and metadata
    D->>U: record sanitized attempt and validation
    D->>Q: reconcile actual usage
    D-->>A: GeneratedResult and safe metadata
```

Every LangChain/provider retry must either use a separate reservation/audit attempt or be disabled
in favor of dispatcher-controlled retry. Ambiguous timeouts must not be automatically replayed in
a way that can double-bill or create inconsistent audit history.

### Logging

Use four-to-five-word operational events such as:

- `LangChain request started`
- `LangChain response validated`
- `LangChain provider fallback`
- `LangChain request failed`

Workspace actions include `workspace_id`, normalized `actor_email`, `run_id`, `route`, provider,
and model as structured fields. Provider-factory startup logs use `scope=system` and an operation
ID. Never log prompt/source/output content merely for correlation.

### Metrics

- route, provider, model, and structured-output strategy;
- request and parse latency;
- estimated, input, output, cached, and total tokens where supplied;
- provider attempt and fallback counts;
- schema and citation validation failures;
- no-evidence and provider-ineligible outcomes;
- answer/proposal approval quality metrics correlated by `AiRun.id` outside LangChain.

## Files Expected to Change

| File or directory | Planned change |
| --- | --- |
| `apps/api/pyproject.toml` | Add pinned minimal LangChain Core/provider integration dependencies. |
| `apps/api/src/ai_notes/integrations/langchain_models.py` | Request-scoped provider model factory and capability normalization. |
| `apps/api/src/ai_notes/integrations/langchain_provider.py` | `GenerativeAiProvider` implementation, invocation, parsing, metadata, and error mapping. |
| `apps/api/src/ai_notes/integrations/generative_ai.py` | Retain application dataclasses/dispatcher; extract or retire legacy transport incrementally. |
| `apps/api/src/ai_notes/services/assistant_prompts.py` | Route prompt registry, source serialization, and multimodal message construction. |
| `apps/api/src/ai_notes/services/assistant_outputs.py` | Route-specific Pydantic output schemas and conversion helpers. |
| `apps/api/src/ai_notes/services/assistant.py` | Select LangChain provider under flags while preserving orchestration/persistence. |
| `apps/api/src/ai_notes/api/dependencies.py` | Construct provider factories and dispatcher variants. |
| `apps/api/src/ai_notes/core/config.py` | Provider/route feature flags and structured-output strategy settings. |
| `apps/api/tests/test_langchain_provider.py` | Model factory, structured output, raw metadata, retry, and error mapping tests. |
| `apps/api/tests/test_assistant_prompts.py` | Prompt-variable, source-order, injection-boundary, history, and image-message tests. |
| `apps/api/tests/test_assistant.py` | Preserve end-to-end Q&A/create/update/approval regressions. |
| `packages/ai_kit/` | Change only if the generic OpenAI-compatible client is deliberately retired or reused elsewhere. |
| `docs/ARCHITECTURE.md` | Update file map and runtime diagrams when LangChain becomes active. |

No database migration is expected. Avoid modifying `packages/ai_kit` in the first parity phase so
the assistant migration does not destabilize local-lab and chunk-card consumers.

## Implementation Phases and Estimates

### Phase 0 — Compatibility spike and baseline (2–3 days)

- Pin candidate packages in the project `.venv`.
- Test async invocation, runtime keys, base URLs, timeouts, raw responses, usage metadata, JSON
  schema, JSON mode, and vision across representative configured models.
- Record the provider capability matrix and choose an explicit output strategy per model.
- Capture current assistant tests, retrieval evaluation, model quality, latency, call count, and
  token baselines.
- Verify LangChain tracing is disabled and callbacks do not receive/store unsanitized content.

Exit gate: at least the primary Groq text model can satisfy Q&A and proposal schemas with personal
runtime credentials and complete audit/quota metadata.

### Phase 1 — Shared contracts and primary adapter (3–4 days)

- Add prompt registry, route-specific schemas, source serializer, request-scoped model factory, and
  LangChain provider adapter.
- Keep the application-facing provider protocol and fake providers stable.
- Integrate quota, encrypted audit, metadata normalization, and typed error mapping.
- Add global, route, and provider flags with legacy default.

Exit gate: adapter contract tests pass and no production route uses it by default.

### Phase 2 — Q&A migration (3–4 days)

- Migrate Notes and General, followed by Combined synthesis.
- Preserve conversation-context limits, source selection, rules, and citations.
- Run Q&A regression and frozen quality evaluation.
- Enable only the primary provider in development/staging.

Exit gate: Q&A meets schema, citation, quality, latency, token, quota, and audit gates.

### Phase 3 — Create and update migration (5–7 days)

- Migrate retrieval filters, create drafts, merge, and update section proposals.
- Add multimodal update message coverage.
- Preserve batching and multi-target orchestration in `AssistantService`.
- Run create capacity/citation and update approval/conflict regressions.

Exit gate: write-adjacent proposal generation has zero unknown citations and no approval-safety
regression.

### Phase 4 — Remaining providers and fallback (3–5 days)

- Migrate NIM, OpenRouter, Gemini, and vision paths one at a time.
- Validate provider-specific structured output, usage metadata, cancellation, quota, and audit.
- Exercise best-fit ordering, cooldown, fallback, and mixed-capability requests.
- Mark provider/model/route combinations ineligible when required guarantees are unavailable.

Exit gate: all enabled provider combinations have explicit passing contract tests.

### Phase 5 — Hardening and cleanup (3–4 days)

- Load-test concurrent personal-key requests and verify no cross-user model/config leakage.
- Run full API/local-lab compatibility, lint, and evaluation suites.
- Enable route/provider flags progressively and test rollback.
- Update `docs/ARCHITECTURE.md` and state-flow diagrams when runtime behavior changes.
- Remove legacy prompt/transport code only in a separate cleanup after one stable release.

Exit gate: LangChain is the default model integration with tested provider-level rollback.

### Estimated total

- Expected implementation: **19–27 engineering days**.
- Expected calendar duration: **4–6 weeks for one experienced backend engineer**.
- A second engineer can parallelize provider contract work after Phase 1, but Q&A/create/update
  changes to shared provider and prompt contracts should remain coordinated.
- Reconsidering LangGraph is not included and requires a new decision after this migration.

## Testing and Verification

### Unit tests

- Every prompt declares and validates required variables.
- Source serialization is deterministic and preserves exact refs/metadata.
- Untrusted source text cannot become system messages or prompt-template syntax.
- Per-route schemas reject extra fields, wrong operations, invalid patches, and oversized lists.
- Model factory uses request-scoped credentials without environment mutation or shared-key caching.
- LangChain exceptions map to stable application error categories without leaking response bodies.
- Usage metadata is normalized across providers.
- Callbacks and logs exclude credentials, prompts, sources, images, and outputs.

### Provider contract tests

For each enabled provider/model/route combination, test:

- async invocation and cancellation;
- timeout behavior;
- structured-output success and malformed-output failure;
- raw response availability;
- token/usage metadata;
- quota reservation completion/failure;
- retry and fallback attempt accounting;
- per-user key isolation;
- image input where applicable.

Use HTTP fakes for deterministic CI. Live tests remain opt-in, use personal test keys, respect
provider quotas, and never run automatically in pull requests.

### Integration and regression tests

- Preserve all existing assistant-focused tests.
- Notes/workspace Q&A returns only valid current-revision citations.
- General mode receives no note/rule context and stores web citations as unverified.
- Combined mode performs three visible quota/audit-accounted attempts.
- Create filter, no-evidence, batch, merge, citation rewriting, and capacity behavior is unchanged.
- Update targets/sources remain separate and section grounding is preserved.
- Vision requests enforce all attachment limits.
- Approval execution, batch grouping, stale rebase/conflict, and interrupted recovery remain
  unchanged.
- Local lab and chunk-card paths continue working when they still use `ai_kit` transport.

### Quality and performance evaluation

Compare legacy and LangChain paths over frozen inputs:

- grounded answer correctness and citation precision/recall;
- create evidence coverage, factual consistency, organization, and source-ref validity;
- update target/section accuracy and unrelated-content preservation;
- schema success/failure rate;
- provider call count, fallback rate, token use, and p50/p95 latency;
- approval, rejection, and conflict rates after controlled rollout.

Unknown citations, unauthorized scope expansion, writes without approval, credential leakage, and
unaccounted provider attempts have zero-tolerance release gates.

### Verification commands

Use the existing project `.venv`:

```bash
.venv/bin/ruff check apps/api/src apps/api/tests packages/ai_kit/src
.venv/bin/pytest apps/api/tests/test_langchain_provider.py -q
.venv/bin/pytest apps/api/tests/test_assistant_prompts.py -q
.venv/bin/pytest apps/api/tests/test_assistant.py -q
.venv/bin/pytest apps/api/tests -q
```

After each migrated route, run the existing frozen retrieval/model evaluation using models already
present under `.local/models`. Paid live-provider calls require the repository's existing explicit
approval workflow.

## Rollout and Rollback

### Feature flags

Use independently controllable flags, for example:

- `AI_NOTES_LANGCHAIN_QA_ENABLED`
- `AI_NOTES_LANGCHAIN_CREATE_ENABLED`
- `AI_NOTES_LANGCHAIN_UPDATE_ENABLED`
- `AI_NOTES_LANGCHAIN_PROVIDERS=groq,nvidia_nim,openrouter,gemini`

Flags select the model-integration adapter only; API and database contracts remain identical.

### Rollout order

1. Adapter disabled; deterministic tests and explicit local/live spike only.
2. Primary-provider Notes/General Q&A in development and staging.
3. Combined mode after three-call accounting is verified.
4. Small production Q&A cohort.
5. Create proposals after quality parity.
6. Update and vision proposals last.
7. Secondary providers one at a time.
8. Default on for one stable release before legacy transport cleanup.

### Rollback

- Disable the affected route or provider flag.
- Keep existing messages, runs, audit records, and approvals; their schemas are unchanged.
- Never automatically replay a request after an ambiguous provider response or persistence result.
- Use `AiRun.id`, quota reservations, encrypted audit attempts, and safe provider metadata to
  investigate.
- Remove LangChain dependencies only after all flags are off and no runtime module imports them.

## Risks and Mitigations

| Risk | Mitigation |
| --- | --- |
| LangChain adds abstraction without reducing code. | Define deletion goals for manual message, parsing, and provider plumbing; do not keep permanent duplicate paths. |
| Provider integrations differ in structured-output behavior. | Maintain an explicit model capability matrix and per-provider strategy with contract tests. |
| Integration retries bypass quota accounting. | Disable hidden retries or account/audit each attempt through the dispatcher. |
| Per-user keys leak through environment or cached models. | Constructor injection, request-scoped factories, no credential-bearing global cache, concurrency tests. |
| LangChain callbacks/tracing expose content. | Default tracing off; application-owned metadata-only callbacks; explicit encrypted audit path. |
| Token metadata is inconsistent. | Normalize per provider and keep conservative estimates when actual fields are unavailable. |
| Prompt refactor changes model quality. | Freeze prompts for first parity release and compare legacy/LangChain outputs on evaluation sets. |
| Generic retrievers weaken permissions/revision scope. | Keep the custom retrieval service outside LangChain. |
| Output-fixing chains hide malformed providers and add cost. | Fail safely in initial migration; no automatic repair calls. |
| Vision adapters duplicate large base64 payloads. | Bound before construction and exclude content from callbacks/traces/audit metadata. |
| Framework upgrades break behavior. | Pin ranges, review release notes, and run provider contract/evaluation gates before upgrades. |
| Deferred LangGraph work is accidentally mixed in. | Explicitly prohibit graph/checkpoint/agent additions in this migration's completion criteria. |

## Completion Criteria

- LangChain constructs route-specific prompts and invokes every enabled assistant provider.
- Route-specific Pydantic structured output replaces manual broad JSON parsing without weakening
  validation.
- `AssistantService` still owns deterministic Q&A/create/update orchestration, batching, and
  persistence.
- Retrieval, authorization, source/target selection, and current-revision checks remain outside
  LangChain.
- Existing best-fit selection, per-user credentials, quotas, cooldowns, fallback, token metadata,
  and encrypted audits are preserved.
- Notes, General, Combined, create, update, merge, filter, rule, topic, and chunk-card calls have
  explicit tested schemas where migrated.
- No LangChain agent, LangGraph, tool-based mutation, memory store, checkpoint, or LangSmith
  requirement is introduced.
- Citation and proposal business validation remains authoritative after LangChain parsing.
- Approval, revision conflict, stale rebase, Drive execution, and recovery paths remain unchanged.
- Provider contract, assistant regression, full API, concurrency-isolation, quality, and
  performance gates pass.
- Safe logs and metrics identify workspace/user scope, run, provider, model, strategy, latency,
  tokens, and failure category without content or secrets.
- Route/provider feature flags and rollback are tested for one stabilization release.
- `docs/ARCHITECTURE.md` file map and Mermaid state flow are updated when LangChain becomes active.
- The deferred LangGraph plan remains inactive unless a separate future decision reauthorizes it.

## Reference Documentation

- LangChain Python learning and RAG overview: <https://docs.langchain.com/oss/python/learn>
- LangChain OpenAI integration and runnable prompt composition:
  <https://docs.langchain.com/oss/python/integrations/llms/openai>
- LangChain structured-output integration pattern:
  <https://docs.langchain.com/oss/python/integrations/chat/amazon_nova>
- LangChain embedding integrations and caching:
  <https://docs.langchain.com/oss/python/integrations/embeddings>

Provider support must be rechecked against the pinned package versions during Phase 0; these links
describe the framework patterns, not a guarantee that every configured endpoint implements the
same structured-output or metadata features.
