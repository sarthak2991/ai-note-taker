# AI Notes Architecture

## Repository Map

```text
ai-note-taker/
├── apps/
│   ├── api/                       # FastAPI service and backend tests
│   └── mobile/                    # Expo React Native client for iOS/Android/web
├── packages/
│   └── ai_kit/                    # Reusable model, embedding, and document primitives
├── docs/
│   ├── ARCHITECTURE.md            # Runtime design, file map, and state flow
│   ├── EVALUATION_METRICS.md      # Quality metrics for ingestion through note actions
│   ├── MCP_VM_TESTING.md          # Stepwise staging-VM checks for read-only MCP
│   └── PLANNING.md                # Product plan and delivery milestones
├── .editorconfig                  # Shared editor whitespace defaults
├── .gitignore                     # Generated and secret-file exclusions
└── README.md                      # Local setup and verification commands
```

### Backend files

- `apps/api/pyproject.toml` declares the API package, runtime dependencies, and
  test/lint tooling. The package uses a `src` layout so imports behave the same
  in development and an installed deployment. `apps/api/Dockerfile` has a slim
  `api` target with local cross-encoder reranking, ML/document-enabled `worker`, and
  minimal `model-init` targets.
  Dependency layers are keyed to the package manifests, so source-only HTTP
  changes do not reinstall API or ML dependencies. The shared
  `AI_NOTES_INSTALL_ML_DEPS` build flag independently enables the sentence-transformers
  optional group for both `api` and `worker`; the worker always retains its document/OCR
  dependencies. The API wheel includes the shared proposal Markdown JavaScript asset.
- `apps/api/src/ai_notes/main.py` constructs FastAPI, applies CORS, adds request
  correlation, and mounts versioned routers. Each HTTP request receives a fresh
  server UUID; only 409, 413, 500, 502, and 503 responses can email the
  request-isolated formatted log file as an attachment through optional SMTP settings
  without changing the public error contract.
  The middleware logs request start and response preparation with status and request ID.
  An outer ASGI layer keeps capture open through the final response-body send, then
  logs whether the alert was sent, skipped, or failed. The final send confirms handoff
  to the server transport, not delivery to the remote client.
- `apps/api/src/ai_notes/drive_sync_scheduler.py` runs as a dedicated deployment process.
  It leases due Drive subscriptions, reconciles through `WorkspaceService`, and advances the
  processed notification watermark only after a successful sync.
- `apps/api/src/ai_notes/core/config.py` is the typed environment boundary.
  Secrets must be added through settings and environment files, never committed.
- `apps/api/src/ai_notes/core/security.py` encrypts provider credentials with
  Fernet and issues short-lived, versioned application-session JWTs.
- `apps/api/src/ai_notes/core/logging.py` configures operational logging.
  Request logs carry `scope=system`, a request or operation identifier, and the
  emitting `source=file:line`; exception logs retain their traceback for the failing call site.
  A contextvar-backed handler writes every formatted record to a unique temporary file per
  request, isolated across concurrent requests. For alert-eligible 409, 413, 500, 502,
  and 503 responses, `core/request_alerts.py` attaches the captured file through the
  final response-body send and alert preparation to the SMTP alert; the temporary file
  is removed after delivery is attempted. Send outcomes are recorded in server logs
  after the attachment snapshot is made.
- `apps/api/src/ai_notes/api/routes/internal_logs.py` exposes a privacy-safe,
  newest-first operational-event viewer only to email addresses configured for internal access.
  It filters by service, API, level/status, method, actor, request ID, search text, and time;
  the same allowlist can inspect workspace ingestion metadata and bounded chunk previews.
- `apps/api/src/ai_notes/api/routes/docker_operations.py` queues allowlisted deployment actions,
  exposes an authenticated SSE status stream, and provides a token-protected claim/update protocol
  for the VM-side controller. The API itself never receives Docker daemon access.
- `apps/api/src/ai_notes/db/models.py` defines onboarding and workspace membership
  records plus personal/folder/global Drive scope metadata, app-created note references,
  versions/extractions, idempotent ingestion jobs,
  citation-aware chunks, embedding state, and revision-scoped heading-aware card metadata,
  links, AI audit
  records, and approvals. Conversation rows retain opaque IDs, provenance, and
  temporary pending UPDATE transcript content; approved transcript content is
  stored in per-note Drive companion files. It intentionally has no general Drive file/folder mirror;
  legacy IDs map to promoted attachments, and typed workspace-item relationship records preserve
  imported-document links and conversation provenance without dangling note foreign keys.
  Drive subscriptions retain received and processed watermarks, coalescing deadlines, retry state,
  and an expiring scheduler lease. `db/session.py` owns the async SQLAlchemy engine and session factory.
- `apps/api/src/ai_notes/api/dependencies.py` authenticates bearer sessions,
  resolves their personal workspace, provides onboarding/workspace services, and
  shares one lock-initialized local embedding encoder between API indexing and retrieval.
  `routes/auth.py` serves platform-specific public OAuth configuration from API
  settings and exposes the onboarding endpoints; `routes/drive.py` serves Drive flows. Change
  webhooks validate channel identity and commit a monotonic receipt watermark without calling Drive.
- `apps/api/src/ai_notes/api/routes/notes.py` exposes Drive-backed note creation and update,
  raw Drive-backed file upload and a transient `/files/extract-preview` route that returns
  extracted draft text without creating Drive, database, or index records; it also exposes trash,
  manual synchronization, current extraction status, explicit re-index
  controls, authorized current-revision attachment text reads for citation viewing, and
  workspace-scoped operational metrics.
  `organization.py`
  exposes read-only folder listing and link/backlink operations; `assistant.py`
  exposes grounded assistant requests and approval decisions. The existing JSON assistant
  request routes remain available alongside authenticated POST SSE routes for single requests
  and multi-note updates; the SSE routes stream only service milestone labels and proposal counts.
  Terminal stream failures emit a safe error event and write a privacy-safe backend error log with
  the request ID, exception class, and complete traceback frames (function, file, and line only),
  without exception text. They also write a separate `ERROR` operational event with the fixed
  message `Assistant stream failed after headers`, normalized actor email, request details, and
  the actual HTTP 200 transport status through a fresh database session, even if the request
  session has failed.
- `apps/api/src/ai_notes/services/best_fit_chunk_cards.py` selects the smallest eligible
  per-model chunk-card adapter and retries eligible providers after quota, runtime, or
  incomplete card-response failures.
  It keeps authentication failures terminal, splits batches only after provider attempts fail,
  and tags each card with the provider that produced it.
- `apps/api/src/ai_notes/services/ingestion.py` provides provider-neutral native
  text plus LlamaParse PDF-to-Markdown extraction. Before chunks or embeddings are created,
  the shared document layer removes document wrapper tags and collapses layout whitespace.
  LlamaParse v2 Fast tier performs cloud OCR with the source owner's encrypted personal key
  and returns Markdown; image sources are rejected. It then
  performs Unicode normalization,
  structure-first citation chunks with heading-aware retrieval text, durable
  idempotent jobs, and local embedding persistence. App-created notes are mutable output
  artifacts and keep only canonical chunks and embeddings for direct retrieval. Every user-origin
  supported document (including synced Google Docs, Markdown, plain text, and uploaded files) is an
  attachment and enters the derived knowledge index through citation-aware chunks and local embeddings.
  Sync and direct create, upload, import, update, and read recovery hash source bytes for every
  supported item, including PDFs and exported Google Docs Markdown. A matching checksum and extractor version reuse the source's indexed
  extraction without repeating OCR, chunking, embeddings, or card generation; changed content
  queues ingestion. Current source records point to the verified indexed extraction.
  For user-origin attachments, the background worker also creates section cards using the smallest eligible
  capacity among the source owner's encrypted Gemini, NVIDIA NIM, OpenRouter, and Groq credentials.
  Card metadata stores the extensionless source filename plus the first root heading as document title (when present)
  and the chunk heading path as section topic;
  description embeddings prefix that heading metadata before the generated description. It packs
  larger-provider batches to a 45K-token input target and uses best-fit provider selection,
  falling back after quota or runtime failures. The dispatcher records the provider that actually
  produced each card alongside the selected model revision; legacy cards use the wrapper identity
  `sequential` and remain readable by API create retrieval;
  if no key is
  configured, imported-document ingestion fails with `missing_provider_key`; no shared server credential is used.
  `worker.py` is the separately
  deployed wakeable worker: PostgreSQL enqueue commits notify its dedicated listener,
  while bounded durable queue queries recover missed signals and scheduled retries; it claims jobs with a lease, checks source content against the queued checksum and verifies it again before publication, checkpoints
  extraction/chunks before paid derivation, resumes completed stages, uses database checksum
  checks before publish, retries classified transient failures up to three attempts, and treats
  provider authentication failures as terminal without fallback retries
  with bounded exponential backoff. Superseded jobs log both the detection stage and the
  observed cause, such as a trashed file, a changed source MIME type, changed bytes,
  or a newer database source checksum. A Drive 404 is recorded as not found or inaccessible
  because it does not prove deletion. Its distinct PostgreSQL role can read only
  source/job/derived-index data plus encrypted Google OAuth connections and the
  source owner's encrypted Groq and LlamaParse credentials required for Drive refresh,
  card generation, and PDF conversion.
  `services/retrieval.py`
  performs checksum-verified current-source PostgreSQL full-text/cosine hybrid retrieval for assistant grounding,
  with equal-weight combined-score sorting, a post-hybrid cosine gate for note-grounded Q&A, and
  a SQLite-safe lexical fallback
  for lightweight development and tests. Answer queries make an answer-only provider call before
  retrieval to extract title, section, and topics and select QA, topic, or broad-document retrieval;
  invalid or failed router calls use deterministic preprocessing. All answer requests preprocess
  query constraints, including explicit strategy requests from UI and MCP; explicit overrides skip
  the provider router while retaining extracted constraints. Workspace broad-document retrieval
  constrains authorized current sources by requested document name and metadata before ranking,
  keeping unrelated sources out of named-document answers. Workspace retrieval checks
  authorized current revisions before applying a final source cap of 16 for broad-document and
  topic-hybrid routes, or the configured retrieval limit for Q&A-hybrid; all routes retain the
  context-character budget. Topic ranking uses section and optional card metadata while retaining
  note chunks without cards. API workspace indexing and retrieval receive the
  same process-local encoder instance; the separate ingestion worker loads its own encoder.
  `services/retrieval_strategy.py` validates
  retrieval metadata constraints and selects broad-document, topic-hybrid, or Q&A-hybrid paths without
  duplicating retrieval, authorization, revision, or ranking behavior.
- `apps/api/src/ai_notes/services/mcp_knowledge.py` is an internal, transport-neutral
  notes-only answer boundary. It invokes the existing assistant/provider path and returns a
  deterministic no-evidence result if verified citations are unavailable. It defers assistant
  transcript writes so MCP answers are returned to the host without entering Drive conversation
  history. `mcp_add_sessions.py`
  stores exact host-supplied Add-to-Notes content only in an encrypted, owner/workspace-scoped,
  expiring session. The opaque browser capability is retained encrypted so the session can
  reproduce its usable fallback link; its hash remains the lookup key. Every `add_to_notes` tool
  invocation receives a fresh internal idempotency key, independent of the host request ID, so a
  repeated host call creates a separate session and proposal flow. The MCP
  answer-marker service records owner/workspace-scoped markers and
  content digests for grounded answers so Add-to-Notes can reject them. The host calls
  `add_to_notes` with supplied content; the tool returns proposals for a later review step.
  When its result is `proposal_ready` and includes `browser_url`, the host presents that exact
  URL as a clickable review link in the user-facing response.
  `add_to_notes.py` reads that content only for its owner, labels it as untrusted
  host-supplied data, extracts cleaned actionable content per item, and retains the original
  encrypted selection for the viewer and provenance only. Cleaned content is the only MCP content
  passed to chunking, embeddings, mapping, or proposal providers. Explicitly named notes resolve
  against the user's permission-filtered, non-trashed note list before proposal creation. Its
  extraction calls receive selected items and the shared instruction only, packed with the
  assistant's serialized-request token budget while reserving each batch's computed output cap.
  The desired output is derived from source characters as
  `max(1, ceil(ceil(characters / 4) * 0.4))` tokens; each batch reserves the greater of that estimate
  and 500 completion tokens, capped by the active provider's completion limit (so providers capped
  below 500 retain their lower cap). The same per-batch allowance is used for packing and generation.
  Sources whose individual desired output exceeds that limit are split into deterministic
  fragments before batching; batches are kept within the same aggregate output limit. Fragment
  responses are validated against their exact refs, then cleaned text and destinations are merged
  in original item order. The model receives the corresponding approximate character allowance at
  four characters per output token. MCP content, question, and answer fields have no individual
  20,000-character limit; selected content remains bounded to 20 items with no aggregate
  character ceiling, enforced both at input validation and encrypted-session validation.
  Structured results include separate actionable content and destination note names
  keyed to each item; they contain no note candidates or metadata. Destinations come only from the
  instruction, never from selected text. Explicit target IDs apply every selected item to each
  target and reject any extracted name assignment. Without IDs, named items retain normalized
  exact-name matching; ambiguous names fail, and missing named destinations create exact-title,
  approval-only proposals. Unnamed items are chunked from cleaned output and retrieved against
  permission-checked, non-trashed workspace note chunks. The existing 50/50 semantic and BM25 mapper
  assigns qualifying pairs at 0.70 or above. Mapped chunks are grouped by note. Only unmapped chunks
  go to a structured LLM routing call constrained to General or notes found through mapping; refs
  and destination IDs are validated server-side. Batch
  references are validated before assignments are merged in source order. It exposes no
  Drive write or approval-decision path. The MCP adapter is its only public entry point.
- `apps/api/src/ai_notes/mcp/server.py` is the Streamable HTTP adapter, enabled only by
  complete Auth0/MCP configuration. It accepts MCP requests only for the canonical endpoint Host
  header, preserving DNS-rebinding protection behind Caddy. `services/mcp_auth.py` validates Auth0 RS256/JWKS tokens or
  hash-only personal tokens, maps an Auth0 Action's namespaced verified email to an existing user/workspace, and never accepts
  user or workspace identity from a tool argument. It exposes grounded `ask_knowledge` plus
  proposal-only `add_to_notes`; grounded answers defer transcript writes, while the latter
  requires `notes:propose`, persists encrypted host-supplied content, filters Q&A-origin content
  and known grounded-answer digests,
  and never executes a Drive write. Proposal generation and review defer both user and assistant
  transcript messages; accepting a proposal writes its preview to the Drive conversation before
  any existing explicit, named, mapped, or routed note destination is checked against its live
  Drive revision and matching indexed extraction. Stale targets queue or observe durable ingestion
  and return a retry-later result with no approvals or review URL; all existing targets pass this
  barrier before proposal generation begins.
  linking that conversation to the resulting note. After the first successful approval, the original
  encrypted selected items referenced by the approved proposal are appended to the linked Drive
  conversation as separate user messages prefixed with their source labels. Conversation items with
  question/answer fields retain that exact pair in the transcript; missing or expired session content
  fails the approval transaction. Rejected items and confirmation replays do not append them.
  The public tool sequence is `add_to_notes` proposal creation,
  later `review_add_to_notes` editing and confirmation-token preparation, then
  `confirm_add_to_notes` token consumption and grouped approval/write processing. A host UI may
  render the returned proposals for review; no pre-call UI selection or confirmation is required
  by the tool. Add-to-Notes sessions expire 30 minutes after creation; expiration clears their
  encrypted selection and rejects pending linked approvals. The periodic `mcp_expiry_worker.py`
  performs cleanup through a dedicated column-limited database role: it reads only session IDs and
  deadlines, clears encrypted selections and confirmation hashes, and rejects linked pending approvals
  without reading content or proposal bodies. Its worker-specific projection keeps cleanup atomic;
  the API expiry path retains its owner-scoped ORM behavior. Approval listing, editing, confirmation, and direct group decisions also
  check the session deadline so a late web request cannot approve an expired proposal. `main.py`
  runs the mounted FastMCP session
  manager for the API lifespan. `routes/mcp_connections.py` is the website
  control plane for one-time personal-token display, listing, and revocation. `routes/mcp_review.py`
  is the review boundary for opaque Add-to-Notes browser capabilities: bearer-authenticated JSON
  APIs return selected content and grouped proposals only to the session owner, and the HTML fallback
  resolves a high-entropy capability stored only as a hash plus encrypted replay copy. The page
  requires origin-bound CSRF for proposal edits and decisions, checks expiry on every request, and
  emits no-store/CSP/frame protections without exposing a Drive-write action outside explicit review.
  Add proposals can select an existing top-level heading to append generated content, or enter a new
  heading; the same constrained edit is available in the mobile workspace through the assistant API.
  The MCP adapter also publishes a small `ui://`
  review resource as `text/html;profile=mcp-app` and advertises it on `add_to_notes` through the
  standard `_meta.ui.resourceUri` tool metadata, with the OpenAI output-template alias. It renders
  the same checkbox/edit/confirmation flow when
  a host supports MCP Apps;
  its proposal previews show readable Markdown and MathML text while the edit fields retain the source.
  Changed fields on selected MCP App proposals, including Add section choices, are saved before
  confirmation; a failed save stops the confirmation path. Workspace proposal previews, the MCP
  App, and the browser fallback parse Markdown with the same packaged JavaScript core and use the
  mirrored `proposal-presentation-core.js` for section matching, before/after comparisons, and
  fallback summary copy. Replace previews and approval normalize a matching leading target heading
  in patch content so the resulting section has one heading. Update grounding reads the live authorized Drive Markdown/UTF-8 note and
  requires its revision to match the latest indexed NoteVersion; normalized extraction remains for
  retrieval only. Update proposals resolve heading paths uniquely against that raw note before
  approval; unresolved paths retain their retrieved excerpt as flat evidence, and any
  resulting text edit still requires a unique exact anchor in the current raw note. Update drafting
  rejects registry-only evidence before making a provider call.
  Flat-note patches carry a unique exact `text_anchor` before span and an after-content value. Approval
  checks the stored Drive revision again; structural patches may rebase only when their unique target
  remains unchanged, while text anchors require the original revision and exact span. The MCP App
  compares stored `before.content` with the proposed patch. The
  browser pages build text-only DOM nodes, while the workspace maps shared results to React. Native
  proposal previews retain the plain-text fallback.
  The secure browser route remains the fallback and uses the opaque browser capability in its URL,
  so the originating invocation can return a usable link. Service-level idempotency still reuses
  proposals when the same internal key is retried, though each host invocation gets a fresh key.
  The route requires the capability, CSRF validation,
  and an unexpired session. An explicit review action mints a hash-only,
  single-use confirmation token tied to the exact reviewed and selected approval IDs;
  `confirm_add_to_notes` consumes only that token and stored identifiers before delegating grouped
  writes and confirmed unchecked rejections to the existing approval service. MCP tool logs record
  tool, outcome, stage, and correlation ID; after principal resolution they include household ID
  and normalized actor email. Pre-authentication events use system scope. Unexpected failures retain
  stack frames without exception text, and tool inputs, outputs, and credentials are excluded.
  `main.py` registers the SDK's protected-resource metadata route in the FastAPI host before its
  root FastMCP mount, advertising both `notes:read` and `notes:propose`; FastMCP token validation
  still requires only `notes:read`, while proposal tools enforce `notes:propose` themselves.
  Complete pending
  update-note groups are required; stale conflicts return a replayable, privacy-safe MCP result.
  Selected create proposal titles use the same workspace validation as note creation before the durable
  approval execution claim; unsupported slash or NUL characters leave the proposal pending for correction.
- `apps/api/src/ai_notes/services/retention.py` selects stale derived extractions
  only after a newer source revision has remained successfully indexed through
  the configured grace period. `retention_worker.py` runs it separately with a
  limited database role; it has no Drive/OAuth access and retains its activity
  records for seven days.
- `apps/api/src/ai_notes/local_lab.py` is a development-only, no-Drive/no-database
  command-line harness. It reuses production extraction, chunking, embedding, the best-fit
  Gemini → NVIDIA NIM → OpenRouter → Groq chunk-card fallback, persisted local quota reservations
  that survive restarts, dynamically packed input-plus-output card payloads, router-selected retrieval without exposing index metadata to the router, optional create-source-path filtering, bounded create-draft merging,
  and SQLite-style hybrid update retrieval for local HTML/CSV reports. Its local chunk metadata
  now mirrors production card metadata: `document_title` is the extensionless filename plus the
  first root heading when present, and `section_topic` is the complete heading path. Its optional `--skip-cards`
  mode uses heading labels and supporting evidence without LLM card calls; the default policy
  uses topic-aware hybrid ranking;
  it can write approval-style
  best-fit multi-provider note proposals to local Markdown only after explicit apply. It injects
  configured local provider keys only into each approved in-memory request, so keys never enter
  approval artifacts or logs. Before each approved call it writes the complete request payload to
  `.local/llm_api_content.json`; immediately after each provider reply it writes the raw response
  (including schema failures) to `.local/llm_api_response.json`, and appends both events to
  `.local/llm_api_transcript.jsonl`. It streams privacy-safe,
  stage-level local-ingestion progress to the console (source name,
  stage, counts, and duration only) and intentionally excludes
  Drive, workspace `RULES.md` loading, durable approvals, and revision-conflict handling.
  Its `evaluate` action runs the frozen retrieval/router CSV against an existing knowledge base
  and chunk catalog without ingestion or source reprocessing. It sends bounded, approval-gated
  LLM router batches with available document-title context, accepts metadata filters on any retrieval
  route, isolates provider/validation/retrieval failures per case, then writes a separate metrics CSV
  and optional debugger HTML.
  Its opt-in `inspect-db-retrieval` action is a separate database-backed diagnostic: it requires
  an explicit inspection database URL, workspace, prompt, and viewer identity or operator mode;
  it enforces a read-only transaction and returns bounded current-revision evidence. All three
  strategies use `RetrievalService.retrieve_workspace` without attachment IDs; broad-document
  inspection also preprocesses title and metadata constraints and filters current workspace rows
  before ranking. Explicitly selected attachments use `CardContextBuilder` for broad-document
  and topic-hybrid. The opt-in `--auto-route` preprocesses prompt intent deterministically,
  retrieves workspace rows through that same scoped service, then ranks the bounded candidates
  by requested title and topic matches. Its JSON report includes the
  chosen intent route, topics, and title. Topic-hybrid explicit attachment inspection needs an
  already-present local embedding model and never downloads one. The report cannot recheck live
  Drive freshness. To inspect the compose database, run the CLI in the API container or use an
  explicitly configured reachable database endpoint; the compose database is internal to its
  network by default.
- `apps/api/src/ai_notes/inspect_db_retrieval.py` owns the opt-in inspector's read-only database
  transaction, workspace/viewer or operator scoping, route-specific service calls, and bounded
  result serialization. It never creates index rows.
  `evaluation/retrieval_evaluation.py` evaluates a frozen CSV against a previously
  generated local `knowledge-base.json` without source re-ingestion or LLM/provider calls. It routes
  create-note evaluation cases through the topic-aware hybrid ranker, which combines semantic ranking
  with persisted topic and card metadata;
  Q&A/search cases use the production-equivalent bounded hybrid ranker, with
  optional experiment-only cosine gates before or after rank fusion,
  then records retrieved, missing,
  and extra chunk IDs in CSV output. Its optional static HTML debugger embeds candidate and chunk
  cosine scores for every evaluation prompt, with green retrieved-expected, red missing-expected,
  and brown extra-chunk boundaries. `evaluation/router_retrieval_evaluation.py` validates the
  frozen router dataset, runs `qa_hybrid`, `broad_document`, or `topic_hybrid` by row,
  applies approval-gated LLM router batches or replays validated decisions from the local response
  JSON/transcript, and records
  retrieval precision/recall, the actual `retrieval_pipeline_taken`, plus router accuracy without
  changing the gold CSV. Its QA-hybrid, broad-document, and topic-hybrid evaluation paths use
  the production cross-encoder reranker where configured; QA reranks its combined-score top-8 candidates with
  card metadata and a knee-gap cutoff. Broad-document retrieval reranks all metadata-matched
  non-boilerplate candidates without the create-evidence retention fraction cap.
  `evaluation/update_evaluation.py` evaluates the update golden JSON through the local lab using
  production `map_update_chunks` deterministically. It reports source-to-note mapping and unmapped
  set matches only; update proposal and unmapped-action LLM quality are evaluated separately.
  Results are written separately from the immutable gold dataset.
  `evaluation/mcp_update_evaluation.py` validates MCP-shaped conversation gold cases and
  packs complete cases against provider input plus completion capacity before calling the
  typed MCP evaluation route through `BestFitGenerativeAiProvider`. Results are written to a
  separate JSON file; this local path does not use production MCP authentication, database,
  or Drive services.
  It reuses one LlamaParse client across its sequential PDF sources, and its
  report renders ranked candidate chunks and includes
  per-source stage timings, total ingestion duration, and a reusable local knowledge-base
  index containing its chunks and vectors.
  Successful PDF OCR results are persisted immediately as a content-addressed local
  cache, so later embedding or card-generation failures can retry without another OCR call.
  Successful chunk cards are likewise cached individually by content and model input rather
  than location-specific chunk IDs, so a retry or moved unchanged source resumes from the
  first uncached paid call. Before every uncached LLM request it writes request content (never
  credentials) to `.local/llm_api_content.json` and waits for `y` approval; it writes the raw
  provider response plus a validation success/error judgment to the local-only
  `.local/llm_api_response.json` immediately after each provider reply and validation outcome,
  never to logs. It also writes content-free card-candidate and per-request packing decisions
  (provider, model, operation, token estimates, reservations, limits, and rejection reasons) to
  `.local/chunk_card_packing.json`, including local Q&A, create, update, and merge calls that
  reuse a knowledge base.
  Best-fit fallback attempts retain their
  provider, model, raw reply, and validation outcome, so a declined later approval cannot
  hide an earlier response. The local process
  waits with backoff and retries card, proposal, or proposal-validation failures until the operator stops it; chunk
  descriptions, importance, and coverage roles are included in `chunks.csv` rather than a
  separate card-description CSV.
- `apps/api/src/ai_notes/services/onboarding.py` orchestrates sign-in, encrypted
  connection updates, token refresh, root conflicts, creation, and disconnect.
  `services/workspace.py` enforces lifecycle behavior, personal isolation, role-gated
  global knowledge, folder inheritance, organization ownership, relationships, and direct
  Drive `RULES.md` reads without rule inheritance or resolution. Citation attachment reads reuse
  its workspace and personal ownership checks, refresh Drive metadata, and return extraction text
  only when the stored extraction matches the current Drive revision. The notes list contains only
  app-created notes. Every user-origin Drive file, including synced Google Docs, Markdown, and plain
  text, is an attachment; imported-note history and associations migrate to attachment-scoped records.
- `apps/api/src/ai_notes/services/assistant_routes.py` defines the small set of typed
  assistant operations. `services/assistant.py` routes all read-only requests through Q&A
  (including requests to summarize or identify tasks), and accepts only explicit `/create` and `/update`
  commands for note changes, supplying a safe default instruction when their prompt is
  blank; the mobile UI lets users select up to ten sources and may leave update targets empty;
  `/update` retrieves workspace-wide, permission-checked note-section candidates using a 50/50
  semantic and lexical score, filters at `0.75` without a count limit, and resolves one or
  more target notes. When retrieved canonical child paths are covered by a retrieved ancestor
  path in the same note, the child source keeps its path and mapped document evidence while
  omitting repeated canonical note text. Source chunks map to target chunks at a combined score
  of at least `0.70`, while
  section-level source provenance is persisted on note versions to prevent reuse. Image-bearing
  updates are rejected. Live assistant POST streams receive a per-request progress callback and
  queue, so concurrent Q&A, Create, and Update requests cannot mix events. Only approved stage labels
  and completed/total Update proposal counts are sent; JSON request responses and replay guards remain
  available;
  `/create` accepts indexed supported attachments (PDF, Markdown, and plain text) while
  keeping app-created notes out of create-source selection;
  destinations stored with their approval. Approval listing remains workspace-scoped and returns
  only pending requests. The
  mobile client defaults to Q&A for read-only requests; Create and Update are explicit command
  flows selected from the composer.
  It loads selected Drive notes, reads the direct `RULES.md` for their folder (or the `AI Notes`
  root when selected sources span folders), and uses
  the best-fit configured provider with the requesting user's personal key to produce section patches, persists AI audit records, validates
  citations/proposals, and creates separately approvable proposals per changed section. Update
  evidence is packed by serialized request capacity; oversized section evidence continues across
  sequential calls, carrying the full latest patch draft, validating each response, and unioning
  original citations into one final patch for that section. The Update route has no aggregate
  character-count rejection; other route limits remain in force.
  `services/user_ai_preferences.py` validates one non-secret, versioned JSON
  preference object per user: model allowlists and the LlamaParse Parse v2 OCR
  tier (default `fast`). Credentials remain encrypted in `AiProviderCredential`.
  `/create` requires indexed supported attachment knowledge. Its router receives only the request:
  `/update` accepts indexed non-image documents as supporting sources and routes selected document
  retrieval through the shared broad-document/topic-hybrid classifier. Broad-document retrieval
  selects current-revision attachment cards and passes all selected chunks to each authorized
  target: mapped chunks are grouped with matching sections and unmapped chunks remain separate update
  context. Explicitly selected targets can receive an Add proposal even when no document chunk maps
  to an existing section; without explicit targets, at least one mapping is required. Topic-hybrid
  keeps all prompt-matched chunks at a hybrid score of at least `0.75`, with the
  existing all-current-core/supporting fallback. With no selected documents,
  update target retrieval is unchanged.
  Document chunks retrieve workspace note candidates at a hybrid score of at least `0.70`
  without a count limit; explicitly selected note IDs restrict that
  candidate set. With no selected documents, the prompt retrieves workspace note sections at `0.75`
  or above, and explicit note IDs restrict the final targets. Each resolved target gets a separately
  approvable proposal; a no-match result returns a clear error without creating a General proposal.
  Document chunks also retrieve sections from each resolved target note, including sections missed
  by prompt-only candidate retrieval. It then inverts qualifying document-to-note matches into
  note-section groups, and packs those indivisible groups into bounded provider calls.
  Each provider-visible group contains the source note section heading/path and content followed
  by mapped document chunks; mapping scores remain internal retrieval metadata. Unmapped source
  chunks are separate update context sources for bounded provider packing. MCP Add-to-Notes chunks cleaned extraction output for mapping and
  provider evidence; original selected content remains encrypted for viewer display and provenance.
  Explicit target IDs remain authoritative. Unnamed items without explicit targets search
  permission-checked, non-trashed workspace note chunks, group mapped evidence by note, and route
  only unmatched cleaned chunks to General or a note found through mapping. Structured assignments
  are checked against exact chunk refs and the destination allowlist. Explicitly selected MCP content follows the same evidence mapping;
  a selected pending draft remains separate authoring context, while ordinary prior chat history
  is not implicitly loaded for updates. Its update mapper enriches
  document text with persisted chunk-card descriptions and topics before sending the paired
  evidence to the provider. Add-to-Notes accepts mandatory origins, balanced question/answer
  items, and an optional instruction; a typed extraction call processes selected items in
  token-aware batches with the shared instruction, returning one separately keyed actionable result
  and a list of instruction-driven destination names per item, without note candidates or metadata. The
  extraction stage requests 40% of estimated source tokens, bounded by the provider completion
  cap. Oversized items are split into stable fragments and batches remain within aggregate output
  and serialized-input capacity. Provider instructions give the corresponding approximate output
  character allowance at four characters per token. Each batch's references are checked against
  its fragments, then cleaned text and destinations are merged back into source order. Explicit
  target IDs receive all cleaned items and reject any extracted
  destination assignment. Otherwise, named items retain exact-name and create behavior; one item can
  belong to multiple named groups. Unnamed cleaned items are chunked and mapped across authorized,
  non-trashed workspace note chunks. Accepted mappings use the existing 50/50 semantic+BM25 score
  threshold of 0.70 and are grouped by note. A structured LLM routes only unmatched chunks to
  General or a note found through mapping, with refs and allowed destinations validated server-side.
  Original selected content remains encrypted for side-by-side viewer display and provenance and
  does not enter chunking or update provider context. Each proposal receives only its destination's
  cleaned evidence and retains the original host source references. Existing
  names require a unique normalized exact match among permission-filtered, non-trashed notes;
  ambiguous matches fail, and missing names use the exact-name approval-required create path. For
  each explicitly named existing note, the mapper compares that group's cleaned chunks with the note's current chunks
  using a 50/50 semantic and lexical score, maps matches at 0.70 or above, and keeps unmapped chunks
  as context only within that destination's proposal. Pending UI UPDATE conversation content is
  staged in PostgreSQL; approved content is persisted in marked per-note Drive companion files.
  A successful approved create or update adds a deduplicated note-to-conversation
  provenance link; rejected, conflicted, and recovery-required proposals add no link. Authorized
  note-viewer reads expose linked conversations as cards and their messages, regardless of which
  authorized user authored the conversation, without adding conversation content to note-list
  responses.
  All requests extract up to five topics or section names. Broad-document retrieval uses those
  values as a soft lexical filter over card topics, section topics, and document-title candidates.
  The experimental topic path takes the top 20 generated-card-topic lexical matches and
  top 20 semantic matches, combines semantic and lexical scores, applies cross-encoder thresholding,
  and sends at most 10 chunks. Chunk cards persist up to five answerable topics each and
  separate filename/root-heading document-title candidates for topic-aware ranking.
  If no evidence qualifies, it suppresses the create proposal
  rather than sending unrelated evidence. Evidence is packed from the serialized create request into
  the full set of selected attachment revisions, rather than the preliminary eight-result Q&A
  retrieval, and then
  token-bounded Groq drafts, reserving completion and safety tokens; a one-batch create keeps its
  direct path, while oversized creates draft sections in stable source order. A continued section
  carries only its unfinished generated draft, its original refs, and new raw evidence; completed
  sections and prior raw chunks are omitted from subsequent calls. Sections are appended
  deterministically into one cited proposal without a final merge call; an unindexed
  selection queues or observes background ingestion and delays the proposal.
  It executes approved operations with revision checks. An Add patch appends under its selected
  heading when it already exists, resolving `Parent > Child` against Markdown heading ancestry;
  otherwise it creates the missing heading under an existing parent or at the top level. Stale section-patch updates
  rebase only when each target section snapshot is unchanged, including an existing Add destination.
  Add appends union the section's existing provenance references with the new patch references;
  full-document or overlapping updates require a fresh proposal.
  Every non-general assistant request keeps its immutable safety, grounding, approval, and output
  contract. For note creation and updates, the current user request controls authoring scope,
  format, tone, and detail; the selected `RULES.md` text acts as a preference when it does not
  conflict. No folder ancestry is searched and no rules are merged or resolved. Create-specific
  default authoring guidance is supplied only when a create action
  has neither a user request nor any `RULES.md` instruction, rather than
  competing with a supplied instruction;
  sources and conversation remain explicitly untrusted user-message reference data.
  General-answer prompts omit note sources and `RULES.md`, use a dedicated
  general-knowledge, answer-only system prompt, and include the four latest
  ask/general exchanges. General responses may contain model-provided HTTPS
  web citations; these are stored with the AI run, marked unverified, and
  rendered as external links. Source-grounded answers, create proposals, update
  proposals, and combined answers each use a least-privileged route-specific
  system prompt; create/update prompts include only the immediately prior
  compatible create/update exchange.
  Before saving a generated create proposal, the shared persistence path replaces `/` with ` - `,
  removes NUL, collapses whitespace, and falls back to `Untitled note`; it preserves a generated
  `.md` suffix and updates the leading `#` heading only when that heading exactly matches the
  generated title or its `.md` stem. Explicit requested titles are kept exact and validated before
  proposal persistence. Approval-time title validation remains a guard for edited or legacy proposals.
  Interrupted executions are recovered to an explicit safe-dismiss state rather
  than replayed automatically.
- `apps/api/src/ai_notes/integrations/google_oauth.py` and `google_drive.py` are
  the Google provider adapters. New app-created notes are native Google Docs;
  Markdown headings are mapped to Docs heading styles so the Docs outline is available,
  generated `Sources: chunk-*` citation lines are removed from app-created note bodies
  before the Drive write while structured source provenance is retained, then documents
  are reconstructed as Markdown for the existing editor and ingestion boundary.
  `services/conversation_store.py` serializes assistant transcripts as marked JSON
  companion files in the note's Drive scope. The authenticated note authorization check
  runs before reads; the existing stored Google connection is reused, with no new OAuth
  flow. Marked companion files are excluded from sync, import, re-index, retry, worker,
  chunk, embedding, and retrieval paths.
  The periodic `conversation_cleanup_worker.py` examines aged pending database
  transcripts and legacy transient conversation files in workspace Drive roots.
  It clears eligible database content and trashes only marker-identified files whose
  conversations have no note or workspace-item links and whose proposals are
  all rejected, no run remains active, and the matching Drive file's modification
  time is past the grace period. Its Drive listing reads every page; missing,
  ambiguous, or recent files log a skip reason. Cleanup and assistant reuse
  lock the conversation row so a new run cannot race the trash decision.
  `deploy/postgres-conversation-cleanup-role.sql` grants this worker only the
  columns needed for eligibility, owner OAuth token refresh, and soft deletion.
  The local launch entry reads `.env.conversation-cleanup.debug`; set its
  `AI_NOTES_DATABASE_URL` to the dedicated role's PostgreSQL URL and include
  the existing Google OAuth and token encryption settings.
  `generative_ai.py` provides the model-independent contract, shared OpenAI-compatible structured
  assistant adapter, and best-fit dispatcher for Groq, NVIDIA NIM, OpenRouter, and Gemini.
  `langchain_models.py` and `langchain_provider.py` provide the request-scoped LangChain transport
  for that same contract. It creates a model per credential-bearing attempt, enforces the configured
  route-specific structured-output strategy, disables reasoning for structured NVIDIA NIM and OpenRouter
  routes, and retains provider finish metadata for audit diagnosis. It classifies OpenAI's
  `LengthFinishReasonError` before LangChain can return its raw response as `provider_truncated`,
  preserving only the `length` finish reason and integer usage totals for BestFit fallback and the
  household-scoped run log; transport timeouts, including LangChain-wrapped timeout exceptions,
  retain the safe `provider_timeout` reason through BestFit fallback logs; the general-answer route leaves
  provider reasoning enabled;
  it declares explicit vision capability while the existing dispatcher continues to own model selection, quota, and
  fallback. Every
  assistant request includes one minimal, route-specific answer, create, or update JSON template,
  omitting irrelevant null fields and unrelated operation shapes, while rule, topic, and
  chunk-card calls each include their own exact output structure. It
  filters by encrypted per-user credentials, user-enabled model allowlists, and required capabilities, chooses the smallest
  model-specific context/quota capacity that fits, and falls back after bounded provider/model failures. Exact
  context windows are configured by `provider:model`, with conservative provider defaults for unlisted models. Failed models
  receive an in-memory 20-second-per-failure cooldown, capped at 60 seconds. Before each synchronous
  personal-key request, the API uses a PostgreSQL ledger keyed by provider and a server-HMAC
  credential fingerprint to reserve minute/day token and request quota, reconcile actual token usage, and preserve provider-level
  cooldowns across API restarts and replicas; plaintext keys are never persisted in that ledger. It records
  the selected provider, model, estimate, and fallback count. `ai_credentials.py`
  encrypts all personal provider keys; no shared server fallback is configured.
- Production LLM debugging is opt-in (`AI_NOTES_LLM_AUDIT_ENABLED`): assistant provider attempts
  store credential-sanitized request and raw response bodies only in encrypted, workspace-scoped,
  seven-day audit records. They are never emitted to application logs; allowlisted internal users
  can retrieve only their current workspace's records, and each retrieval emits a privacy-safe
  access event.
- `packages/ai_kit/` is an independently installable Python package
  containing application-neutral document extraction/chunking, configuration,
  OpenAI-compatible JSON chat transport with bounded model fallback, and local
  sentence-transformer loading.
  It has no FastAPI, SQLAlchemy, Google Drive, or AI Notes domain dependency;
  the API integration owns note prompts and proposal validation.
- `apps/api/alembic/` contains the migration environment, onboarding schema, and
  complete MVP persistence migration. Local SQLite may auto-create tables;
  deployed PostgreSQL uses Alembic. Production Compose runs a one-time `migrate`
  service after PostgreSQL is healthy, before API and worker startup. The VM
  controller also runs it before an API-only restart.
- `apps/api/src/ai_notes/api/routes/health.py` exposes service readiness and the
  canonical MCP endpoint only when MCP is enabled and fully configured, without
  touching user data or external services.
- `apps/api/tests/` verifies health, request correlation, encrypted credentials,
  onboarding, persistence, Drive-backed lifecycle/sync, folder/link operations,
  direct `RULES.md` prompt loading, explicit assistant commands, grounded citations, and
  approval execution without Drive mirror tables.

### Frontend files

- `apps/mobile/package.json` and `package-lock.json` pin the Expo SDK, React
  Native, web runtime, Router, checks, and repeatable npm dependency graph.
- `apps/mobile/app.json` holds cross-platform Expo metadata and native settings;
  `tsconfig.json` and `eslint.config.js` enforce strict types and Expo linting.
- `apps/mobile/AGENTS.md` contains SDK-specific contribution rules inherited
  from the official Expo template. `LICENSE` retains the template license.
- `apps/mobile/src/app/_layout.tsx` is the Expo Router root and provides native
  safe-area context plus a reduced-motion-aware transition policy for every visible
  route push and pop. OAuth callback handling remains instantaneous; transition
  policy lives in `src/navigation/transitions.ts`, and `use-reduced-motion.ts` tracks
  the platform setting and updates it when the preference changes.
- `apps/mobile/src/app/index.tsx` is the current home route. It renders the combined
  signed-out login hero with the Drive CTA and workflow cards, replaces that surface with
  the connected workspace and retained notification control after Drive setup succeeds,
  fades deliberate signed-out and connected surface changes when platform motion is allowed,
  and leaves initial restoration and loading/status changes immediate,
  offers local sign-out that clears the application session and notification state without
  revoking the stored Google Drive connection, deduplicates the page-load health check, and
  performs a fresh health call only when the user selects Retry.
- `apps/mobile/src/app/keys.tsx` is the authenticated key-management route opened beside
  Sync Drive. It restores the session token from platform-secure storage and hosts the focused
  provider, LlamaParse credential, model-selection, and OCR-tier preference screen. It also
  loads the public health response to show MCP setup only when a canonical endpoint is available.
- `apps/mobile/src/api/client.ts` is the only network boundary. Feature code
  should use typed functions from this module instead of calling `fetch` directly;
  it returns typed, approved public API errors with their safe code and request ID.
- `apps/mobile/src/notification-model.ts` maps safe public and transport errors to
  approved user copy, and deduplicates persistent notifications without importing
  any platform UI. `notifications.tsx` provides the shared web/mobile toast,
  notification button, unread count, and accessible notification panel.
- `apps/mobile/src/auth/use-google-onboarding.ts` runs Google authorization-code
  PKCE, exchanges the result through FastAPI, resumes sessions, and provisions
  the Drive root. OAuth requests offline access and incrementally granted scopes
  without forcing a repeated consent prompt. `google-oauth-config.ts` owns those
  authorization parameters. `session-storage.ts` uses native secure storage and web
  session-only storage for the application token.
- `apps/mobile/src/components/StatusCard.tsx` presents API availability as a compact
  status control with accessible text and a retry action when unavailable, shared by mobile and web.
- `apps/mobile/src/components/WorkspacePanel.tsx` provides note selection for assistant grounding,
  manual sync, extraction status/re-index controls,
  an operational summary, selected-source or workspace-grounded assistant and approval controls for an
  authenticated workspace. Completed workspace actions use the shared top-right success toast, while
  progress and blocking guidance remains inline. The main workspace keeps the editor and assistant uncluttered while `Show notes` and
  `Show documents` open their respective lists in reduced-motion-aware page modals; the full note reader
  and citation viewer use the same policy. `Show notes` exposes note re-index controls, while the assistant `+` menu
  offers multi-note selection separately from attaching indexed documents; both share a ten-source
  cap whose combined count is shown in the composer and selection panels.
  Pending create and update proposals share checkbox selection, optional
  editing, and explicit confirmation that applies selected proposals while rejecting unchecked
  proposals. Clear group confirms rejection of every pending proposal and uses a database-only
  group decision without writing to Drive. If that decision returns 409, the client reloads approvals
  and asks the user to review the current group and confirm again; it never retries automatically. Add edits can append under a selected existing section or create a new heading, while
  Replace edits preserve whole-section replacement. Each update-note group writes once with revision checks.
  The assistant composer
  supports an explicit Enter send button with a synchronous in-flight lock and a per-submission
  idempotency key. Its Notes panel uses passive rows with an explicit Re-index action, while
  Choose note toggles multiple notes without closing the panel; the `+` picker also toggles indexed
  Drive documents without closing its panel. Selected note and document chips are removable in the
  composer, and selected source IDs are sent with compatible assistant requests. Create uses its
  selected documents only; the most recently selected note is the deterministic target for Add
  answer. Update retrieves matching workspace targets from the prompt or selected documents, with
  selected note IDs restricting the target set. Q&A answers remain read-only in the composer;
  Drive-backed citation taps open a
  separate read-only Markdown viewer through note or attachment IDs, with pending, unavailable,
  unsupported, and failed states. Web citations continue to open externally. Note changes use the explicit Update
  flow and its visible prompt; assistant requests use authenticated POST SSE and show live backend
  milestones in the composer, including multi-note Update proposal counts. The client ignores unknown
  progress labels and requires a terminal result event; candidate retrieval and other long actions
  continue to show contextual progress.
  Pending proposal approvals render below the Q&A, Create, and Update controls, before the connector
  setup. When the health response publishes a canonical MCP URL, the same Assistant section renders
  `McpSetupCard` beside the composer with Claude and ChatGPT setup actions plus a copyable URL;
  Key settings does not duplicate connector setup.
  Note rows open a full-viewport Markdown reader with local loading/error states and stale-response protection. Its header places Open conversations beside Close, with long titles shrinking and truncating to keep both actions visible; the conversation control does not appear in the note content. Approved linked conversations are accessed from an explicit right-anchored drawer; opening a card expands its messages inline, with at most one card expanded at a time.
  Create note opens an editable title/body draft. Upload supported file sends Markdown or plain-text bytes to an authenticated transient extraction endpoint; native formats are UTF-8 validated while preserving their original Markdown line breaks, and  Extraction returns text without writing to Drive, the database, or the index. The user can review and edit the draft, cancel it, or explicitly create a note; only explicit creation persists a Drive note and queues its own indexing. A canceled draft leaves no uploaded source item.
  Read-only assistant answers and proposal previews and comparisons
  display Markdown as readable text; proposal editors retain the original Markdown.
  Trash actions are not exposed in the workspace UI. Drive revision history/revert and
  trashed-note restore are not part of the product surface.
- `apps/mobile/src/components/workspace-library.ts` centralizes the labels used
  by the notes panel and the separate indexed-document attachment action. The composer exposes
  three flows: Q&A (the default), Create, and Update; legacy Notes, General, and Combined mode
  controls are not rendered. The active flow is shown with the primary control styling; Create
  uses the documents already attached in the composer rather than destination or source panels.
  Update may use selected notes as target restrictions or resolve matching workspace notes when no
  note target is selected; Create uses the backend default destination.
  Selected documents appear as removable chips inside the composer above the prompt, and assistant
  progress/completion copy is delivered through the shared notification surface.
- `apps/mobile/src/components/KeyConfigurationPanel.tsx` manages personal provider and
  LlamaParse keys. Each secret is entered beside its Save action, encrypted through the typed
  API boundary, and represented in the workspace only by a configured/not-configured status.
  It also owns enabled-model and OCR-tier preferences so all AI configuration stays together.
- `apps/mobile/src/components/McpSetupCard.tsx` shows Claude and ChatGPT connector setup actions,
  the selectable canonical MCP URL, and cross-platform URL copying when MCP is configured.
  `mcp-setup.ts` constructs the encoded Claude connector link.
- `apps/mobile/src/components/IngestionInspectorPanel.tsx` is an allowlisted support UI for
  attachment ingestion jobs, extraction/chunk/embedding metadata, and bounded readable chunk previews.
- `apps/mobile/src/components/markdown-text.ts` provides the native-safe plain-text fallback;
  `MarkdownText.tsx` uses react-markdown, remark-math, and rehype-katex on web for Markdown and LaTeX.
- `apps/api/src/ai_notes/static/proposal-markdown-core.js` parses proposal Markdown for the
  MCP App and secure browser review; `services/proposal_markdown.py` reads it for inlining under
  the secure page CSP. `apps/mobile/src/proposal-markdown/proposal-markdown-core.js` carries the
  same dependency-free parser inside the Vercel mobile project root; its focused test enforces
  byte-for-byte parity with the API asset. `ProposalMarkdown.tsx` maps safe nodes to React, while
  the API review pages use the DOM adapter. `apps/mobile/metro.config.js` allows monorepo imports.
- `apps/api/src/ai_notes/static/proposal-presentation-core.js` and its mobile-root mirror provide
  dependency-free section matching, comparison results, and proposal summary copy. The API packages
  its copy for both review pages; `proposal-preview.ts` adapts it for WorkspacePanel, and a parity
  test keeps both deployable files identical.
- `apps/mobile/src/components/InternalToolsPanel.tsx` groups operational logs, ingestion inspection,
  and allowlisted Docker maintenance behind mobile-friendly internal-tool tabs; each list uses
  bounded server-side pagination, including per-document ingestion chunks.
- `apps/mobile/src/theme.ts` contains reusable color and spacing tokens.
- `apps/mobile/tests/` covers client behavior and important rendered states.
- `apps/mobile/assets/` contains the generated application, splash, adaptive
  Android, monochrome, and web favicon PNG assets referenced by `app.json`.
- `apps/mobile/.env.example` documents the public API URL expected at build
  time; `.gitignore` excludes Expo output, local secrets, and native builds.

### Root and documentation files

- `AGENTS.md` defines project execution and verification rules. It is project
  guidance rather than shipped runtime code.
- `.editorconfig` and `.gitignore` keep formatting consistent and exclude local
  environments, caches, build artifacts, and secrets.
- `README.md` contains the runnable local setup. `docs/PLANNING.md` defines the
  product scope and ordered milestones; this document maps implemented flow.
- `docs/MCP_VM_TESTING.md` provides the staged deployment, Auth0 connection,
  read-only MCP smoke-test, isolation-check, evidence, and disable procedure.

## Runtime Boundaries

The Expo client is a replaceable delivery layer. FastAPI owns validation and
orchestration; application services own business rules; PostgreSQL owns
application data and encrypted connections; Google Drive remains canonical for
user-visible content and Drive metadata. The application does not maintain a
local Drive file/folder mirror: it stores stable IDs, policy metadata, and a
small cached display/reconciliation snapshot for notes and attachments. Workspace
open/refresh reads that snapshot without a Drive call; explicit Sync Drive refreshes immediately.
Drive change notifications are coalesced for five minutes by the dedicated scheduler, which records
the captured watermark only after successful reconciliation and preserves later arrivals for a follow-up.
Provider-specific Google
code stays behind gateway contracts. Shared model transport and embedding
primitives come from `ai_kit`; AI Notes wraps them with its own prompts, schemas,
permissions, audit records, and approvals.
Sync fetches active and trashed metadata and traverses nested folders even when
a folder is trashed. It treats every descendant of a trashed folder as trashed,
marks known notes and attachments deleted, and never imports unseen descendants
until the folder is restored. Counts and queues include only effectively active
items; restoring a folder clears deletion for known descendants and imports new
active descendants. Sync creates notes only for app-created files; every other supported file is
registered as an attachment, including native Google Docs, Markdown, and plain text. The migration
promotes previously synced non-app-created notes while retaining source, extraction, job, chunk,
embedding, card, relationship, and provenance IDs.
Note content updates write to Drive and cache its revision without inserting a NoteVersion.
A subsequent Drive sync or note read records and queues the new revision for indexing;
until then, the latest indexed revision remains behind the live Drive revision.

## Application State Flow

The current implementation indexes native text plus LlamaParse PDF Markdown
into citation-aware, heading-aware chunks, persists local BGE Small
embeddings when the bundled local model is available, generates revision-scoped heading-aware cards
through the best-fit Gemini/NVIDIA NIM/OpenRouter/Groq fallback from each chunk's scoped heading
path and complete sections, dynamically packing requests from their serialized prompt and configured quota with 400-character card descriptions
and a per-card completion cap, and uses hybrid retrieval
for current selected sources or workspace-wide indexed revisions. Workspace results
are re-checked through Drive-backed access before becoming model context. Attachment
citations preserve their Drive identity; PDF page-level citation mapping remains deferred. The
assistant response deduplicates read-answer citations by Drive document identity, typed
note/attachment identity, or normalized web URL while proposal source refs remain chunk-level.
When an OpenAI-compatible client raises `LengthFinishReasonError` before LangChain returns its raw
response, the provider adapter records the safe `length` finish reason, classifies the attempt as
`provider_truncated`, and lets BestFit continue to the next eligible provider. HTTP 200 responses
that fail structured parsing are classified as `invalid_structured_response`, so they also enter
bounded fallback. The assistant logs each attempt's disposition and safe reason with household ID,
normalized actor email, and run ID, then records the selected provider, model, and fallback count
after success; provider response content and credentials stay out of application logs. MCP
`add_to_notes` target extraction runs before an assistant run is created, so its dispatcher logs
carry household ID, normalized actor email, and a generated operation ID instead of a run ID.
Dispatcher events include disposition, safe provider reason, and available status/finish metadata;
raw response content is retained only when the local capture flag is explicitly enabled.
Create-note evidence batches use the smaller of the configured request target and the active
chat adapter's context-window/per-minute-token capacity, reserving a default of 300 completion tokens per
grounded source chunk and a 512-token safety margin. Input estimates serialize the same route-specific
system and user messages sent to providers, including optional default CREATE guidance. Each CREATE batch
also holds its requested output within the 16,384-token ceiling (54 source chunks at the default reserve); update batching remains governed
by its serialized input budget. Oversized creates group sources by document revision and section path,
then draft groups in stable first-seen order. A continuation sends the unfinished generated section as a synthetic grounding
source with its original refs and only the next raw chunk batch; its serialized request budget includes
the carried draft, and output reserve includes room for the revised draft. A section that cannot fit
with even one new chunk fails with a capacity error. Completed sections are appended deterministically
with a title and stable path headings when the user's requested format allows them; CREATE makes no
final merge call and citations remain original source refs.
Conversation transcript content for pending UPDATE proposals is staged in PostgreSQL
after the validated proposal and approval records commit. Approval writes the staged prompt
and proposal preview to a marked per-note Drive companion file and clears the staged database
content after linking. CREATE proposals, answers, no-change results, and failed requests
do not add transcript messages. MCP requests continue deferring transcript persistence until their
approval-time provenance flow. Completed idempotency retries are rejected rather
rather than replaying a response stored in PostgreSQL. Approval decisions additionally persist a
durable execution identity before any Drive write; Drive markers and intended post-state are
reconciled before recovery retries, so a confirmed write is finalized without a second write and
an ambiguous write remains blocked. The ingestion worker keeps its polling
process alive across database/session failures with correlated system logging and capped
backoff, while the Docker-operation SSE stream emits a safe error event before closing when
its event query cannot be completed. Assistant submissions carry an opaque idempotency key:
the API persists only the request fingerprint per workspace/user, rejects completed retries
without replaying a PostgreSQL-stored response, rejects an in-progress duplicate, and rejects
key reuse with a different payload before a second model call or proposal can be created.

```mermaid
flowchart TD
    U[User on iOS, Android, or web] --> M[Expo React Native client]
    M -->|read platform reduced-motion preference| MOT[Shared navigation motion policy]
    MOT -->|all visible route pushes and pops: short fade or none| M
    MOT -->|home surface and page modals: fade or slide or none| M
    M -->|OAuth callback route: no transition| OAUTH[OAuth callback handler]
    M -->|synchronous in-flight lock + opaque idempotency key| ID[Assistant request replay guard]
    ID -->|first matching request| API
    ID -->|completed exact retry: safe conflict; no stored response| M
    ID -->|in-progress or mismatched retry: conflict| EH
    M -->|health, public OAuth config, and PKCE code| API[FastAPI HTTP layer]
    API --> C[Typed configuration]
    API --> L[Correlated system logs with source file and line]
    L -->|generated request UUID context| RC[Request isolated temporary log file]
    RC -->|final ASGI body send; 409/413/500/502/503 only; SMTP optional| EM[Email summary with request log snapshot through response handoff]
    EM -->|sent, skipped, or failed with request ID| L
    API --> LAUD[No transcript persistence in LLM audit path]
    API --> EH[Safe error boundary]
    API -->|unknown route or unsupported HTTP method| EH
    EH -->|code, safe message, request ID| M
    EH -->|safe error code/message or bounded provider cause| OE[(Privacy-safe operational events)]
    OE -->|allowlisted internal users only| M
    API -->|POST SSE request-scoped progress queue| AS[Assistant stream stages]
    AS -->|approved labels and Update counts only| M
    AS -->|terminal failure: safe error event with request ID| M
    AS -->|terminal failure: exception class and full frame locations, no exception text| L
    AS -->|terminal failure: fixed ERROR event with HTTP 200 and request context| OE
    M -->|configured canonical MCP URL in Assistant section| MC[AI connector setup card]
    MC -->|Claude/ChatGPT setup or copy URL| H
    M --> IT[Tabbed internal tools]
    IT --> OE
    IT --> II
    IT --> DO
    PG --> II[Restricted paginated ingestion inspector]
    II -->|metadata and bounded chunk previews| M
    API --> DO[Allowlisted deployment queue and SSE status]
    DO -->|database failure: safe SSE error event and deliberate close| M
    DO -->|token-protected claim/update| DC[VM deployment controller]
    DC -->|configured build or recreate only| DH[Docker host]
    API --> AUTH[Google OAuth service]
    AUTH -->|verified identity and tokens| API
    API --> ENC[Fernet credential encryption]
    ENC --> PG[(PostgreSQL / local SQLite)]
    PG --- SCHEMA[App records schema; stable Drive IDs only]
    API -->|scoped access token| D[Google Drive]
    D -->|HTTPS changes notification| API
    API -->|validate channel; commit received watermark and due time| PG
    PG -->|durable due work + lease| DSS[Drive sync scheduler]
    DSS -->|sync after five-minute coalescing window| WS[Workspace reconciliation]
    WS -->|list and reconcile| D
    WS -->|success: advance captured watermark; retain later arrivals| PG
    WS -->|failure: release lease and persist retry time| PG
    M -->|manual Sync Drive: immediate reconciliation| API
    D -->|discover or create app root| API
    API -->|app session and root status| M
    API -->|lifespan starts session manager| MCP
    H[MCP host] -->|RFC 9728 metadata: notes:read + notes:propose| API
    H[MCP host] -->|canonical Host + Bearer token| MCP[Streamable HTTP /mcp]
    McpExpiryWorker[MCP expiry worker / limited DB role] -->|bounded session metadata and cleanup updates| PG
    MCP -->|JWKS, issuer, audience, scope| AUTH0[Auth0]
    MCP -->|namespaced verified email maps server-side| API
    MCP -->|ask_knowledge| AK[MCP knowledge service]
    AK -->|grounded answer; defer transcript persistence| C
    MCP -->|add_to_notes: notes:propose + supplied content| ATN[Add-to-Notes proposal service]
    ATN -->|encrypted session + pending approvals| PG
    ATN -->|proposal result + stable opaque-capability review URL; no Drive write| H
    PMM[Parity-checked mobile Markdown core] -->|React proposal preview| M
    PMA[API proposal Markdown core] -->|safe DOM preview| MR
    PMA -->|safe DOM preview| BR
    H -->|later review in MCP App; readable proposal previews| MR[ui:// grouped review]
    H -->|HTTPS fallback link with browser capability| BR[CSRF-protected grouped review page]
    MR -->|edit; prepare token for reviewed/selected IDs| MCP
    BR -->|edit and mint token through review route; no direct execution| API
    MCP -->|review_add_to_notes: persist edit or prepare token| PG
    MR -->|confirm with single-use token + reviewed/selected IDs| MCP
    BR -->|confirm with single-use token + reviewed/selected IDs| MCP
    MCP -->|confirm_add_to_notes: stored IDs + token| A
    M -->|workspace open/refresh: cached notes and attachments| API
    M -->|Sync Drive: reconcile then reload cached lists| API
    M -->|Show notes: reduced-motion-aware page modal| NL[Notes panel and note re-index controls]
    M -->|read-only answers and proposals| RT[Markdown shown as readable text]
    M -->|+ → Choose note; rows toggle Select / Selected| NS[Multi-note selection panel; shared 10-source count]
    NS -->|Toggle notes while combined source count is below 10; panel stays open| NS
    NS -->|Close or backdrop| M
    NL -->|Re-index note| API
    M -->|Create note| NM[Editable title and body draft modal]
    NM -->|edit title/body or review draft; modal stays open| NM
    NM -->|Upload supported file: authenticated raw bytes| API
    API -->|validate and preserve Markdown/text| EX[Transient extraction]
    EX -->|draft content; no Drive, DB, or index write| NM
    NM -->|backdrop, Close, or Cancel; discard draft| M
    NM -->|explicit Create note only| API
    API -->|create Drive note and enqueue indexing| M
    M -->|Show documents: reduced-motion-aware page modal| DL[Documents panel]
    NL -->|open note: reader transition| NR[Full note reader]
    RT -->|open Drive citation: viewer transition| CV[Read-only citation viewer]
    M -->|+ → Attach indexed document; indexed rows toggle Select / Selected| DS[Indexed document selection panel; shared 10-source count]
    DS -->|Toggle indexed documents while combined count is below 10; panel stays open| DS
    DS -->|Close or backdrop| M
    M -->|Approve selected: platform confirmation, then grouped decision| A[Approval service]
    A -->|selected create title invalid: controlled error; proposal remains pending| M
    API --> S[Workspace application service]
    S -->|app metadata and policy| PG
    S --> K{Knowledge scope}
    K -->|default: reuse one exact-match folder, otherwise create once| P[Personal Drive folder]
    K -->|selected folder| F[Shared folder scope]
    K -->|editor approved| G[Global Knowledge folder]
    P --> D
    F --> D
    G --> D
    S -->|native Docs with outline headings; files and folders| D
    S -->|per-note marked JSON conversation files; existing OAuth connection| D
    D -->|authorized note viewer reads companion transcript| S
    D -.->|appProperties marker| IX[Ingestion exclusion guard]
    IX -->|skip sync, import, re-index, retry, and worker fetch| S
    S -->|app-created note body: remove generated source-ID citation lines| CLEAN[Sanitized Google Docs body]
    CLEAN -->|write without source IDs; retain provenance in note version| D
    D -->|current revisions| S
    S -->|note update: fetch current Drive item| NUG[Fresh note update guard]
    NUG -->|trashed: reject as not found before any write| EH
    NUG -->|active: check revision, then apply metadata or content update| D
    S --> R[Read one direct RULES.md]
    R --> UC[Extract target notes and actionable content]
    UC --> MAP[Internal semantic/lexical mapping; 8 note chunks; 0.70 threshold]
    MAP --> CANON[Resolve each mapped path to one full raw indexed heading span; retain flat note chunks as evidence]
    CANON -->|missing or ambiguous heading path| EH
    CANON --> INVERT[Group canonical sections; omit scores from provider context]
    INVERT --> PACK[Measure serialized Update calls; pack whole mapped document chunks]
    PACK -->|oversized section: preserve section context, carry full patch draft, validate each response, union citations| CONT[Sequential section continuation]
    PACK --> C[Provider update proposal]
    CONT -->|one final patch per section| C
    C -->|cited section patches + source provenance| PATCH[Bind patches to cited canonical source and apply atomically]
    PATCH -->|resolved before/after and matching revision| A
    PATCH -->|missing, ambiguous, overlapping, or ungrounded target| EH
    A -->|approval: recheck revision and exact target; no anchor rebase| NUG
    C -->|no suitable target| GN[Update or propose shared General note]
    GN --> A
    S -->|persist section source refs with note revision| PG
    S -->|enqueue job| J[(Idempotent extraction job)]
    S -->|renew changes watch when configured| D
    J --> PG
    API --> AIE[Process-local API embedding encoder provider]
    AIE -->|one lock-guarded local model load| S
    AIE -->|same encoder instance| RET[Hybrid retrieval service]
    API --> APIIMG[Slim API image with optional embedding dependencies; OCR remains in worker]
    W[Separate ML ingestion worker] -->|claim with lease, classified retry up to 3 attempts| J
    W -->|provider 401/403: permanent credential failure| J
    W --> WORKERIMG[ML worker image: OCR and embeddings]
    W -->|backend OAuth token and one source fetch| D
    D -->|current source bytes and revision| W
    W -->|source missing, trashed, or changed: rollback output, mark superseded, log observed cause| J
    J -->|committed PostgreSQL notify| W
    W -->|listener/session failure: correlated log, capped backoff, and bounded durable recheck| WB[Worker recovery loop]
    RW[Low-privilege retention worker] -->|every 6h: stale derived-index batches| PG
    RW -->|retain activity events 7 days| PG
    API -->|read/write validated non-secret model and OCR preferences| UP[(User ai_preferences JSON)]
    UP -->|request-scoped enabled-model filter| LCX
    S -->|snapshot Parse v2 tier; Re-index requeues with fresh attempts and committed worker wake| J
    W -->|source-owner key; snapshotted Parse v2 tier, default Fast| DL[LlamaParse]
    DL -->|remove doc tags/layout whitespace; chunk, embed, and attribute cards to selected provider + model| PG
    W -->|generate cards; incomplete provider response triggers fallback| CP[Best-fit card providers]
    CP -->|complete cards for each requested chunk| PG
    LL[Local lab CLI] -->|live privacy-safe stage progress| LC[Console logs]
    LL -->|explicit inspect-db-retrieval action and DB URL| IDR[Read-only DB retrieval inspector]
    IDR -->|workspace, viewer/operator scope, current note and attachment revisions; optional selected attachments| PG
    IDR -->|bounded result JSON; no Drive freshness check| LC
    LL -->|PDF bytes checksum; read/write derived OCR text| OC[Local OCR cache]
    LL -->|content and model checksum; read/write card outputs| CC[Local chunk-card cache]
    LL -->|persist quota reservations and cooldowns| LQS[.local/llm_quota_state.json]
    LL -->|extract, chunk, embed, generate cards| LR[Local HTML/CSV report: chunk cards and timings]
    LR -->|knowledge-base.json| LL
    LR -->|knowledge-base.json and frozen golden CSV| LE[Local retrieval/router evaluator]
    LE -->|create: topic hybrid; Q&A: bounded hybrid with optional cosine gate| ER[CSV: router/pipeline retrieval metrics]
    LL -->|update-golden JSON plus document and note chunk catalogs| UE[Local update-flow evaluator]
    UE -->|cases 1-30: deterministic mapping; later cases: batched decisions| UER[JSON: update mapping and action metrics]
    UE -->|optional replay of saved response/transcript| UERP[Replay update decisions]
    LL -->|MCP conversation golden JSON| MUE[Local MCP update evaluator]
    MUE -->|whole-case token packing + typed route| BFP[BestFit provider fallback chain]
    BFP -->|capacity-aware request; local approval| LA
    MUE -->|separate result JSON; gold remains unchanged| MUER[MCP action and unmapped metrics]
    LE -->|optional --debug-output with precomputed scores| ED[Local interactive retrieval debugger HTML]
    LE -->|approval-gated LLM router batches| LA
    LE -->|optional replay of saved router response/transcript| LRRP[Replay router decisions]
    LL -->|write complete sanitized request; wait for y| LA[.local/llm_api_content.json]
    LL -->|record card candidates and every local LLM request's content-free packing| LCP[.local/chunk_card_packing.json]
    LA -->|approved request| LGC[Best-fit card models: Gemini minimal thinking → NIM/OpenRouter reasoning off → Groq]
    LGC -->|immediately record raw reply and validation outcome| LAR[.local/llm_api_response.json + transcript]
    LGC -->|retry with backoff after failure| LGC
    LL -->|/create: optional --source-path filter, production thresholds, bounded draft merge| LQ[Best-fit provider proposal with request-scoped configured keys]
    LL -->|/update: local note SQLite-style hybrid retrieval| LQ
    LQ -->|literal route JSON contract; explicit apply only| LM[Local Markdown]
    MI[One-time model-init image] -->|download BGE and MS MARCO cross-encoder once| MV[(Model volume)]
    MV -->|read-only| W
    MV -->|read-only cross-encoder reranking| PG
    PG --> O[Workspace operational metrics]
    O -->|status and recoverable failures| M
    PG --> H[Permission/scope-filtered retrieval of current non-trashed sources; Q&A post-hybrid cosine ≥ 0.60]
    H -->|chunk evidence and candidate notes| UC[Update candidate retrieval: note sections + selected indexed document chunks]
    M --> AS[Action target and source selector: up to ten sources]
    AS --> S
    S --> Q[Explicit command and response-mode resolver]
    Q -->|/create note| TC{Selected attachments?}
    TC -->|yes| CR[Create router: all selected attachment revisions; broad document or topic/section]
    CR --> BD[Broad-document card evidence]
    CR --> TH[Extract ≤5 topics; lexical topics top 20 + semantic top 20]
    TH --> RR[Combined-score sort; cross-encoder threshold; max 10 chunks]
    TC -->|no| SQ[Normal create source path]
    DL --> GC[Best-fit card dispatcher: per-model smallest eligible quota/context; retry quota/runtime failures; authentication is terminal; persist selected provider + model]
    GC -->|quota unavailable| J
    SQ --> LQ[Selected grounded chunks]
    RA --> LQ
    RR --> LQ
    LQ -->|serialized input pack plus CREATE output cap: 54 chunks × 300 default tokens; provider capacity| AK
    M --> WS[Drive folder context]
    WS --> RF{Selected sources span folders?}
    RF -->|yes| WR[AI Notes/RULES.md]
    RF -->|no| FR[Selected folder/RULES.md]
    WR --> PP
    FR --> PP
    AK --> PP[Prompt policy: immutable safety and route contract; current create/update request; direct RULES.md preference; no rule resolution]
    PP --> LCX[LangChain best-fit dispatcher with route schema enforcement]
    LCX -->|capability-eligible model| RP[Reasoning policy: NIM/OpenRouter off for structured routes; general answer on]
    RP --> PX[Selected provider/model]
    PX --> QL[(PostgreSQL per-key quota ledger: reservations, usage, cooldown)]
    QL --> PX
    PX -->|model failure: bounded dispatcher fallback| PX
    PX -->|OpenAI LengthFinishReasonError before raw response| TRUNC[Classify provider_truncated; retain length + integer usage]
    TRUNC -->|record failed attempt; household_id + normalized actor_email + run_id| PX
    PX -->|LangChain-wrapped transport timeout| TIMEOUT[Classify provider_timeout]
    TIMEOUT -->|record safe timeout reason with scoped context| PX
    PX -->|MCP add_to_notes pre-run extraction| MLOG[Scoped provider logs: household + actor + operation ID]
    MLOG -->|safe reason/status/finish; raw content opt-in only| PX
    PX -->|HTTP 200 structured parse or validation failure| INVALID[Classify invalid_structured_response]
    INVALID -->|record disposition + safe reason; no response body| PX
    PX -->|structured answer; create proposal with generated title normalized before approval| S
    PX -->|success: selected provider, model, fallback count| LCX
    Q -->|/update note| UC
    UC -->|selected note revisions + selected indexed attachment revisions| UT[Verified update targets and source evidence]
    UT --> UM[Internal 50/50 semantic + lexical mapping; score ≥ 0.70]
    UM --> INVERT2[Invert by note section; source heading/path + content + mapped document chunks]
    INVERT2 -->|grouped evidence; heading outline for unmatched add patches| PP
    Q -->|Notes: direct note chunks plus attachment knowledge retrieval| PP
    Q -->|General: bounded conversation context| PP
    Q -->|Combined: grounded and general drafts, then cited synthesis| PP
    S -->|answer, citations, or preview| SDC[Document-level citation response]
    SDC -->|answer, citations, or preview| M
    M -->|tap Drive citation: note_id or attachment_id| CV[Read-only citation viewer]
    CV -->|note_id: authorized GET /notes/{note_id}| API
    CV -->|attachment_id: authorized GET /notes/attachments/{attachment_id}| API
    S -->|refresh attachment Drive metadata and revision| D
    S -->|read matching ContentExtraction revision| PG
    S -->|matching extracted text and status| API
    API -->|viewer response| CV
    M -->|tap web citation URL| WEB[External browser]
    M -->|host calls add_to_notes with supplied content| MCPADD[add_to_notes tool call]
    MCPADD --> CF[Server provenance filter]
    CF -->|eligible content| MX[Extract cleaned item updates; retain raw selection encrypted for viewer]
    CF -->|app Q&A content removed| M
    HREV -->|optional edits; prepare token for reviewed/selected IDs| MCPREVIEW[review_add_to_notes]
    MCPREVIEW -->|single-use token; no write yet| HREV
    HREV -->|confirm token and IDs| MCPCONFIRM[confirm_add_to_notes]
    MX -->|explicit target IDs| MT[Map cleaned chunks to selected targets]
    MX -->|named destinations| MN[Resolve exact names]
    MX -->|unnamed; no target IDs| MR[Retrieve authorized, non-trashed workspace note chunks]
    MR --> MM[Map cleaned chunks; semantic + BM25 ≥ 0.70]
    MM -->|mapped chunks| MG[Group evidence by mapped note]
    MM -->|unmapped chunks| MU[Constrained route: General or mapped notes]
    MU --> MG
    MT --> MG
    MN -->|existing note| MT
    MN -->|missing name| MC[Exact-title approval create proposal]
    MC --> A
    MG -->|proposal only| A
    MG -->|pending grouped proposals; no write| HREV
    MC -->|pending exact-title proposal; no write| HREV
    MCPCONFIRM -->|selected proposals apply; unchecked reviewed proposals reject| A
    A -->|valid group: atomically claim; one Docs write per selected note patches| S
```

### Current and planned user journey

```mermaid
stateDiagram-v2
    [*] --> ServiceCheck: one health call per page/app load
    ServiceCheck --> SessionRestore: API available; restore browser session before choosing a surface
    SessionRestore --> Restoring: session token exists; validate identity and Drive root
    SessionRestore --> LoginSurface: no session token
    Restoring --> Library: session authorized; workspace restored
    Restoring --> LoginSurface: session unauthorized; clear token
    Restoring --> SessionError: temporary restoration failure; retain error context
    SessionError --> Restoring: retry session validation
    ServiceCheck --> Retry: API unavailable
    Retry --> ServiceCheck
    LoginSurface --> SignIn: user connects Google Drive
    Library --> SignOut: user signs out; clear app token and in-memory notifications
    SignOut --> SurfaceTransition: clear app state; preserve Google Drive connection
    SurfaceTransition --> LoginSurface: fade signed-out surface when motion is allowed; otherwise immediate
    SignIn --> TokenExchange: authorization code + PKCE; offline access; incremental scopes; no forced consent
    TokenExchange --> DriveSetup: verified identity + encrypted connection
    DriveSetup --> Conflict: AI Notes folder already exists
    DriveSetup --> Reconcile: root created
    Conflict --> DriveSetup: user resolves name conflict
    Reconcile --> SurfaceTransition: current Drive tree and revisions checked
    SurfaceTransition --> Library: fade workspace when motion is allowed; otherwise immediate
    Library --> KeySettings: Configure keys beside Sync Drive; shared reduced-motion-aware route transition
    KeySettings --> ProviderSetup: open key configuration page
    Library --> McpSetup: Assistant section shows configured canonical MCP URL
    McpSetup --> ClaudeConnector: open prefilled custom connector setup
    McpSetup --> ChatGPTConnector: open ChatGPT for Plugins setup
    McpSetup --> McpUrlCopied: copy canonical MCP URL for manual setup
    ClaudeConnector --> McpSetup: return; host sign-in and access approval may still be required
    ChatGPTConnector --> McpSetup: return; plan and workspace permissions apply
    McpUrlCopied --> McpSetup: paste URL into assistant connector settings
    ProviderSetup --> ProviderConsole: open official provider key console
    ProviderConsole --> ProviderSetup: return to save encrypted personal key
    ProviderSetup --> Library: return to workspace; statuses remain masked
    Library --> NotesPanel: Show notes; rows are passive with Re-index
    NotesPanel --> Reindex: explicit Re-index action
    Reindex --> NotesPanel: queued; refresh note status
    Library --> DriveRootCheck: create note or upload file
    DriveRootCheck --> ScopeResolution: validate active AI Notes root
    DriveRootCheck --> ProvisionRoot: missing, deleted, or trashed root; provision through onboarding
    ProvisionRoot --> ScopeResolution: reload and validate provisioned root
    ScopeResolution --> ScopeFolderCheck: resolve personal or global scope
    ScopeFolderCheck --> ScopeFolderWrite: cached folder is active; write into folder
    ScopeFolderCheck --> RootFallback: cached folder is trashed; retain mapping and write at root
    ScopeFolderCheck --> ScopeFolderCreate: no cached folder; find or create managed folder
    ScopeFolderCreate --> ScopeFolderWrite
    ScopeFolderWrite --> NotesPanel
    RootFallback --> NotesPanel
    Library --> NoteSelection: Choose note from the assistant add menu
    NoteSelection --> NoteSelection: toggle notes while combined note and attachment count is below 10
    NoteSelection --> AskAI: all selected note IDs ground assistant requests; most recently selected note is Add answer target
    Library --> DocumentSelection: Attach indexed document from the assistant add menu
    DocumentSelection --> DocumentSelection: toggle indexed documents while combined count is below 10
    DocumentSelection --> AskAI: selected attachment IDs ground assistant requests
    Library --> NoteDraft: Create note; edit title and body
    NoteDraft --> TransientExtraction: upload Markdown or plain text
    TransientExtraction --> NoteDraft: extracted text returned; no persisted source
    NoteDraft --> NoteDraft: review and edit; upload errors stay in draft
    NoteDraft --> Library: Cancel; discard draft and uploaded bytes
    NoteDraft --> CreateNote: explicit Create note
    CreateNote --> WorkspaceRefresh: create Drive note, enqueue indexing, refresh workspace
    WorkspaceRefresh --> Library
    Library --> DocumentsReview: Show documents; review attachment status
    PersonalScope --> ExistingPersonalFolder{Existing exact-match personal folder?}
    ExistingPersonalFolder -->|yes| PersonalFolder[Reuse and register folder]
    ExistingPersonalFolder -->|no| PersonalFolderCreate[Create and register folder]
    PersonalFolder --> Extract
    PersonalFolderCreate --> Extract
    FolderScope --> Extract
    GlobalScope --> Extract
    Library --> Organize: manage note links
    Organize --> Sync: persist note relation
    Library --> RuleSetup: edit direct RULES.md in Drive
    Library --> DeploymentQueue: allowlisted operator queues build or recreate
    DeploymentQueue --> DeploymentLive: authenticated SSE status updates
    DeploymentLive --> DeploymentQueue: newer request cancels current controller work
    RuleSetup --> RuleCombine: direct file text is selected; no resolution
    UpdateSource[Explicit Update request] --> ScopeFilter: submit prompt and selected note/document chips without target preflight
    ScopeFilter --> UpdateRouter{Selected-document retrieval route}
    UpdateRouter -->|broad_document| UpdateBroad: retrieve current-revision selected attachment cards
    UpdateRouter -->|topic_hybrid| UpdateEvidence: retrieve all prompt-matched chunks at hybrid score ≥ 0.75
    UpdateBroad --> UpdateWorkspaceSearch: retrieve authorized note candidates per selected card chunk at score ≥ 0.70 without count limit
    UpdateBroad -->|no card chunks| UpdateNoMatch
    UpdateEvidence -->|no chunks| UpdateFallback: load all current core/supporting chunks
    UpdateFallback --> UpdateWorkspaceSearch: retrieve authorized workspace note candidates per document chunk at score ≥ 0.70 without count limit
    ScopeFilter --> UpdateWorkspaceSearch: no documents; retrieve workspace note chunks at hybrid score ≥ 0.75
    UpdateWorkspaceSearch --> UpdateMapper: explicit note IDs restrict targets; map document evidence at 50/50 score ≥ 0.70
    UpdateWorkspaceSearch --> UpdateRevisionCheck: no documents; selected note IDs restrict matching workspace targets
    UpdateMapper --> UpdateRevisionCheck: invert mapped chunks by section; pack unmapped chunks as separate update sources; explicit targets may Add without a map
    UpdateRevisionCheck{Live Drive note revision matches latest indexed NoteVersion?} -->|yes| UpdateGroups[Build update grounding from live raw note content]
    UpdateRevisionCheck -->|no| UpdateStaleRevision[Return source-indexing conflict; no provider call]
    UpdateGroups --> UpdatePathCheck{Indexed heading path resolves uniquely against current raw note?}
    UpdatePathCheck -->|yes| UpdateProviderGuard
    UpdatePathCheck -->|no| UpdateFlatEvidence[Keep retrieved excerpt as flat evidence; exact raw-note anchor required for edits]
    UpdateFlatEvidence --> UpdateProviderGuard{Provider-facing update evidence remains?}
    UpdateProviderGuard -->|yes| GroqJudge[Draft one bounded proposal per resolved note target]
    UpdateProviderGuard -->|no| UpdateNoMatch[Safe no-current-evidence error; no provider call]
    UpdateWorkspaceSearch --> UpdateNoMatch: no note matches; return a safe clear error, no General fallback
    ScopeFilter --> UpdateSourceError: image selected; reject unsupported update source
    GroqJudge --> ActionBudget: 400 completion tokens per extracted update item (~1600 characters)
    ActionBudget --> Approval: one independent update proposal per note
    Approval --> PendingTranscript: validated UPDATE stores prompt and preview in database
    PendingTranscript --> ApprovalDecision: user reviews and decides
    ApprovalDecision --> ApprovedTranscript: accepted after note write; copy staged messages to note Drive companion
    ApprovedTranscript --> NoteConversationLink: clear staged database content after link
    ApprovalDecision --> NoConversationLink: rejected or unresolved
    state "Persist note ↔ conversation link" as NoteConversationLink
    state "Append referenced original sources with labels and exact Q&A pairs" as McpTranscript
    Approval --> McpTranscript: accepted MCP proposal with matching host-session refs
    McpTranscript --> NoteConversationLink
    NoConversationLink --> ConversationCleanup: settled rejected transcript past grace period
    ConversationCleanup --> ConversationCleanupCheck{No links or unsettled approvals?}
    ConversationCleanupCheck -->|yes; staged database content| PendingClear[Clear pending DB transcript]
    ConversationCleanupCheck -->|yes; row locked and Drive file old| ConversationTrash[Trash marked transient Drive file]
    ConversationCleanupCheck -->|no| ConversationRetain[Keep transcript for review or recovery]
    NoteConversationLink --> NoteViewer: linked conversation available in note reader
    NoteViewer --> NoteLoad{Load note and linked conversations}
    NoteLoad -->|current request| ConversationReader[Markdown note reader]
    ConversationReader -->|Header: Open conversations beside Close| ConversationDrawer[Right-anchored conversation drawer]
    ConversationDrawer -->|Close conversations| ConversationReader
    ConversationDrawer -->|tap card| ConversationCards[Conversation cards]
    ConversationCards -->|toggle one card| InlineMessages[Messages expanded inline in that card]
    InlineMessages -->|toggle another card| ConversationCards
    NoteLoad -->|failure| NoteLoadError[Local error and retry action]
    NoteLoadError --> NoteLoad: retry current note
    NoteLoad -->|stale request or closed reader| IgnoreNoteResponse[Ignore late response]
    NoteViewer -->|close| Library
    NoteViewer -->|authorized note access| ConversationDrive[Read per-note Drive conversation file]
    ConversationDrive --> ConversationCards
    ConversationDrive -.->|marked appProperties| IngestionExclusion[Skip conversation artifact]
    AskAI --> UpdateProposal{Validated UPDATE proposal?}
    UpdateProposal -->|yes: approval records committed| UpdateConversation[Stage prompt and preview in database]
    UpdateConversation -->|approved note write and link| ConversationWrite[Write transcript through existing Drive connection; clear staged messages]
    ConversationWrite --> ConversationDrive
    UpdateProposal -->|no: CREATE, QA, no-change, or failure| NoTranscript[No transcript write]
    MCPKnowledge --> MCPHost: ask_knowledge returns answer; transcript write deferred
    Reconcile --> IngestionExclusion
    IngestionExclusion --> Library
    Library --> Reindex: inspect current extraction status
    Library --> NoteStatus: read or list notes and inspect verified extraction
    Reconcile --> SourceHash: fetch supported source and hash bytes or exported Google Docs Markdown
    SourceHash --> VerifiedIndex: checksum and extractor match indexed content
    VerifiedIndex --> Search: reuse indexed extraction without OCR, embeddings, or cards
    SourceHash --> IndexJob: changed or unknown checksum; enqueue ingestion
    NoteStatus --> IndexJob: missing verified extraction; enqueue current source
    IndexJob --> Extract: worker verifies source checksum and indexes changed content
    Reindex --> Extract: discard derived current revision and retry
    Extract --> Chunks: current unindexed note or attachment revision; native text or LlamaParse PDF Markdown cleaned of doc tags/layout whitespace, cited, and embedded
    Chunks --> Checkpoint: persist extraction and chunks before embeddings/cards
    Checkpoint --> RetryStage: transient stage failure; resume from checkpoint
    RetryStage --> Checkpoint: reuse completed extraction, embeddings, and cards
    Checkpoint --> Cards: generate only missing paid cards
    Checkpoint --> Search: reuse indexed chunks and embeddings
    Extract --> Library: matching verified content already indexed; skip duplicate derivation
    Chunks --> Retention: newer revision indexed, then 24-hour grace period
    Retention --> Chunks: delete stale derived extraction, chunks, embeddings, and cards
    Chunks --> GC: supported user-origin attachment; generate retrieval cards
    Chunks --> Search: app-created note artifact; direct retrieval only
    Chunks --> Library: show operational summary
    Chunks --> Search: hybrid retrieval for selected current non-trashed revisions
    Library --> AskAI: Q&A by default, or choose Create or Update command flow
    AskAI --> AssistantPending: press Enter; synchronous lock and authenticated POST SSE (single request has an idempotency key)
    AssistantPending --> AssistantProgress: request-scoped safe stage events from backend milestones
    AssistantProgress --> AssistantProgress: Q&A Finding relevant sources or Preparing answer, Generating answer, Saving response
    AssistantProgress --> AssistantProgress: Create Checking selected documents when selected, Finding supporting content, Drafting note, Saving proposal
    AssistantProgress --> AssistantProgress: Update Finding matching notes, Matching supporting content when mapped, Drafting changes with proposal counts, Saving proposals
    AssistantProgress --> Answer: Answer ready and terminal result
    AssistantProgress --> Approval: Ready for review and terminal proposals
    AssistantPending --> AssistantReplay: exact retry is a safe conflict; active duplicate is rejected
    AssistantReplay --> Answer
    AssistantPending --> Answer: selected sources
    AssistantPending --> AssistantError: API failure creates toast and notification entry
    AssistantError --> Notifications: panel retains safe error, action, and support reference
    Notifications --> AskAI: user corrects a user-side issue or continues after service recovery
    AssistantPending --> QueryPreprocess: shared UI/MCP preprocessing extracts requested topics, section, and document title before evidence lookup
    QueryPreprocess --> QueryProvider: provider refines answer retrieval route and metadata when no explicit strategy is supplied
    QueryProvider --> QueryRoute
    QueryProvider --> QueryFallback: provider or schema failure; deterministic preprocessing supplies route and metadata
    QueryFallback --> QueryRoute
    QueryPreprocess --> QueryRoute: explicit strategy override skips provider router but retains extracted constraints
    QueryPreprocess --> QueryRoute{Select answer evidence path}
    QueryRoute -->|focused factual query| QARerank: qa_hybrid uses configured final source cap plus context-character budget
    QueryRoute -->|whole document or overview| BroadAnswer: broad_document verifies authorized current revisions; final cap 16 plus context-character budget
    QueryRoute -->|topic or section request| TopicAnswer: topic_hybrid verifies authorized current revisions; final cap 16 plus context-character budget
    QueryPreprocess --> WorkspaceEvidence: no attachment selection required; note chunks remain eligible without card metadata
    QARerank --> Answer: retain reranked evidence and citations
    BroadAnswer --> Answer: retain grounded evidence and citations
    TopicAnswer --> Answer: retain grounded evidence and citations
    WorkspaceEvidence --> QueryRoute: search permission-filtered current revisions
    Answer --> ActionSelection: choose explicit Create or Update flow for note changes
    Answer --> McpAddCall: host calls add_to_notes with supplied content; fresh internal idempotency key per invocation
    McpAddCall --> McpFilter: add_to_notes filters supplied content; no write
    McpFilter --> McpExtract: fragment supplied content and extract update intent
    McpTargetPreflight --> McpIndexPending: stale/missing target; queue or observe durable ingestion and return retry-later before proposals
    McpTargetPreflight --> McpReview: all resolved targets current; create reviewable proposals
    McpExtract --> McpResolve: validate refs; raw selection remains encrypted for viewer and provenance; pack oversized sources to provider budgets
    McpResolve --> McpExplicit: explicit IDs remain authoritative; map cleaned chunks to selected targets
    McpResolve --> McpNamed: named items use exact-name matching and existing create behavior
    McpResolve --> McpWorkspaceSearch: unnamed items without explicit IDs; chunk cleaned text and retrieve authorized, non-trashed workspace notes
    McpWorkspaceSearch --> McpMap: map cleaned chunks with 50/50 semantic + BM25 score ≥ 0.70
    McpMap --> McpMappedGroups: group accepted mappings by discovered note
    McpMap --> McpUnmapped: chunks with no accepted mapping
    McpUnmapped --> McpRoute: structured LLM choices limited to General or mapping-discovered notes; validate refs and destinations
    McpRoute --> McpMappedGroups: add unmapped chunks to allowed destination groups
    McpExplicit --> McpTargetPreflight: selected targets
    McpNamed --> McpTargetPreflight: existing named note; cleaned evidence
    McpMappedGroups --> McpTargetPreflight: discovered or routed note targets
    McpTargetPreflight --> McpUpdateProposal: all resolved target revisions have matching indexed extraction
    McpTargetPreflight --> McpIndexPending: stale/missing target; queue/observe ingestion and return retry-later before proposals
    McpNamed --> McpCreate: missing named note; exact-title approval proposal
    McpRoute --> McpMappedGroups: merge each routed chunk into its allowed destination group
    McpUpdateProposal --> McpReview: return reviewable update proposals; Q&A is not inserted or re-indexed
    McpCreate --> McpReview: return exact-title create proposal; no direct Drive write
    McpGeneral --> McpReview: return General proposal; no direct Drive write
    state "Host presents exact browser_url as a clickable review link" as McpReviewLink
    McpReview --> McpReviewLink: proposal_ready with browser_url
    McpReview --> McpEdit: selected MCP App edits use review_add_to_notes before confirmation
    McpEdit --> McpReview: persist changed fields, including Add section; no Drive write
    state "Check 30-minute session deadline" as McpExpiryCheck
    state "Reject expired MCP drafts" as McpRejectExpired
    state "Periodic MCP expiry worker" as McpExpiryWorker
    McpReview --> McpToken: prepare token for reviewed and selected IDs
    McpToken --> McpConfirm: call confirm_add_to_notes with token and IDs
    McpConfirm --> Approval: apply selected proposals; reject reviewed unchecked proposals
    McpReview --> McpExpiryCheck
    McpExpiryCheck --> McpReview: session remains active
    McpExpiryCheck --> McpRejectExpired: deadline reached; clear selection and reject pending drafts
    McpExpiryWorker --> McpRejectExpired: periodic cleanup without a user request
    McpConfirm --> McpRejectExpired: direct decision gate rejects expired drafts
    McpConfirm --> McpTranscript: accepted proposal after Drive write
    AskAI --> ActionSelection: choose /create or /update, then select sources, targets, and destination
    ActionSelection --> UpdatePreflight: /create and /update refresh selected Drive revisions and verify matching ingestion
    UpdatePreflight --> IndexPending: stale or missing selected revision; queue durable ingestion and return retry-later response
    UpdatePreflight --> UpdateSource: all selected inputs are current; resolve targets and draft proposals
    UpdatePreflight --> IndexPending: stale auto-resolved update target; queue ingestion before any proposal
    ActionSelection --> IndexPending: /create source is unindexed; queue or observe ingestion
    IndexPending --> QuotaWait: Groq card capacity is unavailable
    QuotaWait --> IndexPending: worker resumes at quota window
    IndexPending --> ActionSelection: indexed source is ready
    ActionSelection --> TopicSelect: /create router selects broad document or topic/section evidence
    TopicSelect --> CrossEncoder: broad document metadata filter and full rerank
    TopicSelect --> TopicRank: topic/section extracts ≤5 topics, retrieves lexical and semantic top 20
    TopicRank --> CrossEncoder: Combined-score ranking, card-metadata-enriched sigmoid reranking, relative-max 0.7 filter, no topic chunk cap
    CrossEncoder --> RuleCombine: input-budget batches; CREATE caps output at 16,384 tokens (54 chunks × 300 default)
    RuleCombine --> CreateSectionGroups: multi-batch CREATE groups by document revision + section path in first-seen order; one batch keeps direct path
    CreateSectionGroups --> CreateSectionDraft: sequential CREATE section draft over that section's raw chunks
    CreateSectionDraft --> CreateSectionDraft: oversized section carries unfinished draft + original refs and only new raw chunks; budget includes continuation and output reserve
    CreateSectionDraft --> CreateAppend: completed section; no prior raw chunks or completed sections are resent
    CreateAppend --> Approval: deterministic section append and original refs; no final merge call
    AskAI --> DraftSelect: optionally select one owned pending persisted draft after refresh
    DraftSelect --> AssistantPending: send explicit draft_approval_id; never inject implicit prior create/update conversation
    ProviderSetup --> CredentialConfirm: confirm encrypted LlamaParse/provider save
    CredentialConfirm --> ProviderSetup: persist encrypted personal credential; refresh masked status
    ProviderSetup --> AiPreferences: show only configured non-Groq provider models; keep empty when none configured
    AskAI --> ProviderKeys: use configured encrypted personal provider keys
    ProviderKeys --> AskAI: display masked configured statuses only; plaintext is never returned
    AiPreferences --> AskAI: use saved model and OCR preferences; OCR tier saves immediately on change
    ActionSelection --> RuleCombine: /update creates one proposal per target
    LocalLab[Local lab] --> LocalRouter: /create supplies production-compatible document titles (filename + root heading) and section topics, then asks retrieval router for broad_document or topic_hybrid
    LocalRouter --> LocalBroad: broad_document ranks metadata-matched local cards
    LocalRouter --> LocalCreate: topic_hybrid combines semantic ranking with topic/card metadata and bounded draft merge
    LocalBroad --> LocalCreate
    LocalLab --> LocalCards: --skip-cards uses heading metadata and supporting importance
    LocalLab --> LocalUpdate: /update evaluates SQLite-style hybrid retrieval over selected local Markdown
    LocalLab --> LocalEval: frozen golden CSV plus knowledge base records retrieval coverage without LLM calls
    LocalEval --> LocalEvalOutput: CSV contains expected and actual router/retrieval paths plus route-specific reranked and missing chunk IDs; broad and topic-hybrid keep all filtered reranked candidates while other create paths may retain a configured fraction
    LocalLab --> LocalUpdateEval: evaluate-update reads update golden JSON and chunk catalogs
    LocalUpdateEval --> LocalMapping: production map_update_chunks checks every case deterministically
    LocalMapping --> LocalUpdateOutput: JSON contains mapping and unmapped-set metrics only
    LocalLab --> LocalMcpUpdateEval: evaluate-mcp-update reads MCP-shaped conversation gold
    LocalMcpUpdateEval --> LocalMcpPacking: preserve whole cases within provider input plus completion capacity
    LocalMcpPacking --> LocalBestFit: typed evaluation route uses BestFit fallback chain after local approval
    LocalMcpUpdateEval --> LocalMcpOutput: atomic action metrics JSON stays separate from gold
    LocalLab --> LocalApproval: write .local/llm_api_content.json; wait for y before each LLM request
    LocalLab --> LocalPacking: record card candidates plus every Q&A/create/update/merge request's provider/model and content-free packing limits in .local/chunk_card_packing.json
    LocalApproval --> LocalResponse: retain every provider attempt with raw reply and validation judgment
    LocalResponse --> LocalGroqWait: card, proposal, or proposal validation fails or another request error occurs
    LocalResponse --> LocalLab: validated response succeeds
    LocalGroqWait --> LocalApproval: retry delay elapses; write next request and wait for y
    LocalCreate --> LocalProposal: proposal JSON; explicit apply writes local Markdown
    LocalUpdate --> LocalProposal
    RuleCombine --> Approval: single-batch CREATE or UPDATE proposal
    Approval --> Decision: create or update proposal group with editable preview
    Approval --> Decision: check proposals, edit optional content, confirm unchecked rejection
    Decision --> Decision: unmatched Replace shows a bounded current-note excerpt and proposed content with a cannot-apply warning
    Approval --> Decision: GET lists pending workspace approvals
    Decision --> AddSectionChoice: edit an Add proposal
    Decision --> RejectGroup: clear group; confirm reject all pending proposals without Drive write
    RejectGroup --> RefreshGroup: 409 group changed; reload approvals; no retry
    RefreshGroup --> Decision: user reviews current proposals and confirms again explicitly
    AddSectionChoice --> AppendSection: choose an existing top-level heading
    AddSectionChoice --> CreateSection: enter a new heading
    AppendSection --> Decision: append content; union section provenance refs
    CreateSection --> Decision: create a new top-level heading
    Decision --> DurableApproval: persist execution ID and reviewed/selected IDs before Drive
    DurableApproval --> BatchByNote: group decision claims selected and unchecked IDs atomically
    BatchByNote --> Rejected: confirmed unchecked proposals become rejected
    BatchByNote --> NoteWrite: sanitize generated source-ID lines; preserve structured provenance
    NoteWrite --> ExecutionMarker: write Drive operation marker with durable execution ID
    ExecutionMarker --> FinalizeApproval: Drive write and database bookkeeping complete
    ExecutionMarker --> ReconcileApproval: API restart or uncertain execution
    ReconcileApproval --> FinalizeApproval: marker/post-state proves write already applied
    ReconcileApproval --> BatchByNote: unchanged pre-write state proves safe retry
    ReconcileApproval --> RecoveryRequired: Drive state is ambiguous or externally changed
    RecoveryRequired --> ReconcileApproval: explicit user reconcile and retry
    RecoveryRequired --> Rejected: user dismisses safely
    FinalizeApproval --> NoteConversationLink
    NoteWrite --> Sync: app-created note revision; update and re-ingest chunks and embeddings
    Approval --> ApprovalConflict: stale full-document change or edited Add target section changed since proposal
    ApprovalConflict --> Library: submit a fresh proposal
    Approval --> Library: cancel
    BatchByNote --> Recovery: uncertain cross-system outcome is recovery_required; do not automatically retry
    Sync --> Reconcile: manual Sync Drive immediately
    DriveNotification --> SyncQueue: validate channel; persist monotonic received watermark
    SyncQueue --> DriveSyncScheduler: coalesce five minutes; claim durable lease
    DriveSyncScheduler --> Reconcile: sync workspace after due time
    Reconcile --> SyncProcessed: success advances only captured processed watermark
    Reconcile --> SyncRetry: failure releases lease and persists retry time
    SyncRetry --> DriveSyncScheduler: retry after backoff
    Reconcile --> SyncQueue: later arrivals remain pending for the next rate-limited pass
    Reconcile --> DriveMetadata: fetch active and trashed Drive metadata
    DriveMetadata --> TrashedFolderWalk: recurse into nested folders with inherited trash state
    TrashedFolderWalk --> DeletedState: mark known descendants deleted; do not import unseen descendants
    DriveMetadata --> ActiveState: count active items only; clear deletion or import descendants after restore
    ActiveState --> ItemKind{App-created note?}
    ItemKind -->|yes| SourceHash: verify note content
    ItemKind -->|no; supported user-origin file| AttachmentRecord[Create or refresh attachment]
    AttachmentRecord --> SourceHash: verify attachment content, including PDFs
    Library --> Recovery: interrupted approval detected
    Recovery --> Library: safely dismiss, then submit again if desired
```

### Drive OAuth scope

The onboarding OAuth request uses the full Drive scope, so sync can list files
and folders under the configured AI Notes root that the signed-in Google account
can access, regardless of who created them. Google Drive permissions still
apply, and production use may require OAuth verification for this restricted
scope. Users must consent again for stored credentials to receive the expanded
access. Drive Picker may request `drive.file` separately for its own flow.

## Change Rules

- Keep HTTP, domain, persistence, worker, and external adapters separate.
- Add focused tests with every runtime behavior change.
- Never log note bodies, file contents, OAuth tokens, credentials, or provider
  payloads. User/workspace operations must carry normalized actor and workspace
  context once those concepts are implemented.
- Update the diagrams and file descriptions whenever runtime flow changes.
