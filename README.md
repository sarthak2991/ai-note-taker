# AI Notes

AI Notes is a mobile-first notes organizer. The client is an Expo/React Native
application for iOS, Android, and web; the API is built with FastAPI.

The repository includes the application foundation, Google onboarding, and the
MVP persistence schema: PKCE sign-in, encrypted OAuth storage, personal
workspaces, idempotent Drive-root provisioning, and PostgreSQL-backed app
records. Google Drive remains canonical for file content and Drive metadata;
the API stores stable Drive references rather than a local Drive mirror. Note
and file lifecycle, deterministic organization, grounded Groq responses, and
approval-gated AI changes are implemented. Native text plus local PDF text and
formula extraction, attachment grounding, and opt-in workspace-wide grounded search are
available. See [`docs/PLANNING.md`](docs/PLANNING.md) for remaining milestones.
The implemented file map, runtime boundaries, and state-flow diagrams are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Prerequisites

- Node.js 22+
- Python 3.12+
- iOS Simulator/Xcode or Android Studio for native emulators (optional)
- A Google Cloud project with the Google Drive API enabled

## Run locally

Create and populate the backend environment:

```bash
python3 -m venv .venv
.venv/bin/pip install -e 'packages/ai_kit[ml]' -e 'apps/api[dev,document]'
cp apps/api/.env.example apps/api/.env
.venv/bin/alembic -c apps/api/alembic.ini upgrade head
.venv/bin/uvicorn ai_notes.main:app --app-dir apps/api/src --reload
```

In a second terminal, run the durable ingestion worker with the same environment
and database configuration:

```bash
.venv/bin/python -m ai_notes.worker
```

### Debug with VS Code

The checked-in `.vscode/launch.json` profiles `AI Notes API (development env)`
and `AI Notes ingestion worker (development env)` load `${workspaceFolder}/.env.debug`
through the Python debugger's `envFile` support. This file is read as dotenv
key/value data; it must not be run with `source`, and it must not contain shell
commands or command substitution. Select either profile from Run and Debug and
press F5. The worker profile runs `ai_notes.worker` with the same development
database and provider configuration as the API.

The API only enqueues extraction jobs. The worker claims them, downloads the
current Drive revision with the stored backend credential, and runs extraction,
chunking, and optional local embeddings. Run exactly one worker with SQLite;
PostgreSQL supports multiple workers through row-level job locking.

Production also runs a separate retention worker every six hours. It has a
dedicated PostgreSQL role, no Drive/OAuth configuration, and deletes derived
index data only after a newer revision has indexed successfully for 24 hours.
It preserves Drive history and local revision metadata, logs its own activity
for seven days, and can be run locally with:

```bash
.venv/bin/python -m ai_notes.retention_worker
```

The API, application services, persistence layer, and external adapters remain
separate: FastAPI validates requests, services own workspace and assistant
orchestration, PostgreSQL/SQLite stores app records and encrypted credentials,
and Google Drive remains canonical for user-visible files and metadata. The API
stores stable Drive references rather than mirroring Drive content locally.
Ingestion runs in a separate ML/document worker, while retention runs in a
low-privilege worker with no Drive or OAuth access. See the
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) repository map for the file-level
ownership of these boundaries.

## Local ingestion and note-action lab

For development evaluation without Drive or the application database, run the
same local extraction, chunking, embedding, heading-aware chunk-card, and
revision-scoped create-evidence workflow used by production against files on disk:

```bash
.venv/bin/python -m ai_notes.local_lab inspect ./samples \
  --embedding-batch-size 8 --output-dir .local/lab-output
```

The local lab keeps the production-compatible topic-aware retrieval policy by default. To create
a lightweight report without card calls, use:

```bash
.venv/bin/python -m ai_notes.local_lab inspect ./samples \
  --skip-cards --output-dir .local/skip-cards
```

This writes `report.html`, Excel-openable `cards.csv`, `chunks.csv`, and
`timings.csv`, plus `knowledge-base.json` for reuse without re-running extraction,
chunk embeddings, or card generation. The knowledge base contains extracted source
chunks, vectors, and card summaries, so keep it local like the source material.
PDF OCR results are saved immediately in `<output-dir>/ocr-cache` after a successful
LlamaParse conversion. A rerun with the same PDF bytes reuses that local derived-text
cache if a later embedding or card-generation stage failed, avoiding another paid OCR
call. Use `--ocr-cache-dir` to keep the cache separately; deleting the cache forces
a fresh conversion.
Successful Groq chunk-card batches are also saved immediately in
`<output-dir>/groq-card-cache`. A retry reuses each exact successful batch instead
of paying Groq again; its content-based key also survives moving an unchanged source.
Use `--groq-card-cache-dir` to choose a separate location.
For the local lab only, Groq card and proposal errors wait with increasing backoff and
retry until stopped by the operator; successful card responses are persisted one chunk at
a time before later calls run.
`--embedding-batch-size` defaults to 8, a conservative setting for the local 8 GB
runtime; it batches only chunk embeddings and leaves PDF conversion sequential.
The lab reads `AI_NOTES_GROQ_API_KEY` and the production Groq model settings
from `.env.production` by default (use `--env-file` to select another file).
Create uses topic-hybrid retrieval over `core`/`supporting` chunks, batches oversized
evidence, and merges its drafts into one cited proposal. Update indexes the selected
local Markdown note in memory and
uses production's SQLite lexical/cosine reciprocal-rank retrieval before sending
matching Markdown sections to the model. It never creates Drive files, queues
jobs, enforces workspace permissions/rules, records approvals, or writes
chunk-card records to the app database. Proposals remain local and are only
written into Markdown after explicit `--apply`:

```bash
.venv/bin/python -m ai_notes.local_lab create ./samples \
  --prompt "Create a launch brief" \
  --notes-dir .local/lab-notes --apply
```

Use `--create-evidence-batch-characters` to deliberately force small evidence
batches while evaluating draft/merge behavior; its default is the production
40,000-character budget.

To constrain a create action to particular indexed source files or directories,
pass `--source-path` once for each selection. The path is matched against the
sources in the current ingestion or reusable knowledge base:

```bash
.venv/bin/python -m ai_notes.local_lab create ./samples \
  --source-path ./samples/research \
  --prompt "Create a launch brief from the research" \
  --notes-dir .local/lab-notes --apply
```

To create from an already inspected knowledge base, omit the source path and pass
the generated index. This still loads the local embedding model to rank the prompt,
but skips reading sources, LlamaParse conversion, chunking, and source embedding:

```bash
.venv/bin/python -m ai_notes.local_lab create \
  --knowledge-base .local/lab-output/knowledge-base.json \
  --prompt "Create a launch brief" \
  --notes-dir .local/lab-notes --apply

.venv/bin/python -m ai_notes.local_lab update ./samples \
  --target-note .local/lab-notes/launch-brief.md \
  --prompt "Add the latest risks" \
  --notes-dir .local/lab-notes --apply
```

To evaluate a frozen retrieval golden set with that same local index, run the local-only
evaluator. `create_note` rows use `topic_hybrid`; `q/a` rows use `broad_document`.
Pass
`--hybrid-cosine-threshold 0.70` to experiment with filtering chunks below that
cosine similarity before hybrid ranking, or
`--hybrid-post-rerank-cosine-threshold 0.70` to filter the normal top results
after ranking. It does not make an LLM or provider call. Omit `--output` only when you
intentionally want to add the result columns to the input CSV in place.

To replay saved LLM router decisions instead of making provider calls, pass either the latest
response JSON or the complete transcript JSONL. The transcript is preferred when the evaluation
used multiple router batches:

```bash
.venv/bin/python -m ai_notes.local_lab evaluate \
  --knowledge-base .local/lab-output/knowledge-base.json \
  --dataset evaluation/retrieval_router_dataset.csv \
  --chunk-catalog evaluation/chunks.csv \
  --evaluation-output .local/retrieval_router_replayed.csv \
  --router-response-file .local/llm_api_transcript.jsonl
```

Replay validates the saved router decisions against the loaded metadata and never modifies the
golden dataset.

The router evaluator now accepts `broad_document` and `topic_hybrid` create routes. The frozen
dataset's `topics` column supplies up to five topic/section labels for deterministic replay when a
saved router response does not include them. `broad_document` applies a soft metadata lexical
filter; `topic_hybrid` fuses top-20 topic-lexical and top-20 semantic candidates with RRF before
reranking and retaining at most ten chunks.

Run the updated dataset against an inspected knowledge base with:

```bash
PYTHONPATH=. .venv/bin/python -m ai_notes.local_lab evaluate \
  --knowledge-base .local/lab-output/knowledge-base.json \
  --dataset evaluation/retrieval_router_dataset.csv \
  --chunk-catalog evaluation/chunks.csv \
  --evaluation-output .local/retrieval-router-v2.csv \
  --router-response-file .local/llm_api_transcript.jsonl
```

Rebuild the knowledge base after enabling topic card generation so its chunks contain persisted
`topics`; older indexes fall back to heading labels for local evaluation compatibility.

The replay transcript only replaces the router LLM call for `evaluate`; it does not replay note
proposal generation or ingestion card calls for `create`/`inspect`. The replayed route is written
to the result CSV as `retrieval_pipeline_taken`, alongside the expected
`retrieval_pipeline_to_be_used` column.

To evaluate the MCP Add-to-Notes conversation gold set through the local MCP-shaped update route,
use a separate JSON output path. The evaluator preserves raw conversation turns, sends paired
`question`/`answer` items, packs complete cases to the active provider's input-plus-output
capacity, and uses the local lab's `BestFitGenerativeAiProvider` fallback chain:

```bash
.venv/bin/python -m ai_notes.local_lab evaluate-mcp-update \
  --dataset evaluation/mcp_conversation_golden_dataset.json \
  --evaluation-output .local/mcp-update-results.json
```

The generated report is not written back to the gold dataset. The local approval gate still applies
before each provider request.

For a create-note ordering experiment, use the `topic_hybrid` retrieval path.
It combines semantic ranking with persisted topic and card metadata while retaining canonical chunks
as the only evidence source.

```bash
.venv/bin/python evaluation/retrieval_evaluation.py \
  --dataset evaluation/retrieval_golden_dataset_20.csv \
  --knowledge-base .local/lab-output/knowledge-base.json \
  --output .local/retrieval_golden_dataset_20_results.csv \
  --hybrid-cosine-threshold 0.70 \
  --debug-output .local/retrieval_debugger.html
```

Open the generated debugger HTML locally to choose an evaluation prompt, compare candidate
similarity, and inspect each candidate chunk. Expected chunks have green
borders; retrieved chunks not expected by the golden set have brown borders.

Without `--apply`, create/update writes only `.local/lab-output/note_proposal.json`
for review.

In another terminal, start the Expo client:

```bash
cd apps/mobile
cp .env.example .env
npm install
npm start
```

Press `i`, `a`, or `w` in the Expo terminal to open iOS, Android, or web.
For a physical phone, set `EXPO_PUBLIC_API_URL` to the computer's LAN address
instead of `localhost`.

## Configure Google onboarding

In Google Cloud Console, configure the OAuth consent screen, enable the Google
Drive API, and create OAuth clients for the platforms you run. Request only
`openid`, `email`, `profile`, and `drive.file`.

Configure each platform's public client ID and exact redirect URI once in
`AI_NOTES_GOOGLE_OAUTH_CLIENTS` in `apps/api/.env`; use the shape in
`apps/api/.env.example`. The API provides the appropriate public values to the
Expo client at runtime. Web clients may also need their secret in
`AI_NOTES_GOOGLE_CLIENT_SECRETS`; never put an OAuth secret or Google client ID
in the Expo environment.

The starter native application ID is `com.ainotes.mobile`. Configure the iOS
OAuth client for that bundle ID and the Android client for that package plus
your development/release signing certificate. If Google supplies a platform
redirect scheme, record it in that platform's API configuration and add the
scheme to `apps/mobile/app.json` before generating the native development build.

Generate backend secrets before starting the API:

```bash
.venv/bin/python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
openssl rand -hex 32
```

Use the first value for `AI_NOTES_TOKEN_ENCRYPTION_KEY` and the second for
`AI_NOTES_SESSION_SIGNING_KEY`. Native OAuth should be tested in an Expo
development build because Expo Go does not provide a stable production redirect
identity.

For Drive freshness notifications in deployment, configure
`AI_NOTES_DRIVE_NOTIFICATION_CALLBACK_URL` as the public HTTPS
`/api/v1/drive/notifications` endpoint. The app renews its per-workspace changes
watch during synchronization; notifications only prompt a current Drive fetch and
never carry or persist file content.

```bash
cd apps/mobile
npx expo run:ios
# or: npx expo run:android
```

Configure the server-side Groq integration in `apps/api/.env`:

```bash
AI_NOTES_GROQ_API_KEY=your-groq-api-key
AI_NOTES_GROQ_MODELS=["openai/gpt-oss-20b"]
AI_NOTES_ASSISTANT_MODEL_CONTEXT_WINDOWS={"groq:openai/gpt-oss-20b":131072}
AI_NOTES_QA_POST_RRF_COSINE_THRESHOLD=0.60
AI_NOTES_CREATE_EVIDENCE_BATCH_CHARACTERS=40000
# Create reserves 300 completion tokens per grounded source chunk by default.
AI_NOTES_CREATE_RESERVED_COMPLETION_TOKENS=300
```

New notes are native Google Docs. Markdown `#` through `######` headings are
applied as native Docs heading styles, so they appear in the Google Docs outline.
Assistant Q&A is grounded in notes the user explicitly selects. The same flow
can answer questions, produce summaries, and identify tasks or deadlines. AI changes produce persisted previews and are applied
only after approval; Drive revision checks reject stale proposals. The API key
must never be placed in an Expo environment variable.

Configured personal AI providers generate assistant answers and new-note proposals
through route-specific structured contracts for Q&A, create, update, and merge
operations. Native notes retain canonical chunks
and embeddings for direct retrieval; they do not receive generated cards. Indexed PDF
attachments form the derived knowledge index used by `/create`: the API ranks topic-aware
candidates against the request and sends matching canonical PDF chunks to Groq. Topic-aware
ranking contributes only nearby `core` and `supporting` chunks; when no topic signal matches,
all such PDF chunks are covered. The API packs selected evidence into Groq drafts within the
serialized input budget and 16,384-token output ceiling (54 source chunks at the default 300-token
reserve), then merges them into one cited approval proposal when necessary. For `/update`, the API sends
the deterministic global, folder, and note rule order directly to Groq, which
generates cited section-patch proposals, including upload enrichment.
Users save their own provider and LlamaParse keys in the authenticated workspace;
they are encrypted at rest and never returned by the preferences API. The
workspace AI preferences screen exposes supported model toggles and the OCR tier;
model filtering is request-scoped, so it does not mutate the server's provider
configuration. A configured credential is still required for each provider used
by that user's assistant or ingestion request.
The application-neutral document extraction/chunking, OpenAI-compatible
transport, bounded model fallback, configuration objects, and local embedding
encoder live in the independently installable `packages/ai_kit`
package. Other Python applications can install that directory and supply their
own prompts, response validation, persistence, and authorization. See
[`packages/ai_kit/README.md`](packages/ai_kit/README.md).
SQLite is the local-development default. Set `AI_NOTES_DATABASE_URL` to an
`postgresql+asyncpg://...` URL and `AI_NOTES_AUTO_CREATE_SCHEMA=false` outside
local development, then apply Alembic migrations during deployment.

## MCP and approvals

The optional Streamable HTTP MCP adapter exposes authenticated, notes-only
`ask_knowledge` and proposal-only `add_to_notes` tools. It requires the
canonical MCP host, Auth0 or a personal access token, and server-side mapping
from the verified identity to an existing AI Notes workspace. Add-to-Notes
content is stored in an encrypted, expiring session; it never writes to Drive
directly.

Hosts review grouped proposals through the MCP App resource or the CSRF-protected
browser fallback. A single-use confirmation token binds the reviewed and
selected approval IDs before the existing approval service performs writes.
Stale conflicts return a safe replayable result instead of being retried
automatically. Use [`docs/MCP_VM_TESTING.md`](docs/MCP_VM_TESTING.md) for the
deployment and read-only MCP smoke-test procedure.

All AI changes, including bulk note updates, remain approval-gated. Users can
edit or reject individual proposals, and interrupted approval groups can be
dismissed and resubmitted safely after a refresh. The application never logs
note bodies, file contents, tokens, credentials, or provider payloads.

PDF uploads are converted to Markdown with LlamaParse before entering the normal
chunking and retrieval pipeline. Image sources are rejected. The `document` extra
above is required wherever those conversions run.

Uploads are limited to 25 MB. Supported sources are Markdown, plain text, Google
Docs, and PDFs; image sources are rejected. LlamaParse v2 Fast tier performs cloud PDF
OCR and returns Markdown before normal chunking. Each source owner configures their
personal LlamaParse key in the app; `AI_NOTES_LLAMA_PARSE_API_KEY` is local-lab-only.
Source bytes are written only to a temporary file for the provider SDK and are never
logged or persisted.

Local development uses SQLite at `ai_notes.db`; the VS Code profiles set
`AI_NOTES_AUTO_CREATE_SCHEMA=true` and do not require Docker or PostgreSQL.

The local lab also has an opt-in database retrieval inspector. Use a read-only database
role and an SSH tunnel where needed. Set the URL through your environment; replace
the placeholder below using your usual secret handling method:

```bash
export AI_NOTES_INSPECT_DATABASE_URL='postgresql+asyncpg://readonly@127.0.0.1:5432/ai_notes'
cd apps/api
../../.venv/bin/python -m ai_notes.local_lab inspect-db-retrieval \
  --workspace WORKSPACE_ID --viewer-user-id USER_ID --prompt 'find the note about onboarding' \
  --auto-route
```

`--auto-route` uses the deterministic local intent preprocessor as a fallback router; it does not
call a provider. It reports the inferred strategy, topics, and requested title, then searches the
authorized current workspace index through the shared retrieval service.

To force workspace-wide broad or topic retrieval, set `--retrieval-strategy broad_document`
or `topic_hybrid` without attachment IDs. For selected attachment inspection, repeat
`--attachment-id ID` with either strategy. The selected-attachment topic route uses an embedding
model only when it already exists at the configured local path. Reports are capped and
reflect current database revisions; they do not verify live Drive freshness.

## Verify

```bash
.venv/bin/pytest apps/api/tests
./.venv/bin/ruff check apps/api
cd apps/mobile && npm test
cd apps/mobile && npm run lint && npm run typecheck
cd apps/mobile && npx expo-doctor
```
