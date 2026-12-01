# Ingestion Pipeline and RAG Readiness

## Plan Navigation Graph

```mermaid
flowchart TD
    A[Purpose and decisions] --> B[Boundaries and supported inputs]
    B --> C[Ingestion lifecycle]
    C --> D[Extraction contracts]
    D --> E[Storage and citation-aware chunks]
    E --> F[Lexical and semantic indexes]
    F --> G[Hybrid RAG retrieval and citations]
    G --> H[Failures, operations, and observability]
    H --> I[Delivery slices and acceptance criteria]
```

## Quick Line Map

- Purpose and decisions — line 29
- Boundaries and supported inputs — line 59
- Ingestion lifecycle — line 75
- Extraction contracts — line 125
- Storage and citation-aware chunks — line 177
- Semantic embeddings and hybrid search — line 212
- RAG retrieval and citations — line 265
- Failures, operations, and observability — line 299
- Delivery slices and acceptance criteria — line 314

## Purpose and Decisions

This document defines the ingestion pipeline. Its outcome is
reliable, citation-aware hybrid retrieval that makes workspace documents safe
to use as grounded context for the assistant. Native text extraction, heading-aware
chunking, local embeddings, SQLite-safe hybrid retrieval, and LlamaParse
PDF-to-Markdown conversion is implemented; image sources
are rejected; production PostgreSQL
full-text/pgvector indexing remains deferred.

The decisions in this document are:

- Google Drive remains canonical for user-visible files and file metadata.
- PostgreSQL stores derived extraction data, chunks, lexical indexes, job state,
  and audit-safe processing metadata; it never becomes a Drive mirror.
- PDFs are converted to Markdown with each source owner's encrypted **LlamaParse** key;
  image sources are
  rejected.
  The remainder of the pipeline consumes that Markdown through the same
  normalization and chunking path as native Markdown documents.
- Native Markdown and plain-text files are decoded and normalized directly.
- Google Docs are exported as plain text only for this milestone. Preserving
  Google Doc headings, tables, and layout is explicitly deferred.
- Retrieval combines PostgreSQL full-text search and semantic vector search.
- The semantic embedding model is **`BAAI/bge-small-en-v1.5`**, locally hosted,
  English-only, and produces 384-dimensional vectors. It requires no model
  training or fine-tuning for this milestone.
- PostgreSQL `pgvector` stores BGE Small vectors; hybrid retrieval uses
  Reciprocal Rank Fusion (RRF), not raw score addition.

## Boundaries and Supported Inputs

| Source | Drive retrieval | Extraction output | Citation locator | Milestone status |
| --- | --- | --- | --- | --- |
| Markdown (`text/markdown`) | Download media | Normalized Markdown | Heading path and line range | Supported |
| Plain text (`text/plain`) | Download media | Normalized text/Markdown-compatible blocks | Line range | Supported |
| PDF (`application/pdf`) | Download media | LlamaParse Markdown | Markdown heading and line range; page mapping deferred | Supported |
| Google Doc | Export as `text/plain` | Normalized plain text | Exported-text line range; Drive file/revision ID | Supported, text-only |
| PNG/JPEG/TIFF/BMP/WEBP images | No extractor | `unsupported` status | None | Rejected |
| Audio/video/binary files | No extractor | `unsupported` status | None | Deferred |

LlamaParse is deliberately isolated behind a PDF extractor contract. The rest of
the system neither depends on LlamaParse-specific types nor treats generated
Markdown as canonical user content. The PDF stays in Drive; Markdown and page
mapping are derived records.

## Ingestion Lifecycle

```mermaid
flowchart LR
    U[Upload, create, or sync] --> D[Google Drive canonical file]
    D --> J[Persist idempotent extraction job]
    J --> W[Worker claims job]
    W --> M{MIME type}
    M -->|PDF + source-owner key| P[LlamaParse v2 Fast tier OCR to Markdown]
    M -->|Markdown or text| T[Decode and normalize]
    M -->|Google Doc| G[Export plain text and normalize]
    M -->|Unsupported/OCR| X[Record terminal status]
    P --> N[Shared Markdown normalization]
    T --> N
    G --> N
    N --> C[Create citation-aware chunks]
    C --> I[Persist chunks and lexical index]
    I --> E[Asynchronous BGE Small embedding job]
    E --> V[Persist pgvector embedding]
    V --> R[Hybrid retrieval and RAG context]
```

1. A create, upload, content update, or explicit re-index action obtains the
   current Drive item metadata and revision ID.
2. The application persists a job keyed by source, revision/checksum, and
   extractor version. Repeating the same event cannot create duplicate work.
3. A worker claims the job, fetches precisely that source revision from Drive,
   and chooses an extractor solely from the MIME type.
4. The extractor returns a document-shaped result: normalized text,
   structure/section data, and source locators. It must not log file content.
5. The shared normalizer creates stable chunks and persists an extraction/chunk
   checkpoint before embeddings or paid card generation. A retry reuses this
   checkpoint and the checksum-keyed embedding/card records, so completed work
   is not sent to a provider again.
6. An asynchronous embedding job encodes each indexed chunk with BGE Small and
   persists a model-versioned vector; a failed vector job never blocks lexical
   search or exposes a partially indexed source.
7. A new Drive revision marks earlier extraction data stale; retrieval excludes
   stale, deleted, failed, and unauthorized sources.
8. Update suggestions match every indexed upload chunk against permitted note
   chunks and aggregate compact cited evidence for Groq to produce a
   section-level patch proposal. Personal uploads retrieve
   only the uploader's personal notes; folder uploads retrieve folder notes by
   default and add global notes only after an explicit user action; global uploads
   retrieve global notes. Each qualifying target note becomes an independent,
   approval-gated proposal; duplicate, conflict, and no-match decisions create no
   write proposal.

The initial worker may use a PostgreSQL-backed `extraction_jobs` table and
`FOR UPDATE SKIP LOCKED` claiming. This supplies durable retry state without
introducing a queue service before it is operationally justified. The worker
allows three attempts by default, retries only classified transient failures,
and leaves bad-request, authentication, or rate-limit failures out of the attempt loop. Rate
limits are deferred without consuming an attempt. A source revision that is
already indexed is completed as a duplicate without fetching or rebuilding it.
When the queue contains only deferred jobs, the worker uses a 300-second idle
timeout, capped by the next job's due time. Ready work uses a 180-second
recovery timeout. On PostgreSQL, enqueue emits a transaction-safe `NOTIFY`
after the job commit and the worker holds a dedicated `LISTEN` connection, so
newly committed work wakes an idle worker promptly. The durable claim query
remains the source of truth: its bounded timeout recovers from missed
notifications, listener outages, and scheduled retry/quota availability
without requiring a broker.

## Extraction Contracts

The domain-facing result should remain provider-neutral:

```text
ExtractedDocument
  source_revision_id
  extractor_name
  extractor_version
  markdown_or_text
  sections[]
    path
    text
    source_locator
```

### PDF conversion via LlamaParse

The converter downloads original PDF bytes from Drive and invokes the LlamaParse v2 Fast tier
with the source owner's encrypted personal API key. The server environment key is used
only by the local lab, never as a production fallback. The converter writes bytes to an
ephemeral file only because the provider SDK accepts a file path, then consumes Markdown
through the shared normalization path. It never logs or persists source bytes. PDF content
currently keeps heading/line citations only, because page ranges are not inferred from
rendered Markdown. Image sources are rejected before an extraction job is created.
If the source owner has not configured a LlamaParse key, the job is marked
`failed_permanent` with `missing_llamaparse_key`; it is not retried or deferred.

The implementation persists an application-owned LlamaParse extractor-policy
version as `extractor_version`. Any intentional conversion-policy change (for
example, table rendering or OCR configuration) changes that version and
therefore triggers a clean re-extraction rather than silently mixing outputs.

LlamaParse conversion failures are classified as retryable provider/runtime errors,
permanent authentication failures, or permanent malformed/unsupported-document errors. The persisted error code
is safe metadata only; no source text, PDF bytes, or exception payload that may
contain content is logged.

Imported documents and attachments require at least one configured personal AI
provider for derived card generation. If no eligible provider key is available,
the job is marked `failed_permanent` with `missing_provider_key` rather than
silently indexing without cards. Provider rate limits remain deferred separately
and do not consume an ingestion attempt.

### Markdown and Plain Text

Native Markdown and plain text do not need a document-conversion dependency.
They are decoded with an explicit encoding policy, Unicode-normalized, and
parsed into heading-aware sections. Plain text becomes Markdown-compatible
paragraph blocks but is not written back to Drive as Markdown.

### Google Docs

Google Docs are retrieved through Drive export as `text/plain`. The extractor
records the Drive file ID, revision ID, and exported-text line ranges for
citations. The first release intentionally does not promise original headings,
tables, comments, or rich layout. A future export-to-HTML extractor can improve
structure without changing the ingestion, chunking, retrieval, or citation
interfaces.

## Storage and Citation-Aware Chunks

`content_extractions` remains the extraction-level record already present in
the schema. Add a chunk-level table rather than using one large extraction blob
as the direct retrieval unit:

```text
content_chunks
  id                         stable opaque identifier
  workspace_id               tenant boundary and direct query filter
  content_extraction_id      parent extraction
  ordinal                    deterministic order within extraction
  text                       derived searchable text
  section_path               ordered heading path, if known
  page_start / page_end      PDF page provenance, if known
  line_start / line_end      text/Google Doc provenance, if known
  character_start / end      location within normalized extraction
  content_checksum           idempotency and change detection
  search_vector              PostgreSQL tsvector
  created_at / updated_at
```

The uniqueness constraint should cover extraction, ordinal, and chunk checksum.
Chunk identifiers are stable enough for a future `content_embeddings` table but
are never exposed as Drive identifiers.

Chunking is structure-first: split at headings and block boundaries, target a
bounded context size, and use minimal overlap only when a long section needs
splitting. Do not merge unrelated sections just to reach a size target.

PostgreSQL full-text search uses a GIN index over `search_vector`. Search also
combines title/filename matches and authorized topic/tag/folder filtering. The
search abstraction must provide a deterministic SQLite fallback for tests;
PostgreSQL is the production ranking implementation.

## Semantic Embeddings and Hybrid Search

Each completed chunk has at most one active BGE Small embedding for an input
checksum and model revision. The model receives a retrieval representation,
not bare chunk text:

```text
Title: <extensionless Drive filename> — <first root heading, when present>
Section: <heading path>
Content: <chunk text>
```

Use the following fixed configuration:

```text
model:                 BAAI/bge-small-en-v1.5
hosting:               local embedding service
language scope:        English only
embedding dimensions:  384
similarity:            cosine
chunk target:          320 tokens
maximum model input:   448 tokens
chunk overlap:         40 tokens only for forced long-section splits
```

```text
content_embeddings
  id                         stable opaque identifier
  workspace_id               tenant boundary and direct query filter
  content_chunk_id           cited chunk being represented
  model_name / revision      compatibility and re-index control
  input_checksum             detects source/chunk changes
  embedding                  pgvector vector(384), cosine-normalized
  status / error_code        asynchronous job outcome
  created_at / updated_at
```

`workspace_id` is required on both chunks and embeddings, even though it can be
derived through parent relations. The denormalized field permits direct tenant
filtering and indexing for vector search. Every embedding/search query derives
workspace scope from the authenticated session, never a client-trusted ID.
PostgreSQL Row-Level Security is a second enforcement layer, with a
transaction-local authorized workspace setting. Deleted, stale, and incomplete
records are excluded from both lexical and vector retrieval.

Semantic search returns the nearest authorized BGE Small candidates by cosine
distance. Lexical and semantic search each return their top 50 candidates; RRF
with `k = 60` combines ranks, then deduplicates overlapping chunks and selects
the best 8–15 chunks within the model-context budget. Raw FTS and vector scores
are never added because their scales are incompatible. Approximate vector index
settings must preserve recall after workspace filtering by using iterative scans
or an expanded candidate pool.

## RAG Retrieval and Citations

For a workspace question, retrieval performs these steps:

1. Authenticate and establish workspace ownership before querying derived text.
2. Filter out deleted, stale, incomplete, and inaccessible sources.
3. Run authorized lexical and vector searches in parallel.
4. Fuse rankings with RRF, then deduplicate near-overlapping chunks and diversify
   across documents.
5. Fit the final chunks into a fixed model-context budget.
6. Pass only opaque source references and selected chunk text to the AI provider.
7. Validate every returned reference against the chunks supplied to the model.

The server turns an opaque source reference into a user citation containing the
Drive file ID, document title, revision, and page/section/line range. The model
cannot invent a citation outside the retrieved context.

```mermaid
sequenceDiagram
    participant U as User
    participant API as API / authorization
    participant S as Retrieval service
    participant PG as PostgreSQL FTS and pgvector
    participant AI as AI provider
    U->>API: Ask workspace question
    API->>S: Authorized query and workspace
    S->>PG: Filtered lexical and vector searches
    PG-->>S: Citation-aware hybrid candidates
    S->>AI: Prompt plus opaque source refs
    AI-->>S: Answer plus source refs
    S-->>API: Validated citations
    API-->>U: Grounded answer
```

## Failures, Operations, and Observability

Processing states are `pending`, `fetching`, `extracting`, `chunking`, and
`indexed`. Terminal or intervention states are `unsupported`, `ocr_required`,
`failed_retryable`, `failed_permanent`, `stale`, and `deleted`.

Retries use bounded exponential backoff. An explicit re-index endpoint creates
a new job; it never mutates historical derived output in place. New source
revisions supersede old searchable chunks atomically.

Every worker, Drive, extraction, and retrieval log includes `workspace_id`,
normalized `actor_email`, and a request/job correlation ID. Logs describe the
operation in a few words and contain neither tokens, raw document content,
full provider payloads, nor source-file bytes.

## Delivery Slices and Acceptance Criteria

1. **Contracts and persistence:** introduce job/chunk/embedding schema, typed
   extractor and search contracts, migration, state transitions, and tests.
2. **Native text path:** implement Markdown/plain-text download, normalization,
   structural chunking, and PostgreSQL/SQLite lexical-search adapters.
3. **LlamaParse PDF path:** complete the isolated source-to-Markdown extractor,
   extractor-version tracking, focused PDF/formula regression coverage, and later
   add item-level PDF page provenance mapping.
4. **Semantic index:** add the local BGE Small provider, pgvector migration,
   checksummed embedding jobs, workspace isolation, and hybrid RRF tests.
5. **Google Docs text path:** add Drive plain-text export and line citations.
6. **Complete — retrieval and assistant integration:** workspace search and
   retrieval-grounded assistant requests use server-validated citations and
   Drive-backed revision checks before retrieved chunks become model context.
7. **Operations:** add retries, re-index controls, extraction status, metrics,
   and safe structured logs.

The milestone is complete when repeated work is idempotent; revision changes
cannot return stale chunks; Markdown/text, PDF, and Google Docs yield usable
citations; unauthorized or trashed sources cannot appear; LlamaParse and embedding
failures are observable and retryable when appropriate; PostgreSQL uses indexed
lexical and vector queries; and all citations returned by the assistant validate
against supplied retrieval chunks.

## Deferred Work

- OCR quality/language configuration and evaluation for images and scanned PDFs.
- Rich-structure Google Docs extraction through HTML export.
- Multilingual embeddings and re-embedding with a future model version.
- Cross-encoder reranking after hybrid-quality evaluation.
- Broad Drive indexing, local Drive metadata mirroring, and unrestricted AI
  access to workspace content.

Future embedding models write a new, versioned embedding set for the same stable
`content_chunks`. They augment—not replace—the lexical and citation baseline
defined here.
