# Ingestion, Retrieval, and Note-Action Evaluation Metrics

## Plan Navigation Graph

```mermaid
flowchart TD
    A[Purpose and principles] --> B[Real-time ingestion failure graph]
    B --> C[Cluster evaluation and human review]
    C --> C1[Cap split and evidence report]
    C1 --> D[Note creation and update evaluation]
    D --> E[Retrieval and search evaluation]
    E --> F[Real-time feedback and governance]
    F --> G[Scorecards and rollout gates]
```

## Quick Line Map

- Purpose and principles — line 27
- Real-time ingestion failure graph — line 50
- Cluster evaluation and human review — line 106
- Cap split and local evidence report — line 139
- Note creation and update evaluation — line 155
- Retrieval and search evaluation — line 187
- Real-time feedback and governance — line 208
- Scorecards and rollout gates — line 221

## Purpose and Principles

This specification defines how the product measures quality from source ingestion
through retrieval and AI-assisted note changes. An `indexed` job means the
pipeline completed; it is not, by itself, evidence that extracted text, clusters,
retrieval, or a proposed edit is correct.

All measurements are partitionable by time window, MIME type, source size/page
band, extractor version, embedding model/revision, clusterer version, and
workspace. Workspace views must enforce existing permissions. Telemetry must not
store source text, full embeddings, prompts, or credentials merely for analysis.
Every household/workspace-scoped event includes the normalized actor email and
the workspace/household identifier; system-only events include `scope=system`
and an operation or job correlation ID.

The evaluation hierarchy is:

1. **Operational health:** can the pipeline finish safely and promptly?
2. **Content fidelity:** is the derived text and its citations usable?
3. **Semantic organization:** do clusters group genuinely related evidence?
4. **Retrieval:** does search return the relevant evidence near the top?
5. **Note actions:** are suggestions, scopes, and resulting edits useful and safe?

## Real-Time Ingestion Failure Graph

Use a directed stage graph rather than a single failure counter. Each job attempt
emits a stage transition with `job_id`, source revision, timestamp, stage,
outcome, duration, retry number, error code (when applicable), and component
version.

```mermaid
flowchart LR
    A[Job queued] --> B[Worker claimed]
    B --> C[Source fetched]
    C --> D[Extracted or OCR converted]
    D --> E[Normalized]
    E --> F[Chunks persisted]
    F --> G[Embeddings persisted]
    G --> H[Cluster assigned]
    H --> I[Indexed]
    B --> R[Retry scheduled]
    C --> R
    D --> R
    E --> R
    F --> R
    G --> R
    H --> R
    R --> B
    C --> X[Permanent failure]
    D --> X
    E --> X
    F --> X
    G --> X
    H --> X
    A --> U[Unsupported]
```

For every node and edge, chart these live measures:

- arrivals, completions, and terminal failures per minute;
- queue depth and age, including p50/p95/p99 time waiting before claim;
- stage latency and end-to-end latency at p50/p95/p99;
- transition failure rate: `failed transitions / attempted transitions`;
- retry rate and attempts per eventually indexed job;
- terminal-failure and unsupported-file rates;
- extraction coverage: non-empty extracted text, chunks, and embeddings per
  supported source; and
- embedding completeness: `indexed embeddings / persisted chunks`.

Break down all alerting and dashboards by MIME type, size/page band, source
provider, error code, and extractor/model/clusterer version. Alerts should be
based on a sustained error-rate, latency, or backlog deviation from a rolling
baseline—not an isolated document failure. A graph edge with a sudden drop or a
new error-code concentration identifies the stage to investigate.

The existing operational endpoint supplies job-status aggregates. The failure
graph requires additive per-stage transition telemetry and time-series storage;
it must not change job semantics or expose source contents.

## Cluster Evaluation and Human Review

Today, cluster assignment is an online workspace-local centroid approach: a
chunk joins the nearest compatible cluster when cosine similarity meets the
configured threshold; otherwise it creates a cluster. The threshold is already
configurable through `topic_cluster_similarity_threshold`. Cluster membership is
derived evidence, never a substitute for source chunks or citations.

The clustering algorithm may change, but it must be versioned and evaluated
before it affects note creation. Record, per assignment:

- `clusterer_name`, `clusterer_version`, embedding `model_name` and
  `model_revision`, and configured parameters such as similarity threshold;
- source revision, chunk ID, selected cluster ID, similarity/assignment score,
  and whether a new cluster was created; and
- the candidate algorithm or experiment ID when running a shadow evaluation.

Use human-in-the-loop review on a stratified sample: new clusters, borderline
similarities, large clusters, clusters selected for note creation, changed
algorithms, and low-feedback clusters. Reviewers see bounded citation-aware
chunk previews and label:

- whether sampled members belong together (pairwise related/not-related);
- whether the label represents the members (clear/misleading); and
- whether the cluster is too broad, too fragmented, or contains a sensitive
  cross-topic merge.

Calculate sample-weighted cluster precision (related sampled pairs / reviewed
pairs), cluster purity, label adequacy, and reviewer agreement. Compare a
candidate algorithm against the current one on the same frozen sample and run it
in shadow mode before rollout. A candidate needs an agreed improvement or no
material regression in quality, plus no operational regression, before promotion.

## Cap Split and Local Evidence Report

`topic_cluster_max_members` bounds an online centroid cluster. When a compatible
incoming chunk would exceed the cap, the parent members plus the incoming chunk are
re-clustered into exactly two cosine-centroid children. This work is bounded to one
cluster; it never re-clusters a whole workspace. Record the configured cap, parent
cluster size, child sizes, threshold, embedding revision, and split duration.

The local lab accepts `--cluster-size-cap` and can write `evaluation-report.json`
and Markdown from a JSON prompt list. For each prompt it records the exact selected
cluster and chunk IDs, source locators, chunk text, and source/section diversity.
This enables human review of evidence diversity and citation entailment before a
gold set exists. Recall@k, Precision@k, MRR/nDCG, and note-outcome metrics require
gold relevant chunk IDs and expected note outcomes; the report labels them pending
until those inputs are supplied.

## Note Creation and Update Evaluation

For every `/create`, `/update`, and chat-driven **Add to Notes** request, capture
provenance for evaluation and audit without retaining unnecessary user content:

- request/operation ID, workspace ID, normalized actor email, feature entry
  point (`create`, `update`, or `add_to_notes`), and timestamp;
- selected source IDs and immutable source revision IDs;
- clusters shortlisted and selected, their ranks/scores, and the cited chunk IDs
  ultimately provided as evidence;
- suggested target note(s), suggested edit scope (for example, whole note or
  section path), scope-selection rationale code, and the LLM/model/prompt
  template versions;
- proposal outcome: produced, suppressed (for no match/duplicate/conflict),
  approved, rejected, edited by user, execution-conflicted, or executed; and
- bounded structural deltas only: proposal section IDs, target revision, and
  changed-character/count bands. Do not log full proposed or final note bodies
  for metrics.

Evaluate three linked questions with human review and user outcomes:

| Question | Primary metric | Supporting measures |
| --- | --- | --- |
| Were the selected clusters/evidence appropriate? | evidence relevance rate | citation correctness, cluster-selection agreement |
| Was the suggested edit scope right? | scope agreement rate | over-broad and under-broad scope rates |
| Was the note action useful and safe? | approval-to-execution rate | rejection, user-edit, conflict, undo/correction, and no-op rates |

The approval rate is an outcome signal, not a standalone quality score: it must
be segmented by feature, model/version, document type, and reviewer/user cohort.
For Add to Notes, distinguish a user selecting a target after seeing the answer
from a model-suggested target, so target-selection quality is measurable.

## Retrieval and Search Evaluation

Maintain a versioned, permission-safe gold set. Each case has a query,
workspace-safe corpus snapshot, one or more relevant chunk IDs (and optionally
relevant note IDs), and a judgment source. Evaluate the same corpus snapshot
across lexical, semantic, and hybrid configurations.

For a query with ranked results, and `Rel` as the relevant result set:

- **Recall@k** = `relevant results in top k / |Rel|`.
- **Precision@k** = `relevant results in top k / k`.
- **MRR@k** = reciprocal rank of the first relevant result in the top `k`, or
  zero when none is retrieved; report the mean across queries.

Report metrics at k = 1, 3, 5, and the production retrieval limit. Also report
zero-result rate, citation-validity rate, latency p50/p95, result diversity, and
separate results for keyword, semantic, hybrid, selected-source, and workspace
search. Slice the scores by source type, OCR/native extraction, query intent,
workspace size, and query language. Changes to chunking, OCR, embeddings,
ranking, or permission filtering require a before/after evaluation on this set.

## Real-Time Feedback and Governance

Capture opt-in, low-friction feedback beside search results and assistant
responses: helpful/not helpful, wrong source, missing source, bad citation, bad
cluster, scope too broad/narrow, and edit accepted/rejected/modified. Link it to
an opaque request/result/proposal ID, rank position, component versions, and the
user’s action—never to raw source text by default.

Feedback is a streaming leading indicator, not ground truth. De-duplicate rapid
events, distinguish explicit feedback from inferred behavior, and periodically
sample cases for human adjudication. Escalate negative-feedback spikes by
version or MIME type to the owning stage in the failure graph.

## Scorecards and Rollout Gates

Publish one scorecard per deployed configuration with these sections:

1. Ingestion health: indexed rate, terminal-failure rate, p95 end-to-end
   latency, retry rate, and embedding completeness.
2. Extraction fidelity: sampled citation validity, non-empty coverage, and OCR
   review error rate where applicable.
3. Clustering: reviewed precision/purity, label adequacy, reviewer agreement,
   and selection outcomes.
4. Retrieval: Recall@k, Precision@k, MRR@k, citation validity, latency, and
   real-time feedback.
5. Note actions: evidence relevance, scope agreement, approval/execution,
   correction, conflict, and safety-review outcomes.

Establish baseline values before setting numeric service-level objectives. A
configuration change is eligible for staged rollout only when it preserves
permission and citation guarantees, has no material operational regression, and
meets its pre-agreed quality gate on the frozen evaluation set and sampled human
review. Roll back or disable the changed component when a sustained live metric
breaches its guardrail.
