# Retrieval and Router Evaluation Implementation Plan

## Plan Navigation Graph

```mermaid
flowchart TD
    A[Scope and dataset contract: done] --> B[HTML debugger missing-chunk styling: done]
    A --> C[Local-lab dataset runner: done]
    B --> D[Tests and verification: done]
    C --> D
    D --> E[Documentation and rollout: done]
```

## Quick Line Map

- Scope and dataset contract — line 22
- HTML debugger missing-chunk styling — line 39
- Local-lab dataset runner — line 53
- Tests and verification — line 72
- Documentation and rollout — line 85

## Scope and Dataset Contract

Implemented in `evaluation/retrieval_router_dataset.csv` and
`evaluation/router_retrieval_evaluation.py`. The runner uses the existing
`evaluation/knowledge-base-semantic-description-v4.json` and `evaluation/chunks.csv`.
Do not ingest sources, regenerate chunks, or rebuild clusters. Approval-gated LLM router batches
are the sole provider calls. The three expected retrieval pipelines are `qa_hybrid`,
`strict_metadata`, and `semantic_cluster`; the two expected top-level query-router
outcomes are `answer_from_notes` and `create_note`.

Treat expected columns as immutable gold labels during a run. Populate the observed
columns in a separate result CSV so reruns do not overwrite the gold set. Calculate
retrieval precision as matched expected chunks divided by retrieved chunks, recall as
matched expected chunks divided by expected chunks, and router accuracy per row as
`1.0` for an exact expected/actual route match and `0.0` otherwise. An omitted retrieval
limit expands to `max(8, expected chunk count)` for that case, so broad gold labels remain reachable.

## HTML Debugger Missing-Chunk Styling

Implemented in `evaluation/retrieval_evaluation.py`: the debugger case payload has an explicit `missing` Boolean derived from
`expected && !retrieved`. It adds a red border class and legend entry for missing chunks,
while preserving green for expected-and-retrieved chunks and brown for retrieved
extras. Apply mutually exclusive presentation precedence: missing, matched expected,
retrieved extra, then neutral.

The explanatory text and accessible labels make color non-exclusive. Focused tests verify
the missing state and that a missing expected chunk remains
visible even when its cluster was not selected. If the current report only renders
known clusters, include a small synthetic “Missing expected chunks” group rather than
silently omitting orphaned gold IDs.

## Local-Lab Dataset Runner

Implemented as `python -m ai_notes.local_lab evaluate`. The command accepts dataset, knowledge-base, chunk-catalog,
result, and optional debugger-output paths. Parse and validate all required headers,
unique task IDs, JSON chunk arrays, count consistency, known chunk IDs, pipeline names,
and router labels before running any case.

For each row, send a provider-backed top-level router batch, record `query_router_taken`, and validate
the returned exact title/topic/equation/table metadata before dispatching to the declared retrieval
pipeline using the frozen knowledge base. Strict-metadata retrieval receives those provider-returned
filters. Keep router measurement
and retrieval measurement separate: a router miss remains visible even when the forced
pipeline retrieves the right chunks. The result CSV is the forced-pipeline diagnostic
with the independent end-to-end route measurement.

Write results atomically and preserve input ordering. Router batches use the existing local
approval and transcript safeguards. Emit short system-scope logs with an operation ID and task
counts, without query or chunk contents.

## Tests and Verification

Added `apps/api/tests/test_router_retrieval_evaluation.py` with tests for schema validation, all three pipeline dispatches, provider route labels,
precision/recall calculations, dynamic retrieval limits, unknown chunk IDs,
atomic output, deterministic row ordering, provider-batch validation, and strict-filter use.
The tests use a tiny in-memory frozen knowledge base and fake provider responses; they never
download models or call an external provider.

`py_compile`, CSV/JSON validation, and diff checks pass. The repository does not currently
contain `.venv`, and the host Python does not have pytest or API dependencies installed, so
the focused pytest run is currently environment-blocked; no model was downloaded and no
provider or Qwen call was made.

## Documentation and Rollout

Updated `docs/ARCHITECTURE.md` so the local-lab flow shows query
routing, three retrieval dispatches, result metrics, and the debugger's missing-chunk
state. The gold input remains immutable and generated results are written separately.

Run the evaluator with:

```bash
PYTHONPATH=apps/api/src:packages/ai_kit/src python3 -m ai_notes.local_lab evaluate \
  --knowledge-base evaluation/knowledge-base-semantic-description-v4.json \
  --dataset evaluation/retrieval_router_dataset.csv \
  --chunk-catalog evaluation/chunks.csv \
  --evaluation-output evaluation/retrieval_router_results.csv \
  --debug-output evaluation/retrieval_router_debugger.html
```

The command requires the project's installed runtime dependencies, local embedding model, and a
configured provider key. It asks for approval before each LLM router batch.

The feature is rolled out as a local-only command. Before using it as a baseline, compare
its output with the existing evaluator on overlapping `qa_hybrid` cases and review route
disagreements.
