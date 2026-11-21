#!/usr/bin/env bash
set -euo pipefail

# Provision a dedicated Cloud Logging bucket and sink for ingestion-worker activity.
# Usage: ./deploy/configure-worker-log-retention.sh <project-id> '<advanced-log-filter>'

project_id=${1:?provide a Google Cloud project ID}
log_filter=${2:?provide the ingestion-worker Cloud Logging filter}
bucket_name=ai-notes-ingestion-worker-7d
sink_name=ai-notes-ingestion-worker-7d
destination="logging.googleapis.com/projects/${project_id}/locations/global/buckets/${bucket_name}"

if ! gcloud logging buckets describe "$bucket_name" --location=global --project="$project_id" >/dev/null 2>&1; then
  gcloud logging buckets create "$bucket_name" \
    --location=global \
    --retention-days=7 \
    --project="$project_id"
fi

if gcloud logging sinks describe "$sink_name" --project="$project_id" >/dev/null 2>&1; then
  gcloud logging sinks update "$sink_name" "$destination" \
    --log-filter="$log_filter" \
    --project="$project_id"
else
  gcloud logging sinks create "$sink_name" "$destination" \
    --log-filter="$log_filter" \
    --project="$project_id"
fi
