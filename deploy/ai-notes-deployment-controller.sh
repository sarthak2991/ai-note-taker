#!/usr/bin/env bash
# Runs only on the VM. It owns Docker; the public API only owns queue records.
set -euo pipefail

: "${AI_NOTES_CONTROLLER_API_URL:?set controller API URL}"
: "${AI_NOTES_DEPLOYMENT_CONTROLLER_TOKEN:?set controller token}"

project_directory="${HOME}/src/ai-note-taker"

api() {
  curl --fail --silent --show-error \
    --header "X-AI-Notes-Controller-Token: ${AI_NOTES_DEPLOYMENT_CONTROLLER_TOKEN}" \
    --header "Content-Type: application/json" "$@"
}

finish() {
  local operation_id="$1" state="$2" message="$3"
  api --request POST --data "{\"status\":\"${state}\",\"message\":\"${message}\"}" \
    "${AI_NOTES_CONTROLLER_API_URL}/api/v1/internal/docker/controller/operations/${operation_id}" >/dev/null || true
}

while true; do
  operation="$(api --request POST "${AI_NOTES_CONTROLLER_API_URL}/api/v1/internal/docker/controller/claim" || true)"
  if [[ -z "${operation}" || "${operation}" == "null" ]]; then sleep 300; continue; fi
  operation_id="$(printf '%s' "${operation}" | sed -n 's/.*"id":"\([^"]*\)".*/\1/p')"
  service="$(printf '%s' "${operation}" | sed -n 's/.*"service":"\([^"]*\)".*/\1/p')"
  action="$(printf '%s' "${operation}" | sed -n 's/.*"action":"\([^"]*\)".*/\1/p')"
  if [[ -z "${operation_id}" || ( "${action}" != build && "${action}" != restart ) ]]; then continue; fi

  if [[ "${action}" == build ]]; then
    command=(docker compose --env-file .env.production -f compose.production.yaml build --quiet "${service}")
  elif [[ "${service}" == api ]]; then
    command=(bash -c 'docker compose --env-file .env.production -f compose.production.yaml run --rm migrate && docker compose --env-file .env.production -f compose.production.yaml up --detach --no-deps --force-recreate api')
  else
    command=(docker compose --env-file .env.production -f compose.production.yaml up --detach --no-deps --force-recreate "${service}")
  fi
  setsid bash -c 'cd "$1" && shift && exec "$@"' bash "${project_directory}" "${command[@]}" &
  child_pid=$!
  cancelled=false
  while kill -0 "${child_pid}" 2>/dev/null; do
    if [[ "$(api "${AI_NOTES_CONTROLLER_API_URL}/api/v1/internal/docker/controller/pending" || true)" == *'"pending":true'* ]]; then
      kill -TERM -- "-${child_pid}" 2>/dev/null || true
      wait "${child_pid}" || true
      finish "${operation_id}" cancelled "Superseded by a newer operation"
      cancelled=true
      break
    fi
    sleep 2
  done
  if [[ "${cancelled}" == false ]]; then
    if wait "${child_pid}"; then finish "${operation_id}" completed "Operation completed"; else finish "${operation_id}" failed "Operation failed"; fi
  fi
done
