# MCP Increment 3 VM Testing Runbook

> **Purpose:** Verify the deployed, read-only `ask_knowledge` MCP endpoint on a
> staging VM before starting Increment 5. This is a production-like test, not a
> production enablement.
>
> **Completed prerequisites:** an Auth0 test user exists and the MCP settings
> have been populated in the local `.env.mcp` file. Never commit, print, or
> paste that file into this document, shell history, issue, or chat.

## Plan Navigation Graph

```mermaid
flowchart TD
    A[Completed prerequisites] --> B[1. Confirm test identities and Auth0 API]
    B --> C[2. Put MCP settings in VM .env.production]
    C --> D[3. Deploy and check API health]
    D --> E[4. Verify public unauthenticated behavior]
    E --> F[5. Connect an authenticated MCP host]
    F --> G[6. Run read-only, isolation, and rejection checks]
    G --> H[7. Record evidence or disable MCP]
```

## Quick Line Map

- Scope and completed prerequisites — line 1
- Scope and safety rules — line 36
- Test facts to confirm — line 48
- VM configuration — line 71
- Deploy and health checks — line 130
- Unauthenticated public checks — line 154
- Authenticated host checks — line 180
- Isolation and negative checks — line 239
- Logs, evidence, and disable procedure — line 256

## Scope and Safety Rules

- Test only Increment 3. The server must advertise **only** `ask_knowledge`.
  `add_to_notes` and `confirm_add_to_notes` must not be present or callable.
- Use a staging VM, Auth0 test tenant, test AI Notes workspace, and synthetic
  test note content. Do not use customer content or a production Auth0 tenant.
- The endpoint is read-only. Do not use this test to attempt Drive writes,
  proposals, approval, or arbitrary database access.
- The Compose deployment reads `/srv/ai-note-taker/.env.production`, not
  `.env.mcp`. `.env.mcp` is a source of values only; its values must be entered
  into the VM's `.env.production` without revealing secrets in the terminal.

## 1. Confirm Test Facts

Before enabling MCP on the VM, confirm all of the following.

1. The Auth0 test user's verified email exactly matches the email of an
   existing AI Notes user with an existing workspace. Auth0 `email_verified`
   must be `true`; the MCP service does not create a user or workspace from an
   Auth0 login.
2. The Auth0 API has the identifier/audience equal to the canonical MCP URL,
   for example `https://api.staging.example.com/mcp`, and grants `notes:read`
   to the test user/client.
3. The Auth0 issuer and JWKS URL are for the test tenant. Dynamic client
   registration remains disabled unless a chosen host demonstrably requires it.
4. Every configured host/App origin and OAuth callback is an exact URL supplied
   by that host. Do not use wildcards. Public host/App origins must use HTTPS;
   a loopback HTTP callback is permitted only when required by a native client
   such as Codex CLI.
5. Create a synthetic test note in the test user's workspace containing a
   unique, non-sensitive phrase, such as `MCP-VM-SENTINEL amber-pine-47`. Wait
   until that note is indexed before the authenticated query below.
6. If testing isolation, prepare a second Auth0 test user mapped to a separate
   AI Notes workspace. It must not be a member of the first workspace.

## 2. Put the MCP Configuration on the VM

SSH to the staging VM and work in the deployed checkout:

```bash
cd /srv/ai-note-taker
sudoedit .env.production
```

Copy the values already prepared in `.env.mcp` into `.env.production`. The
required variable names are below; retain the exact JSON-list syntax for the
three allowlist variables. Replace the example domains with the actual staging
values. Do not copy this example over existing non-MCP configuration.
For the Codex-first test, use the host/app/callback values in step 5 instead of
the generic HTTPS allowlist example below.

```dotenv
AI_NOTES_MCP_ENABLED=true
AI_NOTES_MCP_CANONICAL_URL=https://api.staging.example.com/mcp
AI_NOTES_MCP_AUTH0_DOMAIN=your-test-tenant.us.auth0.com
AI_NOTES_MCP_AUTH0_ISSUER=https://your-test-tenant.us.auth0.com/
AI_NOTES_MCP_AUTH0_AUDIENCE=https://api.staging.example.com/mcp
AI_NOTES_MCP_AUTH0_JWKS_URL=https://your-test-tenant.us.auth0.com/.well-known/jwks.json
AI_NOTES_MCP_AUTH0_CLAIM_NAMESPACE=https://ai-notes.example.com/mcp
AI_NOTES_MCP_REQUIRED_SCOPE=notes:read
AI_NOTES_MCP_ALLOWED_HOST_ORIGINS=["https://exact-host-origin.example"]
AI_NOTES_MCP_ALLOWED_APP_ORIGINS=["https://exact-app-origin.example"]
AI_NOTES_MCP_OAUTH_CALLBACK_URLS=["https://exact-host-callback.example/callback"]
AI_NOTES_MCP_DYNAMIC_CLIENT_REGISTRATION_ENABLED=false
AI_NOTES_MCP_USER_ACCESS_POLICY=require_client_grant
AI_NOTES_MCP_CLIENT_ACCESS_POLICY=deny_all
```

Secure the file and check only that the keys exist. This check deliberately
does not echo values.

```bash
chmod 600 .env.production
for name in \
  AI_NOTES_MCP_ENABLED \
  AI_NOTES_MCP_CANONICAL_URL \
  AI_NOTES_MCP_AUTH0_ISSUER \
  AI_NOTES_MCP_AUTH0_AUDIENCE \
  AI_NOTES_MCP_AUTH0_JWKS_URL \
 AI_NOTES_MCP_AUTH0_CLAIM_NAMESPACE \
  AI_NOTES_MCP_REQUIRED_SCOPE \
  AI_NOTES_MCP_ALLOWED_HOST_ORIGINS \
  AI_NOTES_MCP_ALLOWED_APP_ORIGINS \
  AI_NOTES_MCP_OAUTH_CALLBACK_URLS; do
  if grep -q "^${name}=" .env.production; then
    printf '%s: present\n' "$name"
  else
    printf '%s: MISSING\n' "$name"
  fi
done
```

Expected result: every key reports `present`. If any is missing, stop and
correct `.env.production`; do not enable the endpoint with incomplete Auth0
configuration.

## 3. Deploy the API and Check Its Health

Run the normal API deployment sequence. The migration command is safe even
when the current release has no unapplied migration.

```bash
cd /srv/ai-note-taker
git pull
docker compose --env-file .env.production -f compose.production.yaml build api
docker compose --env-file .env.production -f compose.production.yaml run --rm api alembic -c alembic.ini upgrade head
docker compose --env-file .env.production -f compose.production.yaml up -d --no-deps --force-recreate api
docker compose --env-file .env.production -f compose.production.yaml ps api
curl --fail --show-error https://api.staging.example.com/api/v1/health
```

Replace `api.staging.example.com` with the hostname from
`AI_NOTES_MCP_CANONICAL_URL`. Expected result: the `api` service is running and
the health request returns HTTP 200. If it fails, inspect only privacy-safe API
logs before changing any configuration:

```bash
docker compose --env-file .env.production -f compose.production.yaml logs --tail=200 api
```

## 4. Verify the Public, Unauthenticated Boundary

Set a shell variable containing only the public canonical URL; it is not a
credential. Then run the following from the VM or another network location
that reaches the staging API.

```bash
API_ORIGIN=https://api.staging.example.com
MCP_URL="$API_ORIGIN/mcp"
curl --fail --show-error "$API_ORIGIN/.well-known/oauth-protected-resource/mcp"
curl --include --request POST "$MCP_URL" \
  --header 'content-type: application/json' \
  --data '{}'
```

Expected results:

1. The metadata request returns HTTP 200 and identifies the canonical MCP
   resource and test Auth0 authorization server.
2. The empty unauthenticated `POST /mcp` returns HTTP 401 and includes a
   `WWW-Authenticate` header with `resource_metadata`.
3. No tool output or note content appears in either response.

The protected-resource metadata endpoint is always
`https://<API-host>/.well-known/oauth-protected-resource/mcp`.

The reverse proxy must preserve the public canonical `Host` header. The MCP
transport rejects any other authenticated request with HTTP 421 as
DNS-rebinding protection.

## 5. Connect Authenticated MCP Hosts

Use Cursor Desktop first. It is the current VM smoke-test client and must
complete the full check in this runbook, including the isolation and negative
checks in step 6. Use a pre-registered Auth0 Native application and its public
client ID; do not provide a client secret. Cursor's desktop OAuth callback is
an intentional loopback-HTTP exception to the HTTPS-only public-origin policy.

Set these values in the VM `.env.production` for the current Cursor Desktop
test. There is no MCP App in Increment 3, so the App-origin list is empty. The
current application defines but does not yet enforce these allowlists; Auth0's
Allowed Callback URLs is the effective OAuth redirect allowlist today.

```dotenv
AI_NOTES_MCP_ALLOWED_HOST_ORIGINS=["https://www.cursor.com"]
AI_NOTES_MCP_ALLOWED_APP_ORIGINS=[]
AI_NOTES_MCP_OAUTH_CALLBACK_URLS=["http://localhost:8787/callback"]
```

Do not escape the colon as `https\://`. In Auth0 Dashboard, open
**Applications → Applications → the Cursor Native application → Settings**;
copy its **Client ID** and add `http://localhost:8787/callback` to **Allowed
Callback URLs**, then save. The Client ID is not the Auth0 tenant/domain name.

Configure Cursor with the canonical endpoint and the copied public Client ID:

```json
{
  "mcpServers": {
    "ai-notes-staging": {
      "url": "https://api.staging.example.com/mcp",
      "auth": {
        "CLIENT_ID": "YOUR_AUTH0_CURSOR_CLIENT_ID",
        "scopes": ["notes:read"]
      }
    }
  }
}
```

Place the JSON in `.cursor/mcp.json` for a project-specific connection or
`~/.cursor/mcp.json` for a personal connection. Restart/reload Cursor if it
does not appear, then complete Auth0 sign-in with the configured test user and
approve `notes:read`. Confirm Cursor discovers exactly one tool,
`ask_knowledge`, and ask:
“Using AI Notes only, what is the value of `MCP-VM-SENTINEL`? Include the
citation.”

Expected result: the answer contains `amber-pine-47` and a citation pointing
to the synthetic test note. The result must identify
`ai_notes.ask_knowledge` as its origin. A response based on general knowledge,
an uncited response, or any write/proposal tool is a failure.

This runbook currently tests Cursor only. Cursor accessibility was confirmed on
2026-11-28 and satisfies the initial deployed Increment 3 gate. The broader
host matrix—Claude, ChatGPT, and one generic Streamable-HTTP MCP client—remains
follow-up verification. When those clients are available, run the compact
discovery, sentinel-query, citation, and no-write-tool smoke test for each.

## 6. Run Isolation and Negative Checks

Run each check before declaring Increment 3 verified on the VM.

| Check | Action | Passing result |
| --- | --- | --- |
| Unauthenticated access | Repeat the empty `POST /mcp` from step 4. | HTTP 401; no note content. |
| Wrong user/workspace | Sign in as the second test user and ask for the sentinel phrase or first user's test-note title. | `no_evidence`/no answer; no citation or content from the first workspace. |
| Expired/revoked access | Revoke the test connection/token in the AI Notes website, then retry its request. | Authentication fails; no cached answer/content is returned. |
| Missing scope | Use an Auth0 client/user without `notes:read`, then reconnect. | Authentication/authorization fails; the tool is not executed. |
| Tool surface | Inspect discovered tools after successful connection. | Exactly `ask_knowledge`; it is marked read-only. |
| Empty/invalid question | Submit an empty question or one over the host's normal limit. | Bounded invalid-request result; no server error or data disclosure. |

Do not test a forged JWT by creating or modifying tokens manually. The automated
suite already covers issuer, audience, signature, key ID, expiry, and JWKS
rotation; live VM testing verifies the real Auth0 and host integration.

## 7. Record Evidence, Then Disable or Proceed

Record only metadata, status codes, timestamps, request IDs, and pass/fail
outcomes in the Increment 3 work log. Never record bearer tokens, personal
access tokens, raw note bodies, or full log output. Capture the following:

- deployed Git revision and staging API hostname;
- Auth0 test tenant/API identifier (not credentials);
- protected-resource metadata status and unauthenticated `401` result;
- each tested host and its connection outcome;
- read-only tool discovery result;
- synthetic-note citation result;
- isolation, revoked/expired, and missing-scope outcomes;
- API request IDs for any failure, plus a redacted log reference.

If any check fails—or when the test window ends—disable the endpoint without
rolling back migrations:

```bash
cd /srv/ai-note-taker
sudoedit .env.production
# Change only: AI_NOTES_MCP_ENABLED=false
docker compose --env-file .env.production -f compose.production.yaml up -d --no-deps --force-recreate api
curl --fail --show-error https://api.staging.example.com/api/v1/health
```

Increment 5 may begin only after every check above passes and the evidence is
recorded in `docs/MCP_EXECUTION_PLAN.md`. No application state-flow diagram
change is required for this runbook: it documents verification of the existing
read-only MCP flow rather than changing runtime behavior.
