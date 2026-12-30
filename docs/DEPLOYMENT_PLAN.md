# Google Cloud + Vercel Deployment Plan

## Plan Navigation Graph

```mermaid
flowchart TD
    A[Prerequisites] --> B[Target architecture]
    B --> C[Phase 1: Google Cloud foundation]
    C --> D[Phase 2: Production deployment assets]
    D --> E[Phase 3: Backend, retention, and controller deployment]
    E --> F[Phase 4: Vercel frontend]
    F --> G[Phase 5: Google OAuth and Drive]
    G --> H[Phase 6: Verification and operations]
    H --> I[Rollback and recovery]
```

## Quick Line Map

- Goal and deployment decisions — line 29
- Target architecture — line 48
- Phase 1: Google Cloud foundation — line 77
- Phase 2: Production deployment assets — line 179
- Phase 3: Backend and deployment controller — line 209
- Phase 4: Vercel frontend — line 380
- Phase 5: Google OAuth and Drive — line 407
- Phase 6: Verification and operations — line 422
- Rollback and recovery — line 447

## Goal and Deployment Decisions

Deploy the Expo web client on Vercel and host the FastAPI API, PostgreSQL
database, one durable ingestion worker, and one low-privilege retention worker on a Google Compute Engine (GCE)
VM. The worker performs long-running Drive fetches, document conversion, and
local embedding work, so it must not run as a Vercel function.

Use a persistent external IPv4 address and a stable API hostname such as
`api.<owned-domain>`. A temporary DNS hostname may be used before a custom
domain is available. Do not use a bare IP address for the browser API URL: a
trusted HTTPS hostname is required for normal browser security and Google
Drive notification callbacks.

The application is resource-intensive during document extraction and embedding.
Select a GCE machine type with enough CPU, memory, and persistent disk for its
expected workload; an `e2-standard-4`-class VM is a reasonable starting point.
The Google Cloud free tier is not a suitable production sizing guarantee for
this workload. Enable budget alerts before provisioning chargeable resources.

## Target Architecture

```mermaid
flowchart LR
    U[Browser] -->|HTTPS| V[Vercel: Expo web export]
    V -->|HTTPS API calls| C[Caddy on GCE VM]
    C --> A[FastAPI API container]
    A --> P[(PostgreSQL container)]
    W[Ingestion worker container] --> P
    R[Retention worker container] -->|limited derived-index access| P
    X[MCP expiry worker container] -->|column-limited expiry cleanup| P
    W -->|backend OAuth credential| G[Google Drive]
    A --> G
    A --> L[Groq]
    C -->|Drive notification callback| G
    B[Cloud Storage backup bucket] <-. encrypted database dumps .-> P
    M[Cloud Monitoring and Logging] -.-> C
```

| Component | Initial URL or exposure | Responsibility |
| --- | --- | --- |
| Web frontend | `https://<vercel-project>.vercel.app` | Static Expo web export |
| Backend API | `https://api.<domain>` | FastAPI, Drive callback, TLS |
| Database | Docker-internal only | PostgreSQL; never publicly exposed |
| Ingestion worker | Docker-internal only | Drive fetch, extraction, and ingestion jobs |
| Retention worker | Docker-internal only | Six-hour stale derived-index cleanup; no Drive/OAuth access |
| MCP expiry worker | Docker-internal only | Clears expired encrypted MCP selections and rejects pending proposals through column-limited grants |
| Backups | Private Cloud Storage bucket | Encrypted PostgreSQL backup copies |

## Phase 1: Google Cloud Foundation

1. In Google Cloud, create a Compute Engine VM running Ubuntu LTS in the
   intended region. Attach a sufficiently large persistent disk and enable
   automatic disk snapshots or a separate backup process.
2. Reserve a **regional static external IPv4 address** and assign it to the
   VM. Do this before creating the DNS record so the API address does not
   change after a stop/start operation.
3. Create `api.<domain>` as an `A` record pointing to that static IP. Wait for
   DNS to resolve before Caddy requests a TLS certificate.
4. Create VPC firewall rules scoped to a network tag such as `ai-notes-api`:
   - TCP 80 from `0.0.0.0/0` for HTTP-to-HTTPS and certificate issuance;
   - TCP 443 from `0.0.0.0/0` for API traffic and Drive notifications;
   - TCP 22 only from the operator's fixed public IP, or use IAP TCP
     forwarding instead of opening SSH to the internet.
5. Do **not** create firewall rules for 5432 (PostgreSQL), 8000 (FastAPI), or
   the worker. They remain on the internal Docker network.
6. Enable Cloud Monitoring and logging for the VM. Create a budget alert and a
   private Cloud Storage bucket for encrypted database-backup copies.

### VM Bootstrap Startup Script

Create `setup-vm.sh` on the workstation where `gcloud` is installed. The
script supports Ubuntu and Debian, including the Debian 13 VM used for the
initial setup. It removes only prior Docker repository files created by this
bootstrap process, then installs Git, Docker Engine, Buildx, and Compose.

```bash
#!/usr/bin/env bash
set -Eeuo pipefail

exec > >(tee -a /var/log/ai-notes-bootstrap.log) 2>&1
echo "[$(date -Is)] Starting VM bootstrap"
export DEBIAN_FRONTEND=noninteractive

rm -f /etc/apt/sources.list.d/docker.sources
rm -f /etc/apt/sources.list.d/docker.list
. /etc/os-release

case "$ID" in
  ubuntu|debian) DOCKER_DISTRO="$ID" ;;
  *) echo "Unsupported distribution: $ID"; exit 1 ;;
esac

apt-get update
apt-get upgrade -y
apt-get install -y ca-certificates curl git unzip gnupg
install -m 0755 -d /etc/apt/keyrings
curl -fsSL "https://download.docker.com/linux/${DOCKER_DISTRO}/gpg" \
  | gpg --dearmor -o /etc/apt/keyrings/docker.gpg
chmod a+r /etc/apt/keyrings/docker.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/${DOCKER_DISTRO} ${VERSION_CODENAME} stable" \
  > /etc/apt/sources.list.d/docker.list
apt-get update
apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
systemctl enable --now docker
mkdir -p /srv/ai-note-taker
echo "[$(date -Is)] VM bootstrap complete"
```

Attach it to the existing VM and reset the VM from the workstation. In a
multiline command, each trailing `\` must be the final character on its line;
spaces after it cause `gcloud` to reject an empty argument.

```bash
gcloud compute instances add-metadata instance-20261101-181419 \
  --zone=us-central1-c \
  --metadata-from-file=startup-script=./setup-vm.sh
gcloud compute instances reset instance-20261101-181419 --zone=us-central1-c
```

After reconnecting to the VM, verify the completed bootstrap and allow the
current SSH user to run Docker without `sudo`. Reconnect again after changing
the group.

```bash
sudo tail -n 100 /var/log/ai-notes-bootstrap.log
sudo docker run --rm hello-world
docker compose version
sudo usermod -aG docker "$USER"
exit
```

`hello-world` downloads and runs Docker's small official test image, then
removes its temporary container because of `--rm`.

### Bootstrap Issues Encountered and Resolved

| Symptom | Cause | Resolution |
| --- | --- | --- |
| `gcloud ... unrecognized arguments` | A line-continuation backslash had spaces after it; the instance name was also duplicated in the attempted command. | Use the command above with the VM name exactly once and no characters after a continuation `\`. |
| `Malformed stanza ... docker.sources (type)` | The initial Docker repository used an incompatible `.sources` file format on the Debian VM. | Remove `docker.sources`; use the `.list` repository format in the current script. |
| `gpg: command not found` | The script imported Docker's key before installing GnuPG. | Install `gnupg` in the initial APT package list. |
| `Unable to acquire the dpkg frontend lock ... are you root?` | An interactive APT command was run without administrator privileges, not because a lock needed deletion. | Prefix interactive package commands with `sudo`; never remove APT/DPKG lock files. |

To rerun the configured script for troubleshooting without resetting the VM:

```bash
sudo google_metadata_script_runner startup
sudo journalctl -u google-startup-scripts.service --no-pager
```

## Phase 2: Production Deployment Assets

The production assets are now included and must be reviewed before the first
live deployment:

- `apps/api/Dockerfile` builds three Python 3.12 targets: an `api` image with
  the local cross-encoder runtime but no OCR dependencies, a `worker` image with
  extraction/ML dependencies, and a minimal `model-init` image that downloads models;
- `compose.production.yaml` starts `api`, `worker`, `retention-worker`, `postgres`, `caddy`, and a
  one-time `model-init` service; it publishes only Caddy ports 80/443;
- `Caddyfile` obtains HTTPS certificates for `AI_NOTES_API_HOSTNAME` and
  proxies requests to the API container; and
- `.env.production.example` lists every deployment value without real secrets.

`model-init` downloads the public BGE embedding model and the MS MARCO
cross-encoder once into a named volume. The API and worker mount that volume
read-only; the API uses the cross-encoder to rerank `/create` evidence. Its first
run needs outbound internet access; later restarts reuse the persisted models.
For an HTTP-only release, build and recreate only `api`; this avoids rebuilding
the extraction worker:

```bash
docker compose --env-file .env.production -f compose.production.yaml build api
docker compose --env-file .env.production -f compose.production.yaml up -d --no-deps api
```

The API and worker dependency layers use only their `pyproject.toml` manifests
as cache keys. Source-only changes therefore rebuild the local packages without
redownloading their Python dependencies.

## Phase 3: Backend and Deployment Controller

After the production assets exist and Docker has been verified, clone the
repository as the deployment user and create the VM-only secret file:

```bash
sudo mkdir -p /srv/ai-note-taker
sudo chown "$USER" /srv/ai-note-taker
git clone <repository-ssh-url> /srv/ai-note-taker
cd /srv/ai-note-taker
cp .env.production.example .env.production
chmod 600 .env.production
```

Set these values in `.env.production`; do not commit the file or copy it to
Vercel:

```dotenv
AI_NOTES_ENVIRONMENT=production
AI_NOTES_API_HOSTNAME=api.<domain>
AI_NOTES_POSTGRES_PASSWORD=<long-random-password>
AI_NOTES_DATABASE_URL=postgresql+asyncpg://ai_notes:<password>@postgres:5432/ai_notes
AI_NOTES_INGESTION_DATABASE_URL=postgresql+asyncpg://ai_notes_ingestion:<distinct-password>@postgres:5432/ai_notes
AI_NOTES_RETENTION_DATABASE_URL=postgresql+asyncpg://ai_notes_retention:<distinct-password>@postgres:5432/ai_notes
AI_NOTES_MCP_EXPIRY_DATABASE_URL=postgresql+asyncpg://ai_notes_mcp_expiry:<distinct-password>@postgres:5432/ai_notes
AI_NOTES_AUTO_CREATE_SCHEMA=false
AI_NOTES_INSTALL_ML_DEPS=false
AI_NOTES_CORS_ORIGINS=["https://<vercel-project>.vercel.app"]
AI_NOTES_DRIVE_NOTIFICATION_CALLBACK_URL=https://api.<domain>/api/v1/drive/notifications
AI_NOTES_TOKEN_ENCRYPTION_KEY=<Fernet-key>
AI_NOTES_SESSION_SIGNING_KEY=<long-random-secret>
AI_NOTES_DOCKER_OPERATOR_EMAILS=["operator@example.com"]
AI_NOTES_DOCKER_ALLOWED_SERVICES=["api","worker"]
AI_NOTES_DEPLOYMENT_CONTROLLER_TOKEN=<long-random-controller-secret>
AI_NOTES_GOOGLE_OAUTH_CLIENTS=<JSON-object>
AI_NOTES_GOOGLE_CLIENT_SECRETS=<JSON-object keyed by OAuth client ID>
AI_NOTES_GROQ_API_KEY=<secret>
```

After applying migrations, provision the distinct retention role and set its password.
The role may read revision/job metadata and delete only derived index records and
its own operational events; it has no access to OAuth connections or Drive credentials:

```bash
docker compose --env-file .env.production -f compose.production.yaml exec -T postgres \
  psql -U ai_notes -d ai_notes < deploy/postgres-retention-role.sql
docker compose --env-file .env.production -f compose.production.yaml exec -T postgres \
  psql -U ai_notes -d ai_notes -c "ALTER ROLE ai_notes_retention PASSWORD '<distinct-password>';"
```

Provision the ingestion role separately. It can refresh encrypted Google Drive tokens,
claim extraction jobs, and write derived index data, but cannot access API sessions,
AI-provider credentials, approvals, deployment controls, or Drive-root records:

```bash
docker compose --env-file .env.production -f compose.production.yaml exec -T postgres \
  psql -U ai_notes -d ai_notes < deploy/postgres-ingestion-role.sql
docker compose --env-file .env.production -f compose.production.yaml exec -T postgres \
  psql -U ai_notes -d ai_notes -c "ALTER ROLE ai_notes_ingestion PASSWORD '<distinct-password>';"
```

Provision the MCP expiry role after migrations and set its distinct password. It
can inspect only expiry identifiers and timestamps, clear the encrypted selection
and confirmation token, and reject linked pending approvals; it cannot read the
encrypted content or proposal bodies:

```bash
docker compose --env-file .env.production -f compose.production.yaml exec -T postgres \
  psql -U ai_notes -d ai_notes < deploy/postgres-mcp-expiry-role.sql
docker compose --env-file .env.production -f compose.production.yaml exec -T postgres \
  psql -U ai_notes -d ai_notes -c "ALTER ROLE ai_notes_mcp_expiry PASSWORD '<distinct-password>';"
```

The MCP expiry worker receives only its database URL, log level, and polling
interval. Compose does not pass it the shared production environment file.

The retention worker runs every six hours, deletes derived data only after a newer
revision has been indexed successfully for 24 hours, processes bounded batches,
and keeps its privacy-safe activity events for seven days.

Route ingestion-worker stdout collected by Cloud Logging into its own seven-day
bucket. Supply the VM's verified worker-log filter; the example filters the
worker's privacy-safe extraction lifecycle messages:

```bash
./deploy/configure-worker-log-retention.sh <project-id> \
  'resource.type="gce_instance" AND textPayload=~"(Extraction|Document extraction|AI quota)"'
```

The script creates or updates the `ai-notes-ingestion-worker-7d` bucket with a
seven-day retention period and its matching sink. Do not include document text,
tokens, or credentials in the filter or emitted logs.

Generate encryption and signing keys once, retain secure backups, and do not
rotate them casually: rotation invalidates encrypted OAuth refresh tokens
and/or active sessions.

First deployment, after DNS resolves and production assets are available:

```bash
cd /srv/ai-note-taker
docker compose --env-file .env.production -f compose.production.yaml build
docker compose --env-file .env.production -f compose.production.yaml up -d
curl --fail https://api.<domain>/api/v1/health
docker compose --env-file .env.production -f compose.production.yaml ps
```

- Run one worker initially; extraction and embeddings can use substantial CPU
  and memory.
- Persist PostgreSQL data and downloaded model files in named volumes; never
  rely on writable container layers.
- Caddy is the only service that publishes ports 80 and 443.
- Keep PostgreSQL on the VM until the application is deliberately adapted for
  a managed database; this codebase uses `asyncpg` and Alembic.

For an existing VM deployment, update to a release that adds a migration or
controller behavior in this order:

```bash
cd /srv/ai-note-taker
git pull
docker compose --env-file .env.production -f compose.production.yaml build api
docker compose --env-file .env.production -f compose.production.yaml run --rm migrate
docker compose --env-file .env.production -f compose.production.yaml up -d --no-deps --force-recreate api
curl --fail https://api.<domain>/api/v1/health
```

The one-time `migrate` service applies pending Alembic revisions after PostgreSQL
is healthy. A full `up` starts the API and workers only after it succeeds. The
existing API-only deployment command uses `--no-deps`, so it runs `migrate`
explicitly first. Building an image alone does not connect to the database.

### VM deployment controller

Docker operations from the internal UI are queued by the API, then executed by
a separate VM-only controller. The API must never receive the Docker socket or
Docker CLI. Install this controller only after the API migration above has
completed and the API is healthy.

Create a dedicated system user with Docker access, then install the committed
controller script and unit:

```bash
cd /srv/ai-note-taker
sudo useradd --system --create-home --shell /usr/sbin/nologin ai-notes-controller || true
sudo usermod -aG docker ai-notes-controller
sudo install -d -m 700 /etc/ai-notes
sudo install -m 755 deploy/ai-notes-deployment-controller.sh /usr/local/bin/ai-notes-deployment-controller
sudo install -m 644 deploy/ai-notes-deployment-controller.service /etc/systemd/system/ai-notes-deployment-controller.service
```

Create `/etc/ai-notes/deployment-controller.env` using `sudoedit` with mode
`600`. Its token must exactly match `AI_NOTES_DEPLOYMENT_CONTROLLER_TOKEN` in
`.env.production`; it is a controller-to-API credential, never a browser value.

```dotenv
AI_NOTES_CONTROLLER_API_URL=https://api.<domain>
AI_NOTES_DEPLOYMENT_CONTROLLER_TOKEN=<same-long-random-controller-secret>
```

Secure and start the service:

```bash
sudo chown root:root /etc/ai-notes/deployment-controller.env
sudo chmod 600 /etc/ai-notes/deployment-controller.env
sudo systemctl daemon-reload
sudo systemctl enable --now ai-notes-deployment-controller
sudo systemctl status ai-notes-deployment-controller --no-pager
```

The service runs in the background and survives logout/reboot. To inspect it
without stopping it, run `sudo journalctl -u ai-notes-deployment-controller -f`;
press `Ctrl+C` to leave the log viewer. A newer UI request gracefully terminates
the active Compose process group, marks it cancelled, then runs the newer action.

## Phase 4: Vercel Frontend

The Expo project has a web development script but no explicit static
export/deployment configuration. Add a production export script and Vercel
project configuration before the first frontend deployment. The build is
equivalent to:

```bash
cd apps/mobile
npx expo export --platform web
```

Configure Vercel with `apps/mobile` as the project root, this export command
as the build command, and Expo's generated static output as the output
directory. The committed `apps/mobile/vercel.json` provides these settings and
the Expo static export includes the `/oauth/google` OAuth return route. Set this Vercel
**Production** environment variable in the Vercel dashboard, then redeploy:

```dotenv
EXPO_PUBLIC_API_URL=https://api.<domain>
```

The build embeds `EXPO_PUBLIC_API_URL` in browser JavaScript; without it, this
app falls back to `http://localhost:8000`, which cannot reach the production
API. `EXPO_PUBLIC_*` values go to the browser. Never put database credentials,
OAuth client secrets, session keys, Fernet keys, or Groq credentials in Vercel.

## Phase 5: Google OAuth and Drive

1. In Google Cloud Console, enable Google Drive API and configure the OAuth
   consent screen.
2. Create a web OAuth client for the production frontend. Add the exact Expo
   redirect URI to its Authorized redirect URIs and use that URI in the `web`
   entry of `AI_NOTES_GOOGLE_OAUTH_CLIENTS`.
3. Store a matching web-client secret only in
   `AI_NOTES_GOOGLE_CLIENT_SECRETS` on the VM.
4. Confirm the Vercel origin is exactly in `AI_NOTES_CORS_ORIGINS`, without a
   trailing slash.
5. Verify `POST /api/v1/drive/notifications` reaches the API via public HTTPS.
6. Test sign-in, Drive-root provisioning, upload/indexing, one worker job, and
   one grounded assistant request with a non-production Google account first.

## Phase 6: Verification and Operations

Before announcing the deployment, verify:

- `https://api.<domain>/api/v1/health` returns HTTP 200;
- the Vercel site has no mixed-content or CORS console error;
- Google sign-in and session restoration work after a page reload;
- the HTTPS Drive endpoint and a queued extraction job work;
- a PostgreSQL backup can be restored to a temporary database; and
- service logs contain no secrets, tokens, or document contents.

Daily operations:

1. Create encrypted database dumps and copy them to the private Cloud Storage
   backup bucket. Test restoration regularly.
2. Monitor VM disk, memory, CPU, Docker restart counts, certificate renewal,
   API health, and worker failures through Cloud Monitoring and Docker logs.
3. Apply OS, Docker-image, and dependency updates deliberately. Back up the
   database before migrations.
4. For each release, run `alembic upgrade head`, restart Compose, check health,
   and test one queued extraction job.

No application state-flow diagram update is required: this document changes
infrastructure deployment only, not application runtime behavior.

## Rollback and Recovery

For an application release failure, return to the prior immutable image/tag or
Git revision, restart the Compose stack, and verify the health endpoint. Do
not automatically reverse database migrations; prefer a forward fix and
restore only after confirming an incompatible migration and a verified backup.

If the GCE VM is lost, provision a replacement, attach or restore its data,
restore the database backup and secret file, reassign the reserved static IP,
recreate DNS/TLS routing, start the same Compose revision, and verify Google
OAuth plus Drive ingestion. Keeping DNS, secrets, and backups outside the VM
makes this recoverable.
