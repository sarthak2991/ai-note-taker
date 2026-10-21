# AI Notes

AI Notes is a mobile-first notes organizer. The client is an Expo/React Native
application for iOS, Android, and web; the API is built with FastAPI.

The repository includes the application foundation, Google onboarding, and the
MVP persistence schema: PKCE sign-in, encrypted OAuth storage, personal
workspaces, idempotent Drive-root provisioning, and PostgreSQL-backed app
records. Google Drive remains canonical for file content and Drive metadata;
the API stores stable Drive references rather than a local Drive mirror. Note
and file lifecycle plus deterministic organization are implemented. Extraction,
search, and AI workflows remain upcoming milestones in
[`docs/PLANNING.md`](docs/PLANNING.md).

## Prerequisites

- Node.js 22+
- Python 3.12+
- iOS Simulator/Xcode or Android Studio for native emulators (optional)
- A Google Cloud project with the Google Drive API enabled

## Run locally

Create and populate the backend environment:

```bash
python3 -m venv .venv
.venv/bin/pip install -e 'apps/api[dev]'
cp apps/api/.env.example apps/api/.env
.venv/bin/alembic -c apps/api/alembic.ini upgrade head
.venv/bin/uvicorn ai_notes.main:app --app-dir apps/api/src --reload
```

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

Set the platform client IDs in `apps/mobile/.env`. Add the same IDs to
`AI_NOTES_GOOGLE_CLIENT_IDS` in `apps/api/.env`, and register/add the exact
redirect URIs to `AI_NOTES_GOOGLE_REDIRECT_URIS`. Web clients may also need
their secret in `AI_NOTES_GOOGLE_CLIENT_SECRETS`; never put that secret in the
Expo environment.

The starter native application ID is `com.ainotes.mobile`. Configure the iOS
OAuth client for that bundle ID and the Android client for that package plus
your development/release signing certificate. If Google supplies a platform
redirect scheme, set it as `EXPO_PUBLIC_GOOGLE_REDIRECT_URI` and add the scheme
to `apps/mobile/app.json` before generating the native development build.

Generate backend secrets before starting the API:

```bash
.venv/bin/python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
openssl rand -hex 32
```

Use the first value for `AI_NOTES_TOKEN_ENCRYPTION_KEY` and the second for
`AI_NOTES_SESSION_SIGNING_KEY`. Native OAuth should be tested in an Expo
development build because Expo Go does not provide a stable production redirect
identity:

```bash
cd apps/mobile
npx expo run:ios
# or: npx expo run:android
```

SQLite is the local-development default. Set `AI_NOTES_DATABASE_URL` to an
`postgresql+asyncpg://...` URL and `AI_NOTES_AUTO_CREATE_SCHEMA=false` outside
local development, then apply Alembic migrations during deployment.

For local PostgreSQL verification, start the repository service and run the
migrations against it:

```bash
docker compose up -d postgres
AI_NOTES_DATABASE_URL=postgresql+asyncpg://ai_notes:ai_notes_dev@localhost:5432/ai_notes \
  .venv/bin/alembic -c apps/api/alembic.ini upgrade head
```

## Verify

```bash
.venv/bin/pytest apps/api/tests
./.venv/bin/ruff check apps/api
cd apps/mobile && npm test
cd apps/mobile && npm run lint && npm run typecheck
cd apps/mobile && npx expo-doctor
```
