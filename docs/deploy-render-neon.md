# Deploy LedgerLens from GitHub to Render and Neon

Use a new Render web service and a new Neon project/database dedicated to
LedgerLens. Keep Bolna's service, database URL, environment group and domain as
they are. Separate resources isolate application changes and database writes;
workspace/account billing and quotas can still be shared. Render's free web
service hours, for example, are shared within a workspace.

## Repository and service settings

Repository: `priyam-saha-17/LedgerLens` (private).
Branch: `main`.

The application lives at the repository root. Create a **new**
Render Blueprint using `render.yaml`, or create a web service manually:

| Setting | Value |
|---|---|
| Name | `ledgerlens` (or another new, unused name) |
| Branch | `main` |
| Root directory | Leave blank (repository root) |
| Runtime | Docker |
| Dockerfile | `./Dockerfile` |
| Docker build context | `.` |
| Health check | `/api/health` |
| Automatic deploys | Off initially |

The Docker image builds React with Node 22, then serves the compiled dashboard
and FastAPI API from one Python 3.12 service. It installs Tesseract and OpenMP,
ships the existing joblib artifacts and English/Arabic/Hindi OCR packs, and uses
the CPU-only XGBoost distribution. It does not train models during deployment.
Training data, local uploads, SQLite databases, backups and credentials are
excluded from the image and Git.

The Blueprint starts with Render's free plan. Model/OCR memory and processing
time still need to be checked on the deployed instance; a free plan is a demo
starting point, not a capacity guarantee. Upgrade the new service if needed.
Do not change the Bolna service to make room for it.

## Dedicated Neon database

1. Create a new Neon project, for example `ledgerlens`.
2. Select its own database and role. Do not reuse the Bolna connection string.
3. Copy the connection string with TLS enabled (`sslmode=require` or stronger).
   Neon's pooled endpoint is supported.
4. Put it in **the new Render service's** `LEDGERLENS_DATABASE_URL` secret.

The application uses psycopg 3 and a dedicated `ledgerlens` PostgreSQL schema.
Startup creates only its own tables. It uses transaction-local search_path so
the adapter works with transaction pooling. Startup rejects the public schema
and refuses Render deployment with a missing database URL.

Statements, transactions, customer links, corrections, incidents, AML assessments
and original source bytes are stored in PostgreSQL. Source PDFs are stored as
BYTEA for this bounded prototype, so they remain available when Render's local
filesystem is replaced. This consumes Neon database storage; use object storage
for larger production document collections. Local SQLite remains the default
when no deployment database URL is set. Existing local rows can still use their
original source files; new uploads also save source bytes in the database.

## Deployment access

The current Blueprint sets `LEDGERLENS_PUBLIC_DEMO=true`, as requested for the
public demo. This bypasses browser authentication, including any existing access
credentials. Everyone with the URL can view uploaded statements and operate the
shared incident register. Use fictional/public sample documents for this demo.
Set this flag to `false` to restore the protected configuration described below.

Set `LEDGERLENS_ACCESS_USER` and `LEDGERLENS_ACCESS_PASSWORD` on the new service.
The Blueprint supplies username `ledgerlens` and generates a random password.
Retrieve the password from your own Render environment settings. The browser
prompts for this demo login before opening the dashboard, APIs or sample files.
The health check remains public. A shared demo login does not implement separate
customer permissions or individual analyst accounts.

Never commit real connection strings or passwords. `.env.deploy.example` lists
the required keys with placeholders. If credentials are supplied locally for
setup, use a gitignored `.env.deploy` file and keep values out of chat.

## Included sample documents

`data/samples/catalog.json` records filenames, provenance, SHA-256 hashes and sizes.
The set contains public AgamiAI Type 1 samples 1–3 and Type 2 sample 1, generated
Arabic/AED digital and scanned fixtures, two explicitly fictional demo layouts,
and a structured JSON example. The additional public samples were hash-matched
against locally uploaded documents. Repeated copies of the same demo were not
added repeatedly. Additional fictional layouts may require extraction review.

The upload form includes a sample-download section. After signing in, samples
are also available from `/api/samples` and `/api/samples/{filename}`. The sample
set does not preload customer records or incidents into the deployment database.

## Validation and first run

The local suite exercises SQLite and a temporary real PostgreSQL instance,
covering batch uploads, duplicate isolation, source recovery after local-file
loss, category corrections, incident transitions and failed-write atomicity.
`pgserver==0.1.4` is an optional **test-only** dependency; it is not shipped in
the production image. Docker is not installed on the development machine, so
the actual image build and hosted resource checks must complete on Render.
The deployment requirements were resolved against Linux x86_64 Python 3.12
binary wheels before publication.

After Render finishes building:

1. Check `/api/health` returns status ok and database postgresql.
2. Sign in using the new service's demo credentials.
3. Download a bundled sample, supply a customer ID and holder name, and upload.
4. Confirm transaction rows, statement checks and source-file access.
5. Redeploy the new service and confirm the statement and source file persist.
6. Inspect memory and OCR timing before choosing the final service size.

Original references:
- https://render.com/docs/docker
- https://render.com/docs/blueprint-spec
- https://render.com/docs/free
- https://neon.com/docs/connect/connection-pooling
- https://www.psycopg.org/psycopg3/docs/basic/install.html
