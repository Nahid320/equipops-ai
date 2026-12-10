# EquipOps AI

**Industrial equipment operations and AI intelligence platform**

EquipOps AI is a Python application for construction-equipment inventory, reservations, rental analytics, preventive maintenance, technical-document search, and AI-assisted operations. It combines a transactional SQLite fleet, a Streamlit dashboard, a secured FastAPI service, and optional OpenAI/Claude, RAG, agent, and multimodal workflows. The **24 development milestones are implemented**; local operation has been tested. **Public cloud deployment has not been performed.**

## Quick start (Windows PowerShell)

Run commands from the repository root in the existing Python virtual environment. Python 3.14 is used locally; the Docker images use Python 3.13.

```powershell
python -m pip install -r requirements.txt
# Initialize a fictional fleet only if data/equipops.sqlite3 does not exist:
# python src/equipops_database.py init --demo
docker compose up -d --build
docker compose ps
```

- **Dashboard:** http://127.0.0.1:8501
- **API health:** http://127.0.0.1:8000/health
- **Protected API:** `http://127.0.0.1:8000/api/v1/...` (bearer token required)
- **Admin monitoring:** `/ops/metrics` and `/ops/diagnostics` (admin bearer token required)
- **Stop containers:** `docker compose down` (preserves the bind-mounted `data/` directory)

`docker compose ps` should report both `api` and `dashboard` as healthy. **Do not expose the local dashboard or ports 8000/8501 to the internet.** The dashboard currently uses local Python services directly and has no built-in login.

### Credentials and local data

Create a private `.env` at the project root if one does not exist. Use unique, high-entropy bearer tokens of **32–256 characters**. Replace every placeholder with a real value; never commit or paste credentials into logs or source files.

```dotenv
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
EQUIPOPS_VIEWER_TOKEN=replace_with_unique_long_random_token
EQUIPOPS_OPERATOR_TOKEN=replace_with_another_unique_long_random_token
EQUIPOPS_ADMIN_TOKEN=replace_with_a_third_unique_long_random_token
# Optional: OPENAI_MODEL=gpt-5.4-mini
# Optional: ANTHROPIC_MODEL=claude-sonnet-5
# Optional: EQUIPOPS_PROVIDER=openai
```

Model/provider keys are needed only for the relevant billable AI workflows; offline fleet operations, maintenance reports, lexical retrieval, and the automated tests do not require them. `python-dotenv` loads the project-root `.env`. Keep `.env`, `.caddy/`, `data/`, `.venv/`, and local manuals out of Git and Docker build contexts. The `data/` directory contains SQLite databases, indexed document text, session histories, and possibly operational/customer information. Back it up securely.

## Architecture

```text
Streamlit dashboard (local Python service calls)     Secured, monitored FastAPI
                      \                             /
                Shared equipment and AI services
          ├── SQLite fleet, rentals, maintenance, sessions
          ├── Document catalog, SQLite FTS5, embeddings, RAG
          ├── SQL-backed agent, LangGraph, MCP, Agents SDK
          └── OpenAI / Anthropic, vision and audio adapters
                                │
                        Private data/ storage
```

**Source of truth:** Steps 6 onward use `data/equipops.sqlite3` for fleet operations. The older Step 1 core and Step 2 assistant still use `data/equipops.json` and **do not synchronize automatically** with SQLite. Some original document-to-asset validation also relies on the JSON store. Do not treat the two files as interchangeable; use the SQL-backed agent and dashboard for current fleet information. The document catalog and search index have their own local storage under `data/documents/`.

## Implementation: 24 milestones

| Step | Module / deliverable | Implemented capability |
|---|---|---|
| **1** | `equipops_core.py` | JSON-based asset inventory, availability, reservations, maintenance status, CLI, and validated money/date rules. |
| **2** | `equipops_assistant.py` | Legacy read-only OpenAI Responses assistant over the Step 1 JSON fleet. |
| **3** | `equipops_documents.py` | TXT/PDF/DOCX extraction; stable source locators, deduplication, and persistent catalog. Text-based PDFs only; no OCR. |
| **4** | `equipops_search.py` | SQLite FTS5 lexical search, OpenAI embeddings, semantic/hybrid ranking, incremental index updates. |
| **5** | `equipops_rag.py` | Grounded manual Q&A, verified source quotations/citations, insufficient-evidence abstention. |
| **6** | `equipops_database.py` | Transactional SQLite fleet, JSON migration, booking-conflict protection, migrations, integrity checks. |
| **7** | `equipops_analytics.py` | CSV rental-actuals ingestion, booked/recorded utilization, invoiced/cash/cost reporting. |
| **8** | `equipops_maintenance.py` | Maintenance plans, meter readings, audited work orders, due dates, downtime and costs. |
| **9** | `equipops_evaluation.py` | Labeled retrieval/RAG benchmarks and deterministic SQL financial regression checks. |
| **10** | `equipops_agent.py` | OpenAI read-only SQL/RAG agent with nine validated business tools and execution limits. |
| **11** | `equipops_workflows.py` | LangGraph approval-gated, resumable workflows with SQLite checkpoints. |
| **12** | `equipops_mcp.py` | Local stdio MCP server/client exposing the same nine read-only business tools. |
| **13** | `equipops_providers.py` | SQL-backed OpenAI/Anthropic Claude provider selection and separate comparison. |
| **14** | `equipops_agents_sdk.py` | OpenAI Agents SDK orchestration using the shared tool dispatcher and tool policy. |
| **15** | `equipops_vision.py` | Asset-linked image inspection, sanitized images, structured observations and review. |
| **16** | `equipops_audio.py` | Technician audio transcription, evidence-linked draft notes, review workflow. |
| **17** | `equipops_multimodal.py` | Asset-linked sessions, text/image/audio context, bounded opt-in memory. |
| **18** | `equipops_dashboard.py` | Streamlit Overview, Rentals, Maintenance, Documents, and AI Workspace pages. |
| **19** | `equipops_api.py` | Typed FastAPI routes for fleet, analytics, documents, sessions, and media. |
| **20** | `equipops_security.py` | Viewer/operator/admin bearer-token permissions, rate/body limits, defensive headers. |
| **21** | `equipops_monitoring.py` | Secured API entry point with structured logs, request IDs, metrics and diagnostics. |
| **22** | `equipops_container.py`, `Dockerfile`, `compose.yaml` | Hardened local API/dashboard containers, loopback ports, persistent bind mounts. |
| **23** | `equipops_ci.py`, `.github/workflows/ci-cd.yml` | Linux/Windows tests, dependency audit, Docker builds, and gated version-tagged GHCR image publishing. |
| **24** | `equipops_deploy.py`, `compose.cloud.yaml` | Optional single-VM HTTPS/Caddy deployment configuration, preflight, SQLite backup, remote smoke checks. |

All corresponding regression tests are in `tests/test_equipops_*.py`. Some steps provide separate CLI entry points rather than a single UI workflow; the dashboard and API do not expose every command or framework.

## Key workflows

The following examples use **existing** equipment and document records. Do not reinitialize or migrate an existing SQL database. Dates and identifiers are illustrative; change them to match your actual data.

### Fleet, reservations, analytics and maintenance

```powershell
python src/equipops_database.py assets
python src/equipops_database.py report
python src/equipops_database.py available --start 2027-04-01 --end 2027-04-03
python src/equipops_database.py integrity

# Import existing Step 1 JSON only into a new SQL database:
# python src/equipops_database.py migrate-json --from-json data/equipops.json

python src/equipops_analytics.py template --out data/rental_actuals_template.csv
# Fill actual dates and known financial fields before importing:
python src/equipops_analytics.py import data/rental_actuals_template.csv --dry-run
python src/equipops_analytics.py import data/rental_actuals_template.csv
python src/equipops_analytics.py report --start 2027-04-01 --end 2027-04-30

python src/equipops_maintenance.py due --as-of 2027-04-01
python src/equipops_maintenance.py orders
```

Reservation dates are inclusive. Booking values are **gross scheduled amounts**, not recognized revenue or profit. Rental actuals must be observed and entered; missing amounts are **unknown, not zero**. Work-order transitions and write operations use the designated database/maintenance CLI rather than read-only AI tools. A *planned* future maintenance window is not a universal SQL booking lock; recheck conflicts before scheduling/dispatching.

### Import, index, search and ask about manuals

```powershell
python src/equipops_documents.py ingest "manuals/Takeuchi_TB108_Operators_Manual.pdf"
python src/equipops_documents.py list
python src/equipops_search.py index --lexical-only
python src/equipops_search.py search "hydraulic oil" --mode lexical
python src/equipops_rag.py "What does the manual say about hydraulic oil?" --mode lexical
```

For semantic/hybrid retrieval, run `python src/equipops_search.py index` with a working OpenAI key and then choose `--mode semantic` or `--mode hybrid`. Refresh the index after document changes; model/chunk changes may require `--rebuild`. Embeddings and generated answers may incur charges. RAG preserves document/page quotations but **quotation provenance does not prove the model's interpretation is correct**. Use the right manual for the specific asset; never treat generated maintenance advice as safety clearance.

### SQL-backed AI, agent frameworks and MCP

```powershell
python src/equipops_agent.py "List equipment currently available in the fleet."
python src/equipops_providers.py "Summarize the fleet." --provider openai
python src/equipops_providers.py "Summarize the fleet." --provider anthropic
python src/equipops_agents_sdk.py "Summarize our fleet and scheduled rental value."
python src/equipops_mcp.py list
python src/equipops_mcp.py call fleet_summary
```

`--provider compare` makes independent OpenAI and Claude requests; it does not silently fall back between providers. All nine agent/MCP tools are **read-only**: fleet summary/assets, availability, rental quotes/analytics, maintenance due/orders/report, and manual answers. Quotes **do not create reservations**. Both providers send the relevant prompts/tool data to their APIs. Token counts from different providers are not direct cost comparisons.

**Approval-gated LangGraph workflow:**

```powershell
python src/equipops_workflows.py start "Summarize fleet utilization and upcoming maintenance."
# Copy the actual returned thread ID:
python src/equipops_workflows.py resume --thread YOUR_RETURNED_THREAD_ID --approve
# Or use --reject instead of --approve.
```

Workflow checkpoints are durable and private; approval gates model/read-tool execution, **not** booking or repair authorization.

### Images, technician audio and sessions

```powershell
python src/equipops_vision.py demo-image --out data/inspection_demo.jpg
python src/equipops_vision.py init
python src/equipops_vision.py inspect data/inspection_demo.jpg --asset EX-101
python src/equipops_audio.py init
python src/equipops_audio.py process data/technician_sample.wav --asset EX-101
```

Use an existing SQL asset ID, and ensure the WAV example file exists before running the audio command. Vision observations and transcribed findings are **unverified drafts**; inspect their evidence and explicitly review them through the respective CLI. These actions can make billable AI requests. Neither workflow changes equipment availability or automatically opens a work order. Multimodal sessions link the same records; memory replay is opt-in, and disabling memory does not delete stored history.

### UI and API without Docker

```powershell
python -m streamlit run src/equipops_dashboard.py --server.address 127.0.0.1
# In a separate terminal for the secured/monitored API:
python src/equipops_monitoring.py
```

The secured API requires `Authorization: Bearer <role-token>` except for `/health`. For example, query the protected equipment endpoint without printing your `.env` token:

```powershell
python -c "from dotenv import dotenv_values; from urllib.request import Request,urlopen; t=dotenv_values('.env')['EQUIPOPS_VIEWER_TOKEN']; r=Request('http://127.0.0.1:8000/api/v1/assets',headers={'Authorization':'Bearer '+t}); print('HTTP:',urlopen(r).status)"
```

The monitored API has `/health`, role-protected `/ready`, and **admin-only** `/ops/metrics` and `/ops/diagnostics`. Older `equipops_api.py` entry points do not implement the full Step 20/21 boundary. Do not deploy them publicly. The dashboard itself has no authentication, even though the separate API does.

## Quality and release status

- **Local tests:** 578 tests passed on the user's Windows Python 3.14 environment in the latest reported full run. This validates tested cases, not every integration or production security scenario.
- **Live AI spot checks:** OpenAI and Claude API calls, manual-grounded OpenAI RAG with source quotations, and the SQL-backed agent's `fleet_assets` tool were exercised successfully locally. This is not a comprehensive quality benchmark for all providers, frameworks or media inputs.
- **Containers:** Both local Docker services built, reported **healthy**, and the dashboard/API health/authenticated and unauthenticated endpoints were exercised successfully.
- **GitHub Actions:** The CI fixes for the typed RAG evidence exception and Pillow dependency were merged; the pull-request checks passed. Verify the **latest** `main` workflow in GitHub Actions after subsequent commits rather than assuming every push passes.
- **Cloud:** The configuration exists; a remote server, public HTTPS, production authentication, restore drills, and deployment-wide end-to-end acceptance have **not** been verified. Cloud deployment is optional and postponed for this local portfolio release.

**Local acceptance boundary:** The project is a working, locally validated portfolio prototype, not a production-certified SaaS platform. Offline unit tests commonly mock API providers; live spot checks provide stronger evidence for selected paths but do not certify all model outputs. Validate technical guidance with qualified personnel and use independently labeled benchmarks (`equipops_evaluation.py`) for quality claims.

## CI/CD and optional cloud deployment

### CI/CD (Step 23)

`.github/workflows/ci-cd.yml` runs offline tests on Linux Python 3.13 and Windows Python 3.14, `pip-audit`, secret/build-context checks, and both Docker image builds. Version tags matching `v*.*.*` can publish `api` and `dashboard` images to GitHub Container Registry **only after all gates pass**; pushing a normal code commit does not deploy the application.

```powershell
python src/equipops_ci.py check
```

Inspect [GitHub Actions](https://github.com/Nahid320/equipops-ai/actions) for the actual run state. Keep private credentials and operational data out of commits and container images.

### Optional single-server cloud release (Step 24, not yet performed)

Requires an Ubuntu VM with Docker/Compose and durable storage, **two DNS names** pointing at the VM, and inbound ports **80/443** for Caddy HTTPS. Restrict SSH to administrators; do **not** expose host ports 8000 or 8501. A single server is deliberate: this SQLite configuration is **not** safe for multiple concurrent API replicas writing to the same files.

1. Confirm a green tagged-release workflow and approved published GHCR images; obtain encrypted off-host backups of all private data.
2. Clone the approved release on the VM. Privately transfer `.env` and `data/`; set `EQUIPOPS_IMAGE_TAG` to the **published** release tag in the VM `.env`.
3. Generate a strong dashboard password hash with Caddy and configure two **real** hostnames, replacing the placeholders below:

   ```bash
   docker run --rm -it caddy:2.10-alpine caddy hash-password --algorithm bcrypt
   read -r -s -p "Paste Caddy bcrypt hash: " BCRYPT_HASH; echo
   python3 src/equipops_deploy.py configure --app-domain app.example.com --api-domain api.example.com --user operator --bcrypt-hash "$BCRYPT_HASH"
   unset BCRYPT_HASH
   ```

   This generates ignored `.caddy/Caddyfile`, applying HTTPS and dashboard Basic Auth. The API retains bearer-token roles; Basic Auth is not individual identity, MFA, or enterprise SSO.

4. Validate and start the approved images **on the VM**:

   ```bash
   python3 src/equipops_deploy.py preflight --tag v1.0.0
   docker compose -f compose.yaml -f compose.cloud.yaml config --quiet
   docker login ghcr.io -u Nahid320
   docker compose -f compose.yaml -f compose.cloud.yaml pull api dashboard gateway
   docker compose -f compose.yaml -f compose.cloud.yaml up -d --no-build
   docker compose -f compose.yaml -f compose.cloud.yaml ps
   python3 src/equipops_deploy.py smoke --app-domain app.example.com --api-domain api.example.com --username operator
   ```

   Replace `v1.0.0` with the actual published tag. `smoke` securely prompts for the dashboard password. Credentials and the private gateway configuration must remain off Git.

5. Confirm authenticated API requests, live business and AI flows, persistence after restart, and a tested **off-host restore** before claiming a successful deployment. For a consistent *single SQLite file* backup:

   ```bash
   python3 src/equipops_deploy.py backup-db --source data/equipops.sqlite3 --out data/backups/equipops-backup.sqlite3
   ```

   Back up document stores, media, other SQLite files and secrets separately. The backup command refuses to overwrite an existing destination; a single database backup is not full disaster recovery. Cloud deployment, TLS issuance and remote acceptance remain unverified until actually run.

## Automated tests

```powershell
python -m unittest discover -s tests -v
```

Tests use temporary data and simulated model responses for reproducibility; relevant optional framework integrations execute when installed. Skipped integrations must not be counted as passes. Live provider calls may consume credits and require their respective keys. The test command is intentionally provided once, here, as the consolidated suite.
