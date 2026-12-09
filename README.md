# EquipOps AI

### Industrial Equipment Operations and AI Intelligence Platform

EquipOps AI is a single, integrated engineering project for managing construction-equipment rentals, maintenance information, operational analytics, and evidence-grounded technical assistance. It is designed to progress from a working operations core to a deployable AI application with a web interface, API, database, document intelligence, AI agents, and multimodal capabilities.

**Product outcome:** A fleet operator can register equipment, manage availability and reservations, import and analyze operational data, consult technical documents with traceable citations, use AI tools for authorized tasks, and view the results in one application. The final system will share a common data model across the command line, web UI, API, and AI tools.

The current release contains the **working Step 1 operations core**, not the complete AI platform. Future capabilities below are a defined implementation plan, not claims of existing functionality.

## Architecture and integration principles

The project follows one cumulative application architecture:

```text
Streamlit user interface
        |
FastAPI application service
        |
Business services and access policies
        |----------------------|-----------------------|
 Equipment domain       Retrieval / RAG          Agent orchestration
 Rentals, maintenance    Manuals and citations  Read-only/business tools
        |----------------------|-----------------------|
       SQLite/database + document index + provider adapters
                              |
                     Model providers and MCP
```

The equipment domain is implemented first and remains the authoritative source for rental calculations. Later AI layers use explicit Python service functions instead of inventing business figures. Embeddings are used for retrieval, not as proof of factual accuracy. Financial outputs distinguish booked value from received revenue and profit. Equipment-maintenance suggestions are informational and require qualified human verification.

### Delivery scope: 24 implementation milestones

| Step | Implementation milestone | Integrated deliverable |
|---|---|---|
| 1 | Equipment operations core | Validated fleet inventory, rental reservations, availability, maintenance status, persistent local state, and CLI |
| 2 | LLM-assisted operations | OpenAI-backed assistant connected to existing domain functions and structured responses |
| 3 | Technical document ingestion | Local TXT, PDF, and DOCX extraction with source metadata and text validation |
| 4 | Persistent semantic and hybrid search | Chunking, embedding index, lexical retrieval, cross-document ranking, and incremental updates |
| 5 | Grounded RAG service | Document-based Q&A with citation references, insufficient-evidence behavior, and retrieval controls |
| 6 | Transactional database layer | SQLite schema, migrations, repository interface, and migration from initial JSON state |
| 7 | Rental data pipeline and analytics | Validated CSV ingestion, SQL utilization metrics, rental economics, and financial definitions |
| 8 | Maintenance and operational intelligence | Structured maintenance records, machine history, fleet reporting, and analytics services |
| 9 | Reproducible AI and business evaluation | Labeled retrieval/answer tests, deterministic financial checks, and regression evaluation |
| 10 | Unified tool-using agent | One agent using domain analytics and cited document search with validated tool calls |
| 11 | LangGraph orchestration | Bounded multi-step agent workflows, recoverable state, and approval gates |
| 12 | Model Context Protocol | MCP tool server and client integrated with the same authorized domain services |
| 13 | Claude and multi-provider adapters | Anthropic Claude integration, provider switching, configuration, and usage comparisons |
| 14 | Agent frameworks and policy enforcement | OpenAI Agents SDK implementation integrated with the common tool and authorization layer |
| 15 | Equipment image intelligence | Image upload and structured visual observations, linked to equipment records |
| 16 | Technician audio workflows | Audio transcription, maintenance-note extraction, and reviewable ticket creation |
| 17 | Multimodal workflows and session memory | Combined text, image, and audio interactions with session isolation and memory controls |
| 18 | Streamlit application | Operational dashboard, fleet views, document upload, analytics, and AI chat |
| 19 | FastAPI service | Unified versioned REST API, request validation, and frontend/service integration |
| 20 | Authentication and security | Identity, role-based permissions, secrets, injection defenses, and request controls |
| 21 | Monitoring and operations | Structured traces, evaluation/usage metrics, alerts, and recovery diagnostics |
| 22 | Docker deployment architecture | Reproducible containers and service configuration for UI, API, and persistence |
| 23 | Continuous integration and release pipeline | Automated tests, static checks, image builds, and repeatable release workflow |
| 24 | Cloud release and end-to-end acceptance | Deployable cloud configuration, system acceptance tests, final documentation, and a working demonstration |

The 24 milestones are a **fixed implementation scope**. Each milestone adds a substantive integrated capability and preserves the existing codebase. Actual cloud activation requires an accessible deployment account and credentials; no document or local test can substitute for a successful deployment and live acceptance check.

## Current implementation

**Step 1: Equipment Operations Core**

The initial domain module is usable immediately, without external packages or an API key. It supports:

- Registering equipment with unique asset IDs, categories, status, and daily rental rates.
- Finding available equipment for an inclusive date range and optionally filtering by category.
- Creating reservations with collision detection, fixed booking prices, and calculated rental days.
- Marking reservations closed while preserving their historical date occupancy.
- Marking equipment as unavailable for maintenance, preventing new bookings until reactivated.
- Reviewing inventory, reservations, a simple event history in persisted state, and a fleet-level summary.
- Validating inputs and storing monetary amounts as integer cents to avoid floating-point errors.
- Keeping local data in a schema-versioned JSON file, saved via atomic replacement. The subsequent database milestone replaces this temporary persistence layer while preserving the domain operations.

This is a single-user local prototype. It does not yet provide concurrent reservations, invoices, payments, tax rules, role permissions, an accounting ledger, or equipment-specific safety approvals. Marking an asset for maintenance does not automatically cancel earlier reservations; existing reservations must be reviewed by an operator. Closing a booking does not erase historical reservation occupancy. Reports show **gross scheduled booking value**, not verified cash receipts, accounting revenue, or net profit.

### Project structure

```text
equipops-ai/
├── README.md
├── src/
│   └── equipops_core.py
├── tests/
│   └── test_equipops_core.py
└── data/                    # Created by the CLI, not a source file
    └── equipops.json        # Local business and customer data
```

Local state files may contain customer names and should not be committed to a public repository. Later milestones introduce database persistence, explicit security controls, and deployable configuration.

## Requirements

- Python 3.11 or later (Step 1 uses only the Python standard library).
- Windows PowerShell, macOS terminal, or Linux shell.
- No API keys or third-party packages are required for Step 1.

Commands below run from the `equipops-ai` project root, with `src` and `tests` created as shown. The `data/` directory is generated automatically.

## Run the application

Initialize an example fleet with **fictional** equipment and two reservations (dated relative to the day of initialization):

```powershell
python src/equipops_core.py init --demo
```

Initialization deliberately refuses to overwrite an existing data store. To start with an empty store instead, run `init` without `--demo` in a fresh project directory.

View your equipment and rental summary:

```powershell
python src/equipops_core.py assets
python src/equipops_core.py report
```

Register another equipment asset:

```powershell
python src/equipops_core.py add-asset --id EX-202 --name "Compact excavator" --category excavator --daily-rate 195.00
```

Check whether it is available and create a sample reservation:

```powershell
python src/equipops_core.py available --start 2027-02-10 --end 2027-02-12
python src/equipops_core.py book --asset EX-202 --customer "Example Construction" --start 2027-02-10 --end 2027-02-12
python src/equipops_core.py bookings
```

All rental dates are **inclusive**: February 10 through February 12 represents three chargeable days. These sample dates are fictional and not a recommendation to reserve equipment in the past or future.

Inspect basic availability controls:

```powershell
python src/equipops_core.py set-status --id EX-202 --status maintenance
python src/equipops_core.py set-status --id EX-202 --status available
python src/equipops_core.py close-booking --id R-00003
```

The final command assumes the fictional demo initialization created bookings `R-00001` and `R-00002`, and that `EX-202` was subsequently booked as `R-00003`. Review the actual booking ID in the `book` output before closing it.

By default the store is `data/equipops.json`. Use `--data path/to/file.json` **before** the command to choose an alternate file, which is useful for separate experiments.

## Domain interfaces

Other project components will import these stable application functions from `equipops_core.py`:

```python
initialize(path, demo=False, currency="CAD")
add_asset(path, asset_id, name, category, daily_rate)
change_status(path, asset_id, status)
available_assets(path, start, end, category=None)
reserve(path, asset_id, customer, start, end)
close_booking(path, booking_id)
load_state(path)
summarize(path)
```

All operations use JSON-compatible results and raise `EquipOpsError` on invalid input or conflicting state. `daily_rate` is a decimal amount in the store's currency, fixed at reservation time. The CLI defaults to `CAD`; users may specify another three-letter code when initializing a new store.

The JSON store is not designed for multi-user writes. The database milestone will introduce transaction boundaries, concurrent access control, and a repository adapter while keeping these domain behaviors consistent.

## Acceptance target for the final release

The release will be considered complete only after these outcomes are demonstrated with a real deployment environment:

- Fleet inventory, rental reservations, maintenance records, and business analytics work against the same persistent data.
- A user can upload technical documents, retrieve evidence, and receive citations that can be traced back to source passages.
- The assistant can use authorized domain tools for rental questions and document questions, including multi-step workflows with bounded execution.
- Claude and OpenAI integrations, MCP capabilities, image/audio flows, and memory are demonstrably integrated rather than described as placeholders.
- The UI and API access common services with defined authentication, authorization, and validation behavior.
- The software is containerized, tested in CI, observable, documented, and deployed successfully to an accessible cloud environment.
- A final end-to-end acceptance run exercises representative workflows, error cases, and permissions without depending on unverified model claims.

## Automated tests

Run the entire repository test suite from the project root:

```powershell
python -m unittest discover -s tests -v
```

Tests run with isolated temporary data stores and do not need an API key or make network requests. Future milestones will extend this same consolidated command with integration checks.
