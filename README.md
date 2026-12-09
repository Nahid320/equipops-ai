# EquipOps AI

### Industrial Equipment Operations and AI Intelligence Platform

EquipOps AI is a single, integrated engineering project for managing construction-equipment rentals, maintenance information, operational analytics, and evidence-grounded technical assistance. It is designed to progress from a working operations core to a deployable AI application with a web interface, API, database, document intelligence, AI agents, and multimodal capabilities.

**Product outcome:** A fleet operator can register equipment, manage availability and reservations, import and analyze operational data, consult technical documents with traceable citations, use AI tools for authorized tasks, and view the results in one application. The final system will share a common data model across the command line, web UI, API, and AI tools.

The current release includes the **working equipment operations core (Step 1)** and a **read-only, tool-connected LLM assistant (Step 2)**. The remaining milestones are an implementation plan, not claims of existing functionality.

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

**Step 2: LLM-Assisted Equipment Operations**

Step 2 adds a natural-language interface to the exact same local fleet data used by Step 1. `src/equipops_assistant.py` uses the OpenAI Responses API and validated, read-only Python tools to access the authoritative equipment operations. No demonstration numbers are hardcoded into the AI module.

The assistant can:

- **Inspect inventory:** List equipment with daily rates and optional category or maintenance-status filters.
- **Check rental availability:** Ask which machines are available for inclusive dates, using Step 1's booking-conflict and maintenance rules.
- **Inspect bookings:** View rental dates, equipment IDs, and gross scheduled values, without exposing customer names in tool results.
- **Summarize fleet activity:** Report asset counts, reservations, and scheduled booking totals in the store's currency.
- **Prepare rental quotes:** Calculate actual daily rates, rental days, and proposed booking totals, validating availability first. A quote does **not** create a reservation.
- **Answer general questions:** Respond to conceptual equipment or rental questions without forcing an unnecessary domain tool call. Factual claims about the local fleet must use the domain tools.

The application returns machine-readable JSON containing the model's answer, each executed tool name and its arguments/results, model-request count, and API-reported token usage where available. Tool calls are sequential and capped at four by default; provider-side response storage is disabled (`store=False`). The application replays tool results to the model for each question but does **not** preserve conversations across separate commands.

**Safety and trust boundaries:** The model cannot alter rental bookings, maintenance statuses, inventory records, or files. Strict function schemas are accompanied by local argument checks and explicit tool routing. Bad date ranges and unavailable assets are rejected by the existing domain logic, not by the model's judgment. The assistant's prose can still be wrong, even when tools provide correct calculations; inspect `tool_calls` when accuracy matters. User prompts, equipment names, and returned tool data are sent to the model provider. Booking customer names are deliberately omitted from the tool output. Do not paste sensitive material into questions without appropriate approval.

### Project structure

```text
equipops-ai/
├── README.md
├── requirements.txt
├── .env                    # Local API key (not committed)
├── .gitignore
├── src/
│   ├── equipops_core.py
│   └── equipops_assistant.py
├── tests/
│   ├── test_equipops_core.py
│   └── test_equipops_assistant.py
└── data/                    # Created by the CLI, not a source file
    └── equipops.json        # Local business and customer data
```

Local state files may contain customer names and should not be committed to a public repository. Later milestones introduce database persistence, explicit security controls, and deployable configuration.

## Requirements

- Python 3.11 or later. Step 1 uses only the Python standard library; Step 2 uses the OpenAI Python SDK and `python-dotenv`, declared in `requirements.txt`.
- Windows PowerShell, macOS terminal, or Linux shell.
- Step 1 requires no API key. Step 2 requires an OpenAI API key, access to a model supporting Responses function calling, and the dependencies in `requirements.txt`. API calls may incur charges.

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

## Run the LLM-assisted equipment operations

The assistant uses the **same** `data/equipops.json` file created by Step 1. Before running it, initialize the sample fleet if it has not already been created:

```powershell
python src/equipops_core.py init --demo
```

Do not run initialization again if `data/equipops.json` already exists; Step 1 deliberately refuses to overwrite existing data.

Install the project dependencies inside the active virtual environment:

```powershell
python -m pip install -r requirements.txt
```

Create a local `.env` file in the **project root** (`equipops-ai/.env`) containing:

```dotenv
OPENAI_API_KEY=your_actual_api_key
# Optional: OPENAI_MODEL=gpt-5.4-mini
```

The assistant loads this file automatically using `python-dotenv`, including when launched from a different working directory. There is no need to enter the API key in PowerShell. Existing environment variables take precedence. **Never commit `.env` or reveal a real API key.** The supplied `.gitignore` excludes `.env`, the local equipment data and other generated secrets.

The default model is `gpt-5.4-mini`, which supports Responses tool calling at the time of this release. It is configurable with `--model` or `OPENAI_MODEL` in `.env`; availability and billing depend on your account. The API key is billed independently of any ChatGPT subscription.

Ask about the real fleet:

```powershell
python src/equipops_assistant.py "How many machines are in the fleet, and what is the total scheduled gross booking value?"
python src/equipops_assistant.py "List the available excavators and their daily rates."
```

Check availability for a specific future date range and calculate a quote:

```powershell
python src/equipops_assistant.py "Which machines are available from 2027-02-10 through 2027-02-12?"
python src/equipops_assistant.py "Give me a rental quote for WL-201 from 2027-02-10 through 2027-02-12."
```

The quote reflects the current equipment rate and the Step 1 availability rules. For example, a three-day quote at a daily rate of CAD 325.00 would be **CAD 975.00**, assuming no conflicting reservation or maintenance status. The answer is not a booking confirmation. To reserve equipment after reviewing a quote, use the explicit Step 1 `book` command.

For a different data store, use `--data`:

```powershell
python src/equipops_assistant.py --data data/equipops.json "Show the current bookings without customer names."
```

A typical response has the following **shape** (illustrative, not a measured API run):

```json
{
  "answer": "The fleet contains three machines.",
  "model": "gpt-5.4-mini",
  "data_store": "data/equipops.json",
  "tool_calls": [{"name": "fleet_summary", "arguments": {}, "result": {"asset_count": 3}}],
  "model_requests": 2,
  "usage": {"input_tokens": 250, "output_tokens": 70},
  "read_only": true
}
```

Actual output contains additional tool-result fields, and usage depends on the API response. No token counts, prices, or retrieval behavior should be inferred from this illustrative output. Tool execution is limited to one call per model response and a maximum of four calls per question (configurable using `--max-tool-calls`, 1–8).

**Technology and data boundary:** Step 2 is a direct Responses API integration. It does not yet implement document RAG, a database, autonomous booking actions, a web frontend, access control, or persistent chat memory. Subsequent milestones build those capabilities on the same equipment domain rather than creating a separate demo project.

Official API references: [Responses API](https://developers.openai.com/api/reference/responses/overview) and [function calling](https://developers.openai.com/api/docs/guides/function-calling).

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

Tests use isolated temporary data stores and mocked API responses. They do not require an API key, the OpenAI SDK, or network access. Step 2 tests exercise real Step 1 business functions, tool routing, call-budget enforcement, data minimization, and JSON output. Subsequent milestones extend the same consolidated command.
