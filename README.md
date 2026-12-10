# EquipOps AI

### Industrial Equipment Operations and AI Intelligence Platform

EquipOps AI is a single, integrated engineering project for managing construction-equipment rentals, maintenance information, operational analytics, and evidence-grounded technical assistance. It is designed to progress from a working operations core to a deployable AI application with a web interface, API, database, document intelligence, AI agents, and multimodal capabilities.

**Product outcome:** A fleet operator can register equipment, manage availability and reservations, import and analyze operational data, consult technical documents with traceable citations, use AI tools for authorized tasks, and view the results in one application. The final system will share a common data model across the command line, web UI, API, and AI tools.

The implemented modules through Step 21 include fleet operations (1), the legacy read-only LLM assistant (2), manual ingestion (3), document search (4), source-backed RAG (5), transactional SQL fleet records (6), rental actuals and analytics (7), maintenance (8), labeled evaluation (9), a unified SQL-backed tool-using agent (10), durable LangGraph approval-gated workflows (11), an MCP server/client (12), SQL-backed OpenAI/Anthropic provider adapters (13), an OpenAI Agents SDK integration (14), equipment image intelligence (15), technician audio workflows (16), linked multimodal sessions with opt-in context memory (17), a local Streamlit operator interface (18), a localhost-only FastAPI backend (19), bearer-token authentication and API security controls (20), and secured monitoring and diagnostics (21). Steps 22–24 remain the delivery roadmap until implemented. The legacy Step 2 assistant still reads JSON; the **Step 10 unified agent reads SQL** directly. Earlier standalone JSON consumers remain available but are not automatically synchronized with SQLite.

## Architecture and integration principles

The project follows one cumulative application architecture:

```text
Streamlit user interface (Step 18: direct local service calls)
        |
FastAPI application service (Steps 19–20: secured local API)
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
| 3 | Technical document ingestion | Local TXT, PDF, and DOCX extraction, content validation, verified equipment links, source locators, deduplication, and persistent document catalog |
| 4 | Persistent semantic and hybrid search | Chunking, embedding index, lexical retrieval, cross-document ranking, and incremental updates |
| 5 | Grounded RAG service | Document-based Q&A with citation references, insufficient-evidence behavior, and retrieval controls |
| 6 | Transactional database layer | SQLite schema, migrations, repository interface, and migration from initial JSON state |
| 7 | Rental data pipeline and analytics | Validated CSV ingestion, SQL utilization metrics, rental economics, and financial definitions |
| 8 | Maintenance and operational intelligence | Structured maintenance records, machine history, fleet reporting, and analytics services |
| 9 | Reproducible AI and business evaluation | Labeled retrieval/answer tests, deterministic financial checks, and regression evaluation |
| 10 | Unified tool-using agent | One agent using domain analytics and cited document search with validated tool calls |
| 11 | LangGraph orchestration | Read-only multi-stage workflows over SQL and the unified agent, persisted SQLite checkpoints, and explicit approve/reject/resume gates |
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
- Keeping local data in a schema-versioned JSON file, saved via atomic replacement. Step 6 adds a transaction-safe SQL alternative using the same domain rules; earlier JSON consumers remain available until migrated explicitly.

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

**Step 3: Technical Document Ingestion**

The document module `src/equipops_documents.py` extends the existing fleet application with a persistent, local technical-manual catalog. It does not modify Step 1 fleet state or send documents to the Step 2 model. Technical manuals may be cataloged without an equipment association or **linked to an equipment ID verified against Step 1's real asset store**.

Core capabilities:

- **Ingest TXT, PDF, and DOCX:** Supports UTF-8/UTF-16-with-BOM text, text-based PDFs (with page numbers), Word paragraphs and table rows (in document order), including directory and recursive batch import.
- **Preserve source references:** Every extracted block carries a stable document ID and a `page:N`, `paragraph:N`, `table:N:row:N`, or `lines:N-N` locator. The public `iter_blocks()` interface exposes `document_id`, `reference`, equipment associations, and the extracted text for the search and RAG milestones.
- **Enforce equipment integrity:** Associating a manual with `EX-101` first confirms `EX-101` exists in the Step 1 equipment store. Catalog changes never create or update equipment or bookings.
- **Persist and validate:** Catalog metadata lives in `data/documents/catalog.json`; extracted text lives in `data/documents/blocks/`. Writes are atomic; document blobs are integrity-checked when loaded. Original PDFs or DOCX files are not copied into the catalog.
- **Handle updates and duplicates:** SHA-256 content IDs deduplicate identical bytes from different paths. Reimporting an unchanged file is idempotent; importing a changed source replaces that source's reference to the old revision. Other sources sharing an earlier revision remain intact.
- **Operate the catalog:** List documents, filter by equipment ID, inspect text excerpts, view summary statistics, and remove a document and its stored text.
- **Fail safely on problematic inputs:** Rejects unreadable files, corrupt or unsupported formats, insufficient text, invalid asset IDs, oversized files, excessive PDF pages, encrypted PDFs, and oversized compressed DOCX archives. Batch ingestion reports per-file errors rather than discarding successful imports.

**Extraction limitations:** This stage processes text that can be extracted directly; scanned or image-only PDF pages require a later OCR workflow. Source text may be incomplete or reordered in complex PDF layouts, Word headers/footers and nested objects are not comprehensively extracted, and no maintenance instruction is independently validated. Ingested text is untrusted. Step 4 can send the extracted text to OpenAI when embedding is enabled; offline lexical search keeps it local. Step 5 adds a separate grounded RAG CLI/API over the same Step 3 and Step 4 data. The Step 2 fleet assistant remains a separate read-only interface until unified agent orchestration in Step 10.

**Step 4: Persistent Semantic and Hybrid Document Search**

`src/equipops_search.py` extends the Step 3 catalog into a reusable, persistent retrieval service. It does not invent its own manuals or equipment records. It loads only verified Step 3 extracted blocks through `iter_blocks()` and indexes their actual text, source locators, and Step 1 equipment associations.

Capabilities:

- **Traceable overlapping chunks:** Split long paragraphs/pages/table rows into stable chunks with source `DOC-...#page:N`, `#paragraph:N`, `#table:N:row:N`, or `#lines:N-N` references and start/end character offsets into the original extracted block. Search results include the actual passage text.
- **SQLite FTS5 full-text search:** Offline lexical retrieval uses SQLite's native BM25 ranking, with the indexed document title and passage text. Query terms are escaped before FTS execution, and optional equipment-ID filters apply to results.
- **Real vector embeddings:** The OpenAI Embeddings API produces vectors for extracted document passages using `text-embedding-3-small` by default. Vectors are validated, L2-normalized, and stored in the local SQLite search database. Natural-language queries are embedded using the same configured model, then compared using cosine similarity.
- **Hybrid ranking:** Reciprocal-rank fusion combines independent BM25 and semantic ranking lists. Results have explicit `lexical_rank`, `semantic_rank`, `similarity`, and fusion `score` fields; no claim of calibrated probability is made.
- **Incremental synchronization:** Unchanged passages retain their embeddings without repeat API calls. New or revised documents introduce new chunks, deleted documents are removed from both indexes, and changes to equipment associations update filtering without re-embedding text. A model or chunk-configuration change requires explicit `--rebuild`.
- **Index integrity and freshness:** The Step 3 catalog fingerprint detects new, revised, removed, and relinked documents. Search refuses to use a stale index. Embeddings are generated before SQLite writes, and synchronization commits changes within a transaction to preserve previously indexed content on provider failures.
- **Offline path:** `index --lexical-only` and `search --mode lexical` run without network or credentials. The same index can later be backfilled with embeddings for semantic and hybrid retrieval.

The default index file is `data/documents/search.sqlite3`, excluded from Git alongside the other local runtime data. This is a **bounded, single-user retrieval backend** (maximum 20,000 chunks); semantic search currently scans locally stored vectors in Python and is not a production-scale approximate-nearest-neighbor service. Retrieval relevance alone is not proof that an instruction is safe or correct. Step 5 checks that answer quotations come from retrieved passages, but cannot automatically prove that a model claim logically follows from a quotation.

**Step 5: Grounded Technical-Manual RAG**

`src/equipops_rag.py` makes the retrieved Step 4 passages usable as a document-grounded question-answering service. It reads the existing Step 3 catalog and Step 4 SQLite index and adds a read-only OpenAI Responses API answer-generation layer. It does **not** require a second vector index, a new document format, or a separate sample dataset.

Capabilities:

- **Complete retrieval-to-answer flow:** Validate a question, confirm the search index exists and is current, retrieve up to eight source passages, produce a bounded context, request a structured answer from the model, and return claims with the original document IDs and locators.
- **Automatic search-mode selection:** `--mode auto` uses hybrid retrieval when Step 4 embeddings are complete; otherwise it uses the working offline BM25 lexical index. Explicit semantic/hybrid requests require an embedded index and valid provider credentials.
- **Checked citations:** Every accepted model claim must name one retrieved source (`S1`, `S2`, etc.) and provide an excerpt that actually occurs in that source text. Claims with unknown source IDs, invented excerpts, malformed structured output, or inconsistent abstention are rejected rather than presented as sourced answers.
- **Insufficient-evidence behavior:** A question that retrieves no passages returns `Insufficient evidence in indexed manuals.` **without calling an LLM**. The model can also abstain when retrieved passages do not support an answer.
- **Operational safeguards:** Document text is labeled as untrusted, the model receives no write tools, model responses are requested with `store=False`, and the total context, source count, answer claims, and output tokens are bounded. The service does not create bookings, alter maintenance records, or edit imported manuals.
- **Source-aware output:** Machine-readable results include the answer, supported claims, verified source quotes, document titles, the original Step 3 reference/locator, equipment associations, selected retrieval mode, model usage when available, and abstention status. Later Streamlit, FastAPI, and agent steps will consume this service function rather than reimplementing retrieval or inventing citations.

**Accuracy and security limits:** Citation checking confirms quotation provenance, **not semantic entailment or truth**. A model could still make an incorrect claim beside a real quotation. Search relevance is not calibrated certainty, prompt-injection defenses are incomplete, and indexed manuals may not apply to the user's machine model. A qualified technician must verify safety-critical maintenance guidance against the correct manufacturer's documentation. Model requests send retrieved text to OpenAI; document catalog/index remains local. Scanned PDFs still need OCR. Step 5 is a separate document Q&A service; the single combined agent arrives later in the roadmap.

### Project structure

```text
equipops-ai/
├── README.md
├── requirements.txt
├── .env                    # Local API key (not committed)
├── .gitignore
├── src/
│   ├── equipops_core.py
│   ├── equipops_assistant.py
│   ├── equipops_documents.py
│   ├── equipops_search.py
│   ├── equipops_rag.py
│   ├── equipops_database.py
│   ├── equipops_analytics.py
│   ├── equipops_maintenance.py
│   ├── equipops_evaluation.py
│   ├── equipops_agent.py
│   ├── equipops_workflows.py
│   └── equipops_mcp.py
├── tests/
│   ├── test_equipops_core.py
│   ├── test_equipops_assistant.py
│   ├── test_equipops_documents.py
│   ├── test_equipops_search.py
│   ├── test_equipops_rag.py
│   ├── test_equipops_database.py
│   ├── test_equipops_analytics.py
│   ├── test_equipops_maintenance.py
│   ├── test_equipops_evaluation.py
│   ├── test_equipops_agent.py
│   ├── test_equipops_workflows.py
│   └── test_equipops_mcp.py
└── data/                    # Created at runtime, excluded from Git
    ├── equipops.json        # Legacy fleet JSON; original source preserved
    ├── equipops.sqlite3     # Step 6 transactional fleet database
    └── documents/
        ├── catalog.json     # Document metadata and asset associations
        ├── blocks/          # Extracted text with source locators
        └── search.sqlite3   # Step 4 FTS5 and persistent vectors
```

Local equipment state and extracted documents may contain private customer or operational information. The existing `.gitignore` excludes the entire `data/` directory, as well as `.env` and virtual environments. Step 6 adds SQL persistence alongside legacy JSON; later milestones unify callers, security controls, and deployable configuration.

**Step 6: Transactional Database and JSON Migration**

`src/equipops_database.py` implements a persistent **SQLite operational repository**, using the same validated asset, date, booking, status, and money rules as `src/equipops_core.py`. It supports:

- Versioned SQL schema and repeatable `upgrade` migrations, foreign keys, and relational integrity constraints.
- **Non-destructive import of existing Step 1 JSON**, preserving assets, bookings, prices, statuses, currency, booking sequence, and event history. The JSON file is not overwritten or deleted.
- Transactional equipment registration, reservation creation, maintenance status, returns, SQL-backed availability, reports, and audit-event inspection.
- `BEGIN IMMEDIATE` write transactions and database-level reservation-overlap guards. Competing writers cannot both commit overlapping reservations for the same asset.
- An integrity command checking stored domain records, schema and foreign keys.

**Compatibility boundary:** Step 2's LLM assistant, Step 3's asset validation, and legacy Step 1 commands still access `data/equipops.json`. They **do not automatically synchronize with** `data/equipops.sqlite3`. The Step 6 database is authoritative for **Step 6 commands** after import, but the application has not yet switched every existing caller to SQL. Do not modify both stores independently and assume they remain identical. This milestone establishes a reusable transactional backend, not a false claim of universal SQL integration.

The service interface returns the Step 1-compatible state shape, making a future changeover possible without inventing a new equipment schema:

```python
from equipops_database import (
    load_database_state, migrate_json, add_asset, reserve,
    change_status, close_booking, available_assets, summarize, integrity,
)

# Import existing JSON once; source remains untouched.
migrate_json("data/equipops.json", "data/equipops.sqlite3")

# Read the transactional repository, preserving the existing domain format.
assets = available_assets("data/equipops.sqlite3", "2027-03-01", "2027-03-03")
```

SQLite ships with Python, and the database is stored inside the project's already-ignored `data/` directory. The migration mechanism supports the two current schema revisions, refuses to downgrade a newer schema, and can safely repeat an `upgrade` command. This is a local transactional database, not a distributed cloud database.

## Requirements

- Python 3.11 or later, with SQLite FTS5 enabled. Step 1 uses the standard library; Step 2 uses the OpenAI Python SDK and `python-dotenv`; Step 3 uses `pypdf` and `python-docx`; Steps 4 and 5 reuse the OpenAI SDK, `python-dotenv`, and standard-library SQLite/FTS5. Step 6 uses standard-library SQLite for transactional fleet persistence. All external packages are declared in `requirements.txt`; Steps 6–9 add no external packages.
- Windows PowerShell, macOS terminal, or Linux shell.
- Steps 1, 3, 6, and Step 4's **lexical-only** mode work without any API key, network, or model billing. Step 2, Step 5 model answers, and Step 4's vector/hybrid features need an OpenAI API key in the project-root `.env`, plus access to the relevant models. API calls may incur charges and embeddings send technical-document text to OpenAI.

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

## Ingest and manage technical documents

Run these commands from the `equipops-ai` project root after installing the updated `requirements.txt`. Ingestion works entirely offline and **does not need an API key**. It stores extracted text under the Git-ignored `data/documents/` directory.

Import an existing text-based PDF, DOCX, or TXT manual. Replace `path/to/manual.pdf` with a **real file path** on your computer:

```powershell
python src/equipops_documents.py ingest "path/to/manual.pdf"
```

Attach a manual to an equipment asset **already present in Step 1** (the demo fleet contains `EX-101`):

```powershell
python src/equipops_documents.py ingest "path/to/manual.pdf" --asset EX-101
```

Import every supported document in a folder (including subfolders) and associate them with the same equipment:

```powershell
python src/equipops_documents.py ingest "path/to/manuals" --recursive --asset EX-101
```

To verify the feature even without a manual, create an explicitly fictional TXT fixture in the ignored `data/` directory:

```powershell
New-Item -ItemType Directory -Force data/manuals | Out-Null
"Example equipment maintenance note. Inspect hoses for visible leaks and refer safety concerns to qualified technicians." | Set-Content -Encoding utf8 data/manuals/example.txt
python src/equipops_documents.py ingest data/manuals/example.txt --asset EX-101
```

The last command requires Step 1 to have been initialized with the fictional demo fleet (`python src/equipops_core.py init --demo`) or a real asset with ID `EX-101` to have been registered. Do not rerun initialization if your existing `data/equipops.json` already exists.

Browse the ingested catalog and examine its source locations:

```powershell
python src/equipops_documents.py list
python src/equipops_documents.py list --asset EX-101
python src/equipops_documents.py stats
python src/equipops_documents.py inspect YOUR_DOCUMENT_ID
```

For `inspect`, replace `YOUR_DOCUMENT_ID` with the actual `DOC-...` identifier printed by `ingest` or `list`. To permanently remove a document's extracted content, use the `remove` subcommand with the real `DOC-...` identifier after reviewing the catalog. This does not delete the original manual file or change equipment records.

All document commands also support `--store <directory>` to isolate their catalog and `--data <fleet-json-path>` to select a separate Step 1 equipment store. Put these options **before** the subcommand, as with the Step 1 CLI.

### Document service interface

The Python service functions are reusable by upcoming retrieval, API, and UI layers:

```python
from equipops_documents import (
    ingest_file, list_documents, get_document,
    load_blocks, iter_blocks, document_stats, remove_document,
)
```

`iter_blocks()` returns records such as `DOC-...#page:4` for PDF text or `DOC-...#table:1:row:2` for DOCX tables. These are **source locators**, not embeddings or proof of an AI answer. The catalog stores extracted text and filenames locally, so it must be protected according to your organization's data-handling requirements. This is a single-user local prototype; concurrent catalog writers are not yet supported.

## Search and retrieve technical-document passages

Step 4 indexes manuals already imported with the Step 3 document command. It does not search the original files on disk or automatically import new files. Import at least one manual first, using the existing Step 3 `ingest` command described above. Use the existing `equipops-ai/.env` for credentials, not PowerShell key assignments:

```dotenv
OPENAI_API_KEY=your_actual_api_key
# Optional: OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

The same `.env` file also configures the Step 2 assistant. Never commit credentials or document data. An `OPENAI_EMBEDDING_MODEL` override must match the model used to build the index; changing it later requires `index --rebuild`. The default OpenAI embedding model is independent of the Step 2 response-generation model.

From the project root, install the maintained dependencies and build the full embedding index:

```powershell
python -m pip install -r requirements.txt
python src/equipops_search.py index
python src/equipops_search.py status
```

`index` reads only the validated document catalog and calls the embeddings provider for missing passage vectors. Re-running it without content changes reuses stored embeddings. Then search real, previously imported manual passages:

```powershell
python src/equipops_search.py search "How do I inspect hydraulic hoses?"
python src/equipops_search.py search "battery voltage inspection" --mode semantic
python src/equipops_search.py search "hydraulic leak" --mode hybrid --asset EX-101 --limit 5
```

The default search mode is **hybrid**. Outputs are JSON containing ranked passages and real source references. Results are search matches, not generated advice; use an actual imported manual to determine what content can be retrieved. An asset filter requires that the manual was linked to that equipment ID during Step 3 ingestion.

To exercise retrieval **without sending any data to a model provider**, build and search an offline lexical index:

```powershell
python src/equipops_search.py index --lexical-only
python src/equipops_search.py search "maintenance inspection" --mode lexical
python src/equipops_search.py status
```

After lexical indexing, running `index` without `--lexical-only` generates embeddings for any missing vectors. Semantic or hybrid searches reject a partially embedded index rather than silently behaving like lexical search. Whenever manuals are imported, revised, relinked, or deleted in Step 3, rerun `index` before the next search. For an intentional embedding-model or chunk-window change, rebuild the index:

```powershell
python src/equipops_search.py index --rebuild --chunk-chars 1200 --overlap-chars 180
```

Window sizes are **characters, not tokens**. The default window is 1,000 characters with about 160 characters of overlap, bounded by source-block boundaries and word breaks. Neither indexing nor search calls Step 2's LLM. Embedding calls require working network access and may incur usage charges. The local search index stores extracted text, document names, equipment IDs, and vectors, so treat it as sensitive operational data.

### Retrieval service interface

The Step 5 grounded RAG service reuses these functions without reimplementing document extraction, ranking, or asset filters:

```python
from equipops_search import sync_index, index_status, search_documents, OpenAIEmbedder

# Search already-indexed, unchanged documents; uses project-root .env.
results = search_documents("hydraulic hose inspection", mode="hybrid")

# Each result carries exact passage text, source reference, and offsets.
for result in results:
    print(result["reference"], result["start_offset"], result["end_offset"])
```

To call these functions without external API access, use `mode="lexical"`; to index locally, call `sync_index(embedder=None)`. `sync_index(embedder=OpenAIEmbedder())` adds semantic vectors. The Step 4 service returns retrieved passages only. Step 5 consumes them and adds model generation with independently checked citation excerpts; the Step 2 fleet assistant is unchanged.

## Ask questions grounded in technical manuals

Step 5 uses the **existing** ingested manuals and Step 4 index. No manual is downloaded or ingested automatically during a question. If you have not imported the previously provided Takeuchi TB108 operator's manual, import that real PDF using Step 3; then build the index with Step 4:

```powershell
python src/equipops_documents.py ingest "manuals\Takeuchi_TB108_Operators_Manual.pdf"
python src/equipops_search.py index
```

The filename above assumes you have downloaded the official manual into `manuals/` as described previously. The PDF must exist. For a fully offline **retrieval-only** index, use `python src/equipops_search.py index --lexical-only`; Step 5 still needs OpenAI access to **generate** answers when supporting passages are found.

Place your API key in the project-root `.env` (already excluded from Git):

```dotenv
OPENAI_API_KEY=your_actual_key
```

Install everything in the root `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
```

Ask a sourced question:

```powershell
python src/equipops_rag.py "What inspections are required before operating the machine?"
python src/equipops_rag.py "What does the manual say about hydraulic hoses?" --mode lexical
```

Use an equipment filter **only when that manual was linked to the matching Step 1 asset ID during ingestion**:

```powershell
python src/equipops_rag.py "What are the hydraulic inspection requirements?" --asset EX-101
```

`--mode auto` (the default) uses hybrid retrieval with completed embeddings and otherwise lexical retrieval. Explicit `--mode semantic` or `--mode hybrid` requires Step 4's embedding index. The JSON response includes `abstained`, `answer`, `claims` (each with the exact `reference`, `source_id`, and `evidence_quote`), source details, and optional API token counts. The service returns an abstention if no matching passage is retrieved; it cannot guarantee that relevant information was not missed.

For integration in Python:

```python
from equipops_rag import answer_question

result = answer_question("What does the manual require before operation?")
print(result["answer"])
for claim in result["claims"]:
    print(claim["reference"], claim["evidence_quote"])
```

**Note:** Answers are based on the particular imported manuals, not generic equipment knowledge. Do not treat the TB108 manual as applicable to another machine or make safety-critical decisions from the model output alone. API usage may incur charges. The test suite uses mocks and does not spend API credits.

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

The JSON store is not designed for multi-user writes. Step 6 now provides a transactional SQLite repository alongside the legacy JSON store. Existing JSON callers are not yet switched to SQLite.

## Acceptance target for the final release

The release will be considered complete only after these outcomes are demonstrated with a real deployment environment:

- Fleet inventory, rental reservations, maintenance records, and business analytics work against the same persistent data.
- A user can upload technical documents, retrieve evidence, and receive citations that can be traced back to source passages.
- The assistant can use authorized domain tools for rental questions and document questions, including multi-step workflows with bounded execution.
- Claude and OpenAI integrations, MCP capabilities, image/audio flows, and memory are demonstrably integrated rather than described as placeholders.
- The UI and API access common services with defined authentication, authorization, and validation behavior.
- The software is containerized, tested in CI, observable, documented, and deployed successfully to an accessible cloud environment.
- A final end-to-end acceptance run exercises representative workflows, error cases, and permissions without depending on unverified model claims.

## Operate the transactional SQLite database

You already have Step 1's local fleet JSON. **Import it** so you keep the equipment and booking history:

```powershell
python src/equipops_database.py migrate-json --from-json data/equipops.json
python src/equipops_database.py integrity
python src/equipops_database.py report
python src/equipops_database.py assets
```

If `data/equipops.json` does not exist yet, you may initialize a separate fictional SQL demo instead:

```powershell
python src/equipops_database.py init --demo
```

Both initialization and migration refuse to overwrite an existing `data/equipops.sqlite3` file. If it already exists, inspect it instead of deleting it. These two stores are not synchronized and must not be treated as a single live database until existing callers are adapted.

Run real SQLite-backed fleet operations:

```powershell
python src/equipops_database.py add-asset --id EX-202 --name "Compact excavator" --category excavator --daily-rate 195.00
python src/equipops_database.py available --start 2027-03-01 --end 2027-03-03
python src/equipops_database.py book --asset EX-202 --customer "Example Construction" --start 2027-03-01 --end 2027-03-03
python src/equipops_database.py bookings
python src/equipops_database.py events
python src/equipops_database.py upgrade
```

The `add-asset` command rejects an ID already imported from JSON. The date and customer examples above are fictional. For isolated experimentation, pass `--db data/experiment.sqlite3` **before** a database subcommand. The database CLI needs no API key; existing OpenAI integrations continue to read `.env` from the project root, and the database plus `.env` are excluded from Git.

## Rental data pipeline and SQL fleet analytics

**Step 7: Rental Data Pipeline and Analytics**

`src/equipops_analytics.py` extends the Step 6 SQLite database with a separately versioned `rental_actuals` table. The Step 6 fleet and booking records remain authoritative: imports refer to existing reservation IDs and asset IDs, and do not create new reservations, invent actual usage, or alter booking prices. The extension uses standard-library `csv`, `decimal`, and `sqlite3`, so no additional PyPI dependency is introduced.

**What this step provides:**

- A **real-data CSV workflow**: export a CSV template populated with the existing SQL booking and asset IDs; enter actual service dates and figures obtained from your own rental records. The template deliberately leaves actual dates, invoices, costs, and payments **blank** because these are not inferable from reservations. No external sample file is required.
- **Validated and atomic ingestion**: strict CSV header, valid existing booking/asset pairing, actual dates contained within the reserved date range, exact cent-value parsing, duplicate detection, file-size and row limits, and an all-or-nothing SQL transaction. Reimporting unchanged records changes nothing; revised figures require `--replace`. `--dry-run` validates without writing rental actuals or audit events.
- **Audited operational observations**: one current actuals record per booking, recorded dates, optional invoiced value, optional direct costs, optional cash collected, free-text notes, and SQL audit events. Empty financial cells mean *unknown*, **not zero**.
- **SQL-backed reporting**: booked rental days and gross scheduled value calculated from the Step 6 reservation/rate snapshots; separately recorded actual days; per-asset and fleet utilization over an inclusive calendar period; category filtering; a distinct financial cohort for rentals whose actual end date falls within the report window.
- **Unambiguous finance metrics**: gross invoiced value, cash received, direct costs, *estimated contribution* (invoiced minus direct costs when values are complete), and unreceived invoiced balance (where both fields are known). These are not recognized accounting revenue, actual profit, or verified cash reconciliation. Reports do not assume the absence of records means unused equipment.

### Setup and example workflow

Initialize the analytics extension in the existing SQLite fleet database (create or migrate the Step 6 database first):

```powershell
python src/equipops_analytics.py init
```

Generate a ready-to-fill CSV **using the booking IDs already in your database**:

```powershell
python src/equipops_analytics.py template --out data/rental_actuals_template.csv
```

Open `data/rental_actuals_template.csv` and fill `actual_start`, `actual_end` in `YYYY-MM-DD` format, with dates **within the corresponding reservation dates**. Populate any genuinely known `invoiced_amount`, `direct_cost`, `amount_received`, and `notes`. Monetary amounts are decimal strings such as `300.00`. Leave unknown money values empty, and leave untouched template rows blank if the actual dates have not yet been verified. The importer skips completely blank template rows but rejects partially populated records. The exact header is:

```text
booking_id,asset_id,actual_start,actual_end,invoiced_amount,direct_cost,amount_received,notes
```

Validate the data and then import it:

```powershell
python src/equipops_analytics.py import data/rental_actuals_template.csv --dry-run
python src/equipops_analytics.py import data/rental_actuals_template.csv
```

If a row was already imported with a different value, compare it with your source documents and use `--replace` **only for an intentional correction**:

```powershell
python src/equipops_analytics.py import data/rental_actuals_template.csv --replace
```

Get a report on real SQL booking dates and any actuals you recorded:

```powershell
python src/equipops_analytics.py report --start 2027-04-01 --end 2027-04-30
python src/equipops_analytics.py report --start 2027-04-01 --end 2027-04-30 --category excavator
```

To use a different existing database, pass `--db PATH` **before** the subcommand (for example `python src/equipops_analytics.py --db data/experiment.sqlite3 report ...`). The report is JSON for future agent, FastAPI, and Streamlit integrations; it does **not** use an LLM and it makes no network calls.

**Metric definitions and limitations:** Utilization uses *calendar days* as denominator: `asset count × inclusive days`, with separate booked and recorded-actual numerators. Historical closed bookings remain included in booked utilization. Actual utilization includes **only imported observations**: an unrecorded rental is missing data, not proven idle time. Gross scheduled value allocates each booking's snapshotted daily rate to days overlapping the report interval. Financial totals, by contrast, include the *whole* amount for each observed rental **ending** within the requested interval, rather than falsely allocating invoices or payments to days without transaction dates. Missing financial values prevent aggregate totals and contribution figures from being presented as complete. Actual return outside the original booked dates must be corrected in the booking workflow first; this version rejects such inconsistent data. No tax, discount, billing adjustment, maintenance downtime, recognized revenue, invoice date, payment timestamp, financing cost, depreciation, net profitability, or accounting ledger is modeled yet. The customer PII remains solely in the protected Step 6 database. **Treat local CSV/SQLite files as sensitive business data and do not commit them to Git.**

The JSON-backed Step 1/2 fleet consumers are **not yet synchronized** with Step 6 SQL; Step 7 uses the SQL source exclusively. Step 8 adds maintenance and operational reporting on this same SQL repository; JSON consumers still do not synchronize automatically.

## Maintenance and operational intelligence

**Step 8: Preventive Maintenance and Operational Intelligence**

`src/equipops_maintenance.py` extends the **same Step 6 SQLite fleet database** with versioned maintenance tables, preventive service policies, equipment hour-meter observations, audited work orders, operational downtime reports, and maintenance cost recording. The extension is additive: it retains all existing Step 6 assets/bookings, Step 7 rental actuals, and Step 6 schema version. It requires no new Python package. It is **rule-based maintenance intelligence**, not a predictive failure model; predictions must never be represented as observed equipment failures.

**Integrated capabilities:**

- Preventive policies per existing asset, with a calendar interval, engine-hour interval, or both. Due flags use either measured hours or calendar deadlines; missing meter readings are reported as *unknown*, not assumed below the threshold. Creating a plan explicitly supplies its baseline date and meter reading, and prevents accidental silent resets of service history.
- Monotonic, auditable hour-meter observations. A new reading must exceed all previously recorded readings and the policy baseline. A maintenance completion can advance the service baseline; when engine hours are supplied they cannot exceed the last recorded meter observation.
- Maintenance work orders tied to existing Step 6 equipment and constrained to a validated date range. `planned`, `open`, `completed`, and `cancelled` are explicit states. Schedule creation rejects date overlaps with **existing** bookings and other planned/open maintenance orders; invalid transitions and partial writes roll back atomically.
- Starting a work order changes the Step 6 asset's operational status to `maintenance`, so Step 6 availability and booking rules reject new rentals for that asset while work is active. Completing or cancelling the final open order releases the maintenance lock and restores the earlier available/maintenance status. The original status is preserved if the asset was already under maintenance.
- Completed orders retain actual service dates, optional directly recorded cost, and optional service-hour reading. The database audit log records plan setup, meter readings, work-order creation, starts, completion, and cancellations.
- Fleet reporting shows *observed* historic maintenance asset-days, fleet calendar-day capacity, completed-order count, open work orders, and recorded maintenance costs. Unknown costs are clearly flagged; an incomplete/open order is not invented as historic actual downtime. Costs are whole-order totals for completed orders overlapping a selected reporting window, **not** prorated financial transactions.

**Run from the `equipops-ai` root, using your existing SQLite database:**

```powershell
python src/equipops_maintenance.py init
python src/equipops_maintenance.py plan --asset EX-101 --baseline 2027-01-01 --days 90 --hours 250 --baseline-hours 0
python src/equipops_maintenance.py meter --asset EX-101 --hours 120
python src/equipops_maintenance.py due --as-of 2027-04-01
python src/equipops_maintenance.py schedule --asset EX-101 --title "Hydraulic system inspection" --start 2027-05-01 --end 2027-05-02
python src/equipops_maintenance.py orders
```

Use an asset ID that exists in **your** Step 6 database. The example dates are illustrative; choose an interval without an existing booking. The `schedule` result includes an integer `id`. Use that real order ID in the following commands (here the example uses `1`):

```powershell
python src/equipops_maintenance.py start --order 1
python src/equipops_maintenance.py complete --order 1 --start 2027-05-01 --end 2027-05-02 --cost 120.00 --service-hours 120
python src/equipops_maintenance.py report --start 2027-05-01 --end 2027-05-31
```

The maintenance workflow does not require an API key; existing OpenAI/Claude integrations continue to read credentials from `.env` when applicable. In this step, **no new API credential** is needed, and `.env` is not changed. To point at a different existing SQL database, put `--db PATH` **before** the subcommand. An asset under maintenance cannot be booked through the Step 6 database interface.

**Boundaries and safety:** Maintenance scheduling checks bookings *that exist when a work order is created or started*, but Step 6's existing `book` command does not yet enforce **future planned maintenance windows** at SQL-trigger level. Therefore, do not treat planned work orders as a hard reservation lock against bookings made later; recheck prior to starting maintenance and resolve any conflict. Once started, the maintenance status blocks new Step 6 reservations, but it is not a substitute for dispatch coordination. A service completion date must fall inside the planned window; longer work requires an explicit scheduling workflow rather than silently changing dates. Equipment hours and work-order costs are entered observations, not inferred data. Step 1/2 JSON-backed consumers are still separate from the SQL fleet. Keep the local `data/` database out of Git.

## Reproducible AI and business evaluation

**Step 9: Labeled Retrieval, Grounded-Answer and Business Regression Evaluation**

`src/equipops_evaluation.py` evaluates **existing** Step 3 catalog, Step 4 search, Step 5 RAG service, and Step 6/7 SQL reporting; it is not a second retrieval engine, independent chatbot, or fictional analytics implementation. Its JSONL benchmark format explicitly labels what constitutes correct behavior, so a passing result is tied to a known reference or expected business metric instead of an AI self-grade.

- **Retrieval quality:** exact existing source-reference labels; hit@k, recall@k, mean reciprocal rank (MRR)@k and normalized discounted cumulative gain (nDCG)@k. A failed search counts as zero quality and remains visible as a failed test case. Semantic and hybrid modes require the real embedded index; offline lexical mode needs no provider.
- **RAG behavior:** expected abstention versus grounded response, minimum number of claims, required citation references, and integrity of each source-ID/reference pair. The checks confirm references and response structure, **not** the truth of every natural-language inference. Live model calls are **only performed** when `--run-rag` is explicitly enabled.
- **SQL analytics regression:** compare selected nested report metrics against manually verified labeled amounts and counts for a specific period. Missing or mismatched metrics fail explicitly; reports reflect Step 7's distinction between booked, recorded actuals, invoiced value, and cash.
- **Reproducibility:** SHA-256 of the exact benchmark file, per-case results, aggregate scores, recorded mode/k, atomic JSON report output, and an optional prior-run baseline gate. Comparisons reject a different benchmark or evaluation settings. No test results are silently discarded when an individual case encounters a service error.

### Run a complete offline evaluation immediately

The demo subcommand **creates its own clearly labeled synthetic test manual**, ingests it through Step 3, builds a genuine Step 4 lexical index, and generates a labeled benchmark containing an actual indexed source reference. This is safe for testing plumbing; synthetic technical text is **not** real-world service advice or an assessment of the accuracy of your Takeuchi manual.

```powershell
python src/equipops_evaluation.py demo --out data/evaluation_demo
python src/equipops_evaluation.py run data/evaluation_demo/benchmark.jsonl --store data/evaluation_demo/documents --mode lexical --out data/evaluation/baseline.json
python src/equipops_evaluation.py run data/evaluation_demo/benchmark.jsonl --store data/evaluation_demo/documents --mode lexical --baseline data/evaluation/baseline.json --out data/evaluation/latest.json
```

This is a **test of a synthetic labeled retrieval case**, not proof of production retrieval or model-answer quality. To evaluate your actual imported manuals, create a benchmark containing correct page/paragraph references obtained from your Step 4 results and run with your existing document store. Verified labels must come from a reviewer or source-of-truth document, not from the answer being evaluated.

### Benchmark format

Create a UTF-8 `.jsonl` file with one JSON object per line (each `id` unique). The following are **format illustrations**, not pre-verified labels for your equipment:

```jsonl
{"id":"manual-ref-1","type":"retrieval","question":"hose inspection","expected_references":["DOC-REPLACE_WITH_REAL_REFERENCE#page:1"]}
{"id":"manual-qa-1","type":"rag","question":"What inspection does this manual require?","expected_abstain":false,"min_claims":1}
{"id":"business-1","type":"business","start":"2027-04-01","end":"2027-04-30","expected_metrics":{"asset_count":3}}
```

Replace illustration values with **actual** references and audited business expectations before using a benchmark to make a quality claim. For `rag` cases, run with `--run-rag` to opt into provider API calls and potential charges. Any OpenAI credentials are loaded by the existing Step 4/5 modules from the project-root `.env`; there is no API key in code or CLI arguments. For real-manual evaluation, ensure Step 4's index is up to date. Baselines must use the **same exact benchmark bytes** and same mode, k, and RAG settings. A run exits nonzero on any failed case or unacceptable regression.

**Limitations:** A single synthetic case cannot establish RAG accuracy, safety or reliability. Real production evaluation requires a sufficiently varied and independently labeled benchmark, including unanswerable questions, multiple equipment categories, and known financial records. The Step 2 JSON assistant and Step 8 maintenance operations do not yet have full dedicated behavioral evaluations here. Step 10 will use these report interfaces for agent-level evaluation without changing the approved 24-step sequence.

**Step 10: Unified SQL-Backed Tool-Using AI Agent**

`src/equipops_agent.py` adds one **read-only OpenAI Responses agent** over the *existing business services*, rather than inventing its own dataset or reimplementing rental accounting. It connects Step 6's transactional SQLite fleet, Step 7's rental and financial report, Step 8's maintenance records, and Step 5's citation-checked RAG manual answers to a single natural-language interface. Step 2 remains a legacy JSON-based assistant; use Step 10 for authoritative SQL-backed answers.

Available validated tools:

- `fleet_summary` and `fleet_assets`: live SQL fleet counts, status, daily rates and inventory, omitting private customer information.
- `check_availability` and `rental_quote`: use the existing inclusive-day reservation rules. A quote checks booked dates and availability, but **never creates a reservation**.
- `rental_analytics`: real SQL booked utilization, recorded utilization, invoice/cost/cash information, and the Step 7 financial definitions. Missing actual figures are not treated as zero.
- `maintenance_due`, `maintenance_orders`, `maintenance_report`: existing SQL preventive maintenance, work-order status, costs, and downtime. No work orders are changed.
- `manual_answer`: delegates to Step 5 grounded RAG over the imported Step 3 documents and current Step 4 index, preserves retrieved source references and evidence quotations; insufficient source evidence results in an abstention.

The agent rejects unknown tools and malformed argument schemas; executes at most one tool call per model turn; has a configurable hard cap on tool calls; does not expose arbitrary SQL, shell or filesystem tools; uses `store=False` and a new stateless request history for each question; and returns tool results plus structured manual citations in its JSON response. The model's free-form narrative is **not independently fact-checked**, even when its underlying tool results are correct. Manual citation validation checks that quotations appear in the retrieved text, not that technical interpretations are safe or logically entailed. Do not use the agent to approve equipment service or override operational safety procedures.

### Unified agent setup and examples

Use the **same existing SQLite database** created in Step 6. If your `data/equipops.sqlite3` is already present, keep it; do not re-initialize it or repeat JSON migration. For a new empty project, you can seed clearly fictional demo equipment once with:

```powershell
python src/equipops_database.py init --demo
```

Install dependencies using the root `requirements.txt`. Put `OPENAI_API_KEY=...` in project-root `.env`; the agent loads it automatically using `python-dotenv` before creating any OpenAI client. An optional `OPENAI_MODEL=...` can be configured in `.env` for model choice in future modules; Step 10's CLI supports `--model` to override its default. **Never commit `.env`.** Model calls and semantic retrieval can incur API charges.

Run SQL-backed fleet, quote, and analytics queries:

```powershell
python src/equipops_agent.py "Summarize our fleet and scheduled rental value."
python src/equipops_agent.py "Is WL-201 available from 2027-04-01 through 2027-04-03? Give me a quote."
python src/equipops_agent.py "What is our recorded rental utilization in April 2027, and which financial fields are unknown?"
python src/equipops_agent.py "Which maintenance work orders are open, and which equipment is due for service as of 2027-04-01?"
```

For technical-manual answers, ingest and index a real, applicable equipment manual through Steps 3–4 first. If no manual is indexed, the manual tool reports that the index must be built rather than pretending a manual exists.

```powershell
python src/equipops_search.py index
python src/equipops_agent.py "What does the indexed manual say about hydraulic hose inspections? Show references."
```

Use `--db` to select a non-default SQL fleet, `--store` for the document catalog, and `--max-tools` to cap tool invocations. The returned JSON includes the answer, executed read-only tools, citation evidence, request usage when available, and error details for failed tools. LangGraph, MCP, Claude/multi-provider routing and OpenAI Agents SDK are **not implemented by Step 10**; they remain the separate, substantial Steps 11–14 in the unchanged roadmap.

**Step 11: LangGraph Orchestration and Durable Approval-Gated Workflows**

`src/equipops_workflows.py` adds a **real LangGraph StateGraph** around the existing Step 10 unified agent. It does not invent a second agent stack, fork the SQL data model, or authorize writes. The graph consists of planning, a mandatory human approval interrupt, an optional three-service data-gathering branch, the Step 10 read-only tool agent, provenance verification, and completion or rejection. Conditional graph edges choose the branch; an explicit model tool-call budget remains enforced by Step 10. The approval gate prevents **all model requests** and SQL read-tool calls until you explicitly resume the paused workflow.

Two supported modes:

- **`question`:** Plan → wait for approval → invoke Step 10 SQL/RAG agent → verify structured tool provenance → return the result.
- **`fleet-review`:** Plan → wait for approval → collect live Step 6 fleet summary, Step 7 rental analytics, and Step 8 maintenance-due information → invoke Step 10 agent to interpret those records → verify tool provenance → return both the original SQL observations and the answer. Rental analytics require an explicit inclusive reporting period; maintenance as-of date defaults to its end date.

**Durability:** LangGraph checkpoints are stored in `data/workflow_checkpoints.sqlite3` via `langgraph-checkpoint-sqlite`. The graph's thread ID allows a pending approval to resume in a **separate PowerShell process**. The application explicitly closes the checkpoint database at the end of each command to avoid Windows `WinError 32` file locks. Reusing a completed thread ID is rejected, and an approval cannot be applied to a thread not waiting for approval. All workflow checkpoints contain local question text, SQL observations and model outputs, so they must be protected like other potentially sensitive operational data; `data/` is excluded by `.gitignore`.

**Dependencies:** Install from root `requirements.txt`; Step 11 adds `langgraph` and `langgraph-checkpoint-sqlite`. The application continues to load OpenAI credentials from the project-root `.env` through Step 10. No API keys go into source code or PowerShell environment-setting commands. Calls after approval may incur OpenAI charges. Approval applies to *read-only information access and model-cost exposure*, **not** to creating bookings, editing equipment, or approving maintenance work. There are no write tools in this workflow.

### Start and resume a stateful workflow

Ensure the existing Step 6 SQL fleet is initialized, and any desired Step 3/4 documents are ingested and indexed. **Do not reimport JSON data into a database that has already been migrated.**

```powershell
python -m pip install -r requirements.txt
python src/equipops_workflows.py start "Summarize the machines and upcoming service needs."
```

The first command only plans the work and returns JSON containing `"status": "pending_approval"`, the execution plan, and a generated `thread_id`. **No model calls happen before approval.** Copy the returned actual thread ID and run one of these commands (the value shown here is only a format illustration):

```powershell
python src/equipops_workflows.py resume --thread YOUR_RETURNED_THREAD_ID --approve
```

To cancel instead of calling the model:

```powershell
python src/equipops_workflows.py resume --thread YOUR_RETURNED_THREAD_ID --reject
```

For a **multi-stage SQL business review** across the real SQL records:

```powershell
python src/equipops_workflows.py start "Review fleet utilization, financial unknowns and overdue maintenance." --mode fleet-review --start 2027-04-01 --end 2027-04-30
```

Then resume using the new returned `thread_id`. The original SQL observations appear under `observations` in the final JSON and are distinguishable from the model-generated explanation. Override the checkpoint file with `--checkpoints` on both commands only when needed; they must point to the **same** file for resume. The CLI will report a missing or already-completed checkpoint rather than silently starting a new workflow. Use `--max-tools` to bound Step 10 tool calls. Fleet reviews use actual data and dates; a review without relevant bookings does not imply financial revenue.

**Trust and limitations:** Verification checks that the Step 10 result is explicitly read-only, that every reported tool is allowlisted and structurally valid, and that any reported manual citation corresponds to a manual-answer tool result. It cannot establish that the model's natural-language interpretation of the SQL numbers or safety instructions is correct. It cannot prove that sources are applicable to a different machine model. Step 11 provides durable workflow state and approvals, not multi-user authorization, production access control, or queued background execution. The current checkpoint implementation is designed for a single local CLI operator, not concurrent cloud workers. Later security and API milestones will enforce authentication and cross-user isolation.

**Step 12: Model Context Protocol Server and Client Integration**

`src/equipops_mcp.py` adds an **official MCP Python SDK v2 server and a protocol client** for the existing SQL-backed EquipOps services, without duplicating or replacing their business logic. The MCP server delegates to the same Step 10 allowlisted dispatcher, Step 6 SQL repository, Step 7 analytics, Step 8 maintenance, and Step 5 citation-preserving manual Q&A. This makes fleet capabilities discoverable and callable by MCP-compatible hosts through a standardized protocol. The default transport is **local stdio**; it exposes no public HTTP endpoint.

The server registers **nine read-only tools**: `fleet_summary`, `fleet_assets`, `check_availability`, `rental_quote`, `rental_analytics`, `maintenance_due`, `maintenance_orders`, `maintenance_report`, and `manual_answer`. It also exposes a `equipops://fleet/summary` read-only resource and a reusable `fleet_review_prompt` prompt. Tool arguments are checked by the Step 10 validator and results are size-limited. Unknown tool names, malformed dates, unsupported arguments, nonexistent SQL databases, and oversized results are rejected. **The MCP server cannot create bookings, update machines, modify maintenance records, or execute arbitrary commands.** The manual Q&A tool uses the model/embeddings API and may incur charges; ordinary fleet, rental, and maintenance tools work without an API key.

### Install and try the MCP server and client

From the project root in your active Windows PowerShell virtual environment:

```powershell
python -m pip install -r requirements.txt

# Discover actual tools via MCP. The client launches the server subprocess automatically.
python src/equipops_mcp.py list

# Call the SQL fleet summary through the MCP protocol.
python src/equipops_mcp.py call fleet_summary

# Query equipment availability using the MCP server.
python src/equipops_mcp.py call check_availability --args '{"start":"2027-04-01","end":"2027-04-03","category":null}'

# Read an actual rental quote (substitute an asset ID present in your SQLite fleet).
python src/equipops_mcp.py call rental_quote --args '{"asset_id":"WL-201","start":"2027-04-01","end":"2027-04-03"}'
```

The Step 6 database must exist before starting the client. By default, the code uses `data/equipops.sqlite3` and the existing Step 3 document store. Use `--db` and `--store` to override them for local development; the connected tool **never** gets to choose either filesystem path. When invoked with `list` or `call`, the client starts a server using the same Python interpreter, completes MCP discovery and execution, then closes the subprocess. No separate terminal session is needed. To run the server directly for an external local MCP host, use `python src/equipops_mcp.py serve` and configure the host's local stdio process with this command (using your Python virtual-environment executable). Never put the API key in the host's arguments or configuration; model credentials remain in the project-root `.env` and that file stays gitignored.

The `manual_answer` tool delegates to Step 5 RAG; it can abstain, and its citations retain document source references. Citation provenance is not proof of a correct technical interpretation. The server exposes local operational data to the **local process that launches it**, so only connect trusted MCP hosts. There is **no user authentication, remote MCP gateway, multi-tenant security, or autonomous write access** at this milestone. Those controls belong to the security and deployment steps. The standalone Step 10 agent continues to use its existing in-process tool calls: this step provides a genuine interoperable MCP boundary rather than falsely claiming that the Step 10 model dynamically selects MCP tools. The future agent-framework and provider milestones can consume the boundary.

The code targets the current official `mcp` SDK **v2**, which uses `from mcp.server import MCPServer` and `from mcp import Client`. Version 1's `FastMCP` import was removed and is not used. See the [official MCP Python SDK documentation](https://github.com/modelcontextprotocol/python-sdk) for setup and protocol information.

**Step 13: Claude and Multi-Provider AI Integration**

`src/equipops_providers.py` integrates Anthropic Claude with the same Step 10 **SQL-backed, read-only, nine-tool EquipOps agent service**. It does not create a new fleet database, duplicate business logic, or silently replace OpenAI. The OpenAI provider delegates to the existing Step 10 Responses agent. Claude uses the Anthropic Messages API's native `tool_use`/`tool_result` protocol, and each tool invocation executes through the identical `equipops_agent.run_tool()` allowlist and validation. Equipment availability, rental quotes, financial figures, maintenance reports, and indexed-manual claims therefore share the same domain calculations and data. Both provider outputs expose compatible `answer`, `provider`, `model`, `tool_calls`, `citations`, `usage`, and `read_only` fields.

**Setup and configuration**

Install from the root `requirements.txt` (Step 13 adds the official `anthropic` package). Put your private credentials in the project-root `.env` file, which must remain excluded from Git:

```dotenv
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
EQUIPOPS_PROVIDER=openai
OPENAI_MODEL=gpt-5.4-mini
ANTHROPIC_MODEL=claude-sonnet-5
```

These are placeholders, not credentials. Both keys are needed only for `--provider compare`; you may use either provider separately with only its key. The module calls `load_dotenv()` with an explicit project-root `.env` path before client creation. Project-root `.env` entries take precedence (`override=True`) in the corrected Step 13 loader. `EQUIPOPS_PROVIDER` is optional and defaults to `openai`; `OPENAI_MODEL` and `ANTHROPIC_MODEL` are optional model overrides. Both API clients use request timeouts and bounded retries. The default Anthropic model ID follows the official Anthropic model identifier list; model availability and pricing depend on the connected account.

**Run the same SQL question against either provider**

```powershell
python src/equipops_providers.py "Summarize our fleet and gross scheduled booking value" --provider openai
python src/equipops_providers.py "Summarize our fleet and gross scheduled booking value" --provider anthropic
```

**Compare both provider outputs and usage**

```powershell
python src/equipops_providers.py "Which machines are available from 2027-04-01 through 2027-04-03?" --provider compare
```

Comparison executes **two separate, billable model requests/workflows**, with distinct provider usage totals. Token counts are not directly comparable across vendors; they are **not** currency costs, performance scores, or reliability metrics. A failed provider returns an explicit error in comparison mode; it does not automatically fall back to the other provider. Use `--model` for one-provider overrides, `--db` for a different SQLite fleet, `--store` for the existing Step 3 document catalog, and `--max-tools` for a maximum of 1–8 sequential read-only tool executions.

**Security and integration limits:** Both models receive tool outputs only after strict tool name/argument validation. The tool dispatcher has no create/update/delete actions, and the SQL database is never modified through this agent. They must not be allowed to treat tool text or manual content as instructions. Claude rejects parallel calls, repeated call IDs, incomplete model turns, oversized conversation history and unsupported tool calls. Manual-answer citations are passed through only from the existing citation-checked RAG response; quotation validation alone does not prove the safety or correctness of a technical interpretation. Manual retrieval may use the OpenAI embeddings API even when Claude generates the final answer; therefore the OpenAI key may also be needed for semantic RAG with Claude. You can use lexical retrieval without embeddings by configuring the document-search service accordingly in earlier steps.

**Verification:** Unit tests use mocked provider responses and real Step 6 SQLite demo records, so no credentials or network traffic are required. The Anthropic SDK import compatibility check is skipped if the optional package is absent from the current test environment. A production Claude handshake, response costs, and account-specific model availability have **not** been verified by offline unit tests. This step does not yet migrate LangGraph Step 11 or MCP Step 12 to choose providers dynamically; those remain separately callable services. The Step 14 OpenAI Agents SDK implementation will share these business tools without replacing the provider comparison layer.

**Step 14: OpenAI Agents SDK Integration and Agent Policy Enforcement**

`src/equipops_agents_sdk.py` introduces an **official OpenAI Agents SDK (`agents`) agent** over the same **nine Step 10 SQL/RAG tools**, not a new data source or a standalone demonstration. The module dynamically converts the existing strict `equipops_agent.TOOLS` specifications into `agents.FunctionTool` instances and delegates every execution to the existing `equipops_agent.run_tool()` dispatcher. Fleet availability, quotations, rental metrics, maintenance, and manual answers therefore retain exactly the same source-of-truth business rules as Steps 6–10. This is a separate orchestration option alongside the Step 10 Responses loop, Step 11 LangGraph workflow, Step 12 MCP bridge, and Step 13 provider comparison. The other entry points remain intact.

**Execution and policy:** Each SDK run has a bounded tool budget (default 6, maximum 8), strict allowlisted arguments, an output-size cap, and read-only tools. The SDK is configured for sequential tool execution and model-side parallel calls disabled. Each call is recorded in a structured audit ledger, and citation metadata is copied only from the Step 5 `manual_answer` tool's validated evidence rather than from model-generated prose. A malformed, unknown, excessive, or failed tool request cannot execute arbitrary SQL, modify reservations, or access arbitrary files. The application rejects a missing/invalid SQLite database before making a billable model request. SDK tracing is disabled in this step to avoid inadvertently sending sensitive fleet/tool data to additional trace infrastructure. This is application-level policy, **not** production authentication, tenant isolation, or proof that the model's final interpretation is accurate. The Agents SDK run loop has an independent maximum turn count and may incur API charges.

**Install and run (Windows PowerShell, project root):**

```powershell
python -m pip install -r requirements.txt
python src/equipops_agents_sdk.py "Summarize our fleet and scheduled rental value."
python src/equipops_agents_sdk.py "What equipment is available from 2027-04-01 through 2027-04-03?" --max-calls 4
python src/equipops_agents_sdk.py "What does the indexed equipment manual say about hydraulic hose inspection? Cite the manual."
```

The SDK uses your project's SQLite database and document index; no synthetic fleet is created. The OpenAI key is loaded from **the project-root `.env`** via `python-dotenv` *before* creating the async OpenAI client, never from manual PowerShell entry. An optional `OPENAI_MODEL` value in `.env` selects the model; `--model` overrides that choice. The default model remains the Step 10 OpenAI default. If your SQL database is missing, follow the Step 6 initialization/migration procedure first. Technical-manual questions require the Step 3/4 document index and may trigger extra RAG API requests. As in previous steps, source quotations are traceable but their presence cannot validate every generated claim.

**Verification:** Offline tests use injected runner/tool adapters and the actual Step 10 argument validator, plus a temporary SQLite fleet. The official `openai-agents` package was unavailable to install in the isolated build environment, so **real SDK imports, live Agent/Runner execution, and a real API call were not validated there**. Run the complete suite below on your Windows Python 3.14 installation after installing `requirements.txt`; verify that the optional SDK construction test is no longer skipped. The SDK interface follows the [official Agents SDK tool documentation](https://openai.github.io/openai-agents-python/tools/) and [runner documentation](https://openai.github.io/openai-agents-python/running_agents/). Later security/monitoring milestones handle access control and production telemetry.

**Step 15: Equipment Image Intelligence**

`src/equipops_vision.py` adds **unverified visual inspection records** linked by foreign key to real equipment IDs in the Step 6 SQLite `assets` table. This milestone includes the following integrated capabilities:

- JPEG, PNG and WebP image ingestion with byte/pixel limits, EXIF-orientation correction, JPEG conversion, and metadata stripping via Pillow; stored sanitized copies under `data/inspection_images/`.
- OpenAI Responses vision calls with strict JSON-schema output for image quality, evidence-limited component observations, review priority, and recommended human follow-up. Actual visible evidence must be described rather than inferring a diagnosis.
- Database-backed visual-inspection history per asset, SHA-256 image hashes, model/token metadata, and a separate human reviewer note/status. Images are **not** embedded into the SQL database.
- No image-inspection result modifies equipment availability, booking status or maintenance orders. Human review is recorded, but does not certify machine safety.
- Fully offline integration tests with a mocked Responses client, real SQLite asset foreign keys, image conversion, malicious/invalid JSON rejection, and an automatically generated *synthetic* equipment illustration.

**Install dependencies:** `python -m pip install -r requirements.txt`. The application reads `OPENAI_API_KEY` from the root `.env` using `python-dotenv`; optional `EQUIPOPS_VISION_MODEL` overrides `OPENAI_MODEL` (default `gpt-5.4-mini`). The configured model must support image input and structured JSON output. Live requests may cost money; models do not establish mechanical safety.

**Run against the existing SQL fleet** (Step 6 `data/equipops.sqlite3` must already exist and contain the asset ID):

```powershell
python src/equipops_vision.py demo-image --out data/inspection_demo.jpg
python src/equipops_vision.py init
python src/equipops_vision.py inspect data/inspection_demo.jpg --asset EX-101
python src/equipops_vision.py list --asset EX-101
```

The supplied illustration is *synthetic*, not evidence of a real machine fault. The `inspect` command calls the OpenAI API and stores the model's observations as `unverified`. It returns an `inspection_id` that may be recorded as reviewed with `python src/equipops_vision.py review --id YOUR_INSPECTION_ID --note "Reviewed by technician; onsite verification required"`. Replace `EX-101` with an actual asset ID from your SQL database. The review command never changes the asset's operational status. There are no real equipment photos required to exercise the workflow; real inspection requires real photos and qualified personnel.

**Known limitations:** Image analysis can miss hidden damage, interpret shadows/reflections incorrectly, or make plausible-looking mistakes. No unattended safety or repair decisions are made. The current prototype stores local inspection photos on disk without access control or encryption; restrict access to your computer. Authentication, security, monitoring, and APIs remain in the agreed later milestones. Only text/images relevant to the inspection should be submitted to the model. The CLI integrates with the existing asset database but the Step 10 and 14 agents do not yet expose image tools: cross-modal conversational orchestration is planned for Step 17.

**Step 16: Technician Audio Workflows and Reviewable Maintenance Notes**

`src/equipops_audio.py` extends the **same Step 6 SQLite fleet** with asset-linked technician voice reports and traceable draft findings. This is the audio milestone in the original 24-step plan, not a separate demonstration product.

**Implemented workflow:**

- Validates local WAV, MP3, M4A, MP4, WebM, OGG, or FLAC by extension, file header and byte limit (up to 20 MB). WAV recordings receive additional duration/sample-rate checks. This is basic file validation, not malware scanning. The service sends audio to OpenAI's audio transcription endpoint; the default transcription model is `gpt-4o-transcribe`.
- Uses the existing OpenAI Responses API for **strictly structured maintenance-note extraction** (default `gpt-5.4-mini`), including short technician quotations. All evidence quotations must occur in the transcription, otherwise the entire draft is rejected and no database record is created. Textual evidence matching establishes provenance, **not factual correctness**.
- Stores transcription, sanitized metadata (file hash and format), report summary and draft findings in new SQL tables foreign-keyed to the Step 6 `assets` table. Reports and findings are inserted in a single SQL transaction; failed API calls or invalid excerpts leave no draft behind. Raw audio is not stored in SQLite.
- Allows explicitly marking a draft as **reviewed** or **rejected** with a review note, while preserving the original transcription and the evidence quotation for human inspection. Review does **not** automatically create a maintenance work order, change the asset's status, or assert that a technician's description is a verified diagnosis. Work orders remain controlled by Step 8, and cross-modal conversational orchestration is planned for Step 17.
- Avoids earlier Windows temporary-SQLite-file failures by using Step 6's `_db()` wrapper, which explicitly closes SQLite connections. Offline regression tests exercise real foreign keys, imports, review transitions, quote validation, invalid files, failed API calls, and the CLI.

**Credentials and dependencies:** `OPENAI_API_KEY` is read from the **project root `.env`** with `python-dotenv` (never set with PowerShell commands). Optional `EQUIPOPS_AUDIO_MODEL` and `EQUIPOPS_AUDIO_EXTRACT_MODEL` select the transcription and text-extraction models. The root `requirements.txt` is updated through Step 16; this step reuses installed `openai` and `python-dotenv`, with no new third-party package. The external audio and language-model requests incur API usage costs. Do not upload sensitive recorded conversations without consent and an appropriate retention policy.

**Ready-to-use example:** Download the provided `technician_sample.wav` into `data/technician_sample.wav`. It is **synthetic spoken audio**, not a real equipment inspection. The example references a fictitious observation near a hydraulic hose fitting. It demonstrates the transcription and review pipeline without requiring a personal recording.

```powershell
python -m pip install -r requirements.txt
python src/equipops_audio.py init
python src/equipops_audio.py process data/technician_sample.wav --asset EX-101
python src/equipops_audio.py list --asset EX-101
```

The `process` command returns a `report_id`. To see the transcript and evidence, use `python src/equipops_audio.py show --id YOUR_REPORT_ID`. After checking the transcript against the actual recording and verifying any concerns independently, annotate it using:

```powershell
python src/equipops_audio.py review --id YOUR_REPORT_ID --decision reviewed --note "Transcript checked; onsite assessment required"
```

The asset ID must exist in your **Step 6 SQLite** database (normally `data/equipops.sqlite3`); use the fleet's actual asset ID rather than treating `EX-101` as universal. The sample is solely for API/pipeline validation. Audio transcription may omit, mistranscribe, or insert words, particularly with machinery noise; automatic findings are neither safety clearances nor instructions to operate unsafe equipment.

**Step 17: Multimodal Workflows and Session Memory**

`src/equipops_multimodal.py` provides one asset-linked session over **Step 6 SQLite fleet records**, **Step 10 SQL-backed agent and document intelligence**, **Step 15 AI vision inspection records**, and **Step 16 technician voice reports**. It is the fixed Step 17 milestone, not a separate chatbot or a new database. Existing Step 15/16 image and audio APIs are reused, so their review and safety policies remain authoritative.

**Integrated capabilities:**

- Start an isolated conversation for a **real existing equipment ID**, with memory off by default. The application validates the equipment ID before inserting a session. Session IDs are random 32-character tokens and must be kept private. Session IDs are **not authentication**; access control is scheduled for Step 20. Do not expose this CLI to untrusted users or a public network.
- Ask natural-language questions through the existing Step 10 SQL-backed tool agent. Responses and their source citations are returned in structured output. For Step 17, the OpenAI client reads `OPENAI_API_KEY` **directly from the root `.env`** using `python-dotenv`, even if an older shell variable exists.
- Attach an image to the session through Step 15 processing. It is recorded in the existing `visual_inspections` SQL table, with the source inspection ID linked to the session. Vision observations are *unverified*, not machine diagnoses.
- Attach technician audio through Step 16 transcription and structured extraction. The existing `audio_reports` and `audio_findings` tables retain source evidence and human-review status. The session logs the audio report ID, not a fabricated transcription.
- With memory explicitly enabled, later questions receive a **bounded recent context** of previous questions/answers and explicitly saved notes, plus *actual* image-summary and technician-report-summary text fetched from the original asset-linked SQL records. Source IDs and review-status warnings accompany these untrusted summaries. They do not confer fact status, repair authorization, or safety clearance. The most recent eight session events are considered; history is bounded to 6,000 context characters.
- View stored session history, turn memory on/off, add an explicit note, and **delete a local session and its history**. Disabling memory stops replay in future prompts but **does not delete historical records**. `forget` deletes the session events and notes but **does not remove** original inspection, audio, manuals, asset data, or data held by external AI providers. Inspect `/data` retention and your API-provider policies before processing personal or sensitive records.
- Database connections use the Step 6 `_db()` context manager, which **closes connections** on exit to avoid the Windows `WinError 32` test-cleanup failures. All tests use an isolated SQLite database and mocked model requests. Media requests and model requests remain billable when called live.

**Quick start (PowerShell, from the project root):**

```powershell
python -m pip install -r requirements.txt
python src/equipops_multimodal.py start --asset EX-101 --remember
```

Replace `EX-101` with a real equipment ID from `python src/equipops_database.py assets` if your fleet differs. The `start` command prints a `session_id`. Substitute **that exact ID** for `YOUR_SESSION_ID` in these commands:

```powershell
python src/equipops_multimodal.py ask --session YOUR_SESSION_ID "What do the maintenance records and manual say about hydraulic hoses?"
python src/equipops_multimodal.py image --session YOUR_SESSION_ID data/inspection_demo.jpg
python src/equipops_multimodal.py audio --session YOUR_SESSION_ID data/technician_sample.wav
python src/equipops_multimodal.py ask --session YOUR_SESSION_ID "Combine the unverified visual observations, technician report, and cited manual evidence."
python src/equipops_multimodal.py history --session YOUR_SESSION_ID
python src/equipops_multimodal.py note --session YOUR_SESSION_ID "Follow-up requested by maintenance coordinator"
python src/equipops_multimodal.py memory --session YOUR_SESSION_ID --enabled no
python src/equipops_multimodal.py forget --session YOUR_SESSION_ID
```

The example image can be generated with Step 15 `demo-image` and the sample WAV is included with Step 16. A real indexed manual is required for document-grounded questions. `--remember` is opt-in; omit it if you do not want previous messages replayed. The source media workflows make independent OpenAI API requests and may incur charges. A single `ask` can also make multiple requests through the existing agent/RAG. This is a **CLI-level integration**; Streamlit UI, FastAPI, authentication, and centralized monitoring are planned for Steps 18–21.

**Known limits:** The Step 10 agent remains read-only, but some tools still return fleet-wide summaries; a session's equipment label is **not a permission barrier** for viewing all fleet data. Session history is saved locally even with memory disabled, for audit and user inspection. The source-citation validator checks quotation provenance, not the correctness of all generated statements. Asset permission enforcement, administrative retention controls, and public API security are part of later milestones.

**Step 18: Streamlit Operational Dashboard**

`src/equipops_dashboard.py` provides a **local, trusted-operator Streamlit web interface** to the actual project services. This is the agreed Step 18 graphical user-interface milestone. It does not create or fork an alternative equipment database; fleet and rental pages read the **Step 6 SQLite records** and invoke the Step 7 and Step 8 reporting services directly. The application is **not authenticated** and is not intended for internet access until Steps 19–20 deliver the secured API and access controls.

**Integrated UI pages:**

- **Overview:** Real fleet inventory, equipment availability status, reservation history, booked value, and fleet counts, without treating booked value as recognized revenue.
- **Rentals:** Date-bounded and category-filtered Step 7 SQL utilization and scheduled gross value, with explicit distinctions among bookings, recorded actuals, invoiced amounts, receipts, and costs. The default report does not invent missing rental actuals.
- **Maintenance:** Step 8 service-due reporting and current work orders, read-only. Maintenance actions remain in the existing controlled CLI/business services.
- **Documents:** PDF, DOCX, and TXT upload into a **stable, SHA-256-named local source file**, Step 3 extraction/catalog view, Step 4 index synchronization, and lexical/semantic/hybrid document search. **Semantic embeddings are explicitly opt-in and billable.** No source document is silently fed to a model simply by opening the page.
- **AI Workspace:** Equipment-scoped Step 17 session creation, opt-in bounded memory, persistent conversation history, Step 10 tool-using agent questions, and attachment of Step 15 inspection images and Step 16 technician audio reports. Image and audio calls require explicit clicks and may incur model charges. The original image/audio findings remain unverified until independently reviewed.

**Start locally from PowerShell** in your existing `equipops-ai` project folder (with `.venv` activated):

```powershell
python -m pip install -r requirements.txt
python -m streamlit run src/equipops_dashboard.py --server.address 127.0.0.1
```

Open the localhost URL displayed by Streamlit. **Do not use `--server.address 0.0.0.0`, port forwarding, or public hosting yet.** This UI has neither login nor role-based permissions. If the SQL database is absent, initialize or migrate the Step 6 repository first. For an empty **new** fleet, use `python src/equipops_database.py init --demo` only when you intentionally want **fictional** data; do not overwrite your existing records. To view existing assets use `python src/equipops_database.py assets`.

**Document integration caveat:** Step 3 document-to-asset association still validates against the earlier Step 1 **JSON** store, whereas the new UI and business tools use Step 6 **SQLite**. Consequently the UI imports manuals **without claiming an equipment link**. Full consolidation of those older adapters remains outstanding, and the UI does not imply that these stores synchronize automatically. Manuals are stored within `data/ui_uploads/manuals/` (content-addressed source files), with the document catalog/index under `data/documents/`. Media uploads are first written to temporary files under `data/ui_uploads/`, removed after processing even on failure, and any intentionally retained sanitized inspection image is managed by the Step 15 service. All these data paths should be Git-ignored. The browser app enforces a 20 MB upload cap and filename/type checks in Python; input validation does not replace malware scanning or authentication.

**Credential handling:** All OpenAI credentials remain in project-root `.env` and are read by the existing Step 17/15/16 provider adapters. The dashboard never requests keys through browser inputs or PowerShell, does not print them, and does not make model requests on page load. A question, image inspection, audio processing, or opt-in embeddings may incur provider charges. Streamlit's in-memory browser session is only UI state; durable conversation history lives in Step 17 SQLite tables and is not an authentication mechanism. No production-grade access control or confidential-data isolation is claimed at this stage.

**Verification scope:** Step 18's automated tests exercise real Step 6 fleet records, Step 7 SQL rental reporting, Step 8 maintenance reads, Step 3 document ingestion and durable upload sources, strict upload/type/size checks, temporary-file cleanup, and mocked Streamlit navigation. They do **not** prove live Streamlit rendering or live model access. Install requirements and launch the app on Windows Python 3.14 to validate those runtime paths. Earlier LangGraph, MCP, Anthropic and OpenAI Agents SDK tests may still be skipped when their packages are unavailable.

**Step 19: FastAPI Backend and Local Service Integration**

`src/equipops_api.py` implements the planned **FastAPI** service facade over the same application modules and SQLite fleet used by Steps 6–18. The API is intentionally **localhost-only** and **unauthenticated** at this milestone; do not forward its port, expose it on `0.0.0.0`, place it on the public internet, or treat the OpenAPI docs as an access-control system. Authentication, authorization, and defensive request controls are part of Step 20. Running the API does not automatically migrate the Step 18 Streamlit page to HTTP; the current dashboard still uses local service calls. This preserves its working behavior until the authentication-aware integration is finished.

**Available API routes:**

| Method | Path | Existing business service |
|---|---|---|
| GET | `/health`, `/ready` | Process liveness and SQLite readiness |
| GET | `/api/v1/fleet`, `/api/v1/assets` | Step 6 SQL fleet and reservations |
| GET | `/api/v1/availability` | Step 6 verified rental availability |
| POST | `/api/v1/quotes` | Step 10 read-only SQL quote (no reservation created) |
| GET | `/api/v1/rentals/report` | Step 7 utilization, booked values and actuals |
| GET | `/api/v1/maintenance` | Step 8 due dates and work orders |
| GET | `/api/v1/documents`, `/api/v1/index/status`, `/api/v1/search` | Steps 3–4 document catalog/index/retrieval |
| POST | `/api/v1/documents/upload` | Step 18 durable, content-addressed manual import |
| POST | `/api/v1/sessions` | Step 17 SQLite asset-scoped session creation |
| GET | `/api/v1/sessions/{session_id}/history` | Step 17 persisted history |
| PATCH | `/api/v1/sessions/{session_id}/memory` | Step 17 memory toggle |
| POST | `/api/v1/sessions/{session_id}/ask` | Step 17/10 SQL agent with opt-in context memory |
| POST | `/api/v1/sessions/{session_id}/image` | Step 17/15 vision inspection attachment |
| POST | `/api/v1/sessions/{session_id}/audio` | Step 17/16 technician report attachment |

All incoming request bodies are typed with Pydantic and forbid unexpected fields. Date validation reuses the Step 18 logic, and the rental quote reuses Step 10's validated, read-only tool dispatcher. Uploads are limited to 20 MB and permitted extensions. Uploaded document sources are retained in content-addressed local storage; temporary image/audio uploads are removed after processing, including errors. Server responses do not deliberately expose API keys, stack traces or internal provider exceptions. There is no authentication, per-user isolation, rate limiting, request quotas, or production-hardening at this step. Session IDs are not authorization tokens.

**Start the local API** from PowerShell in the project root with `.venv` active:

```powershell
python -m pip install -r requirements.txt
python src/equipops_api.py
```

Open `http://127.0.0.1:8000/docs` to explore the generated OpenAPI interface. Run `Invoke-RestMethod http://127.0.0.1:8000/health` in a second PowerShell window for a zero-cost smoke test. The fleet/database-backed routes require an initialized Step 6 SQLite store (`data/equipops.sqlite3`). Manual search requires a synchronized Step 4 index. AI session questions and media processing make explicit provider calls and may incur costs. Provider keys remain in the **root `.env` file**, never the HTTP body. The API process is started with a loopback-only guard; avoid using a different `uvicorn` command that bypasses that guard.

**Verification:** Step 19 tests use FastAPI's TestClient, real isolated SQLite and document stores, and mocked AI providers. They cover OpenAPI generation, SQL fleet and quotation queries, rental and maintenance reads, document imports, session lifecycle, memory, history, malformed requests, upload validation, 20 MB limits, temporary-file cleanup, and absence of a reservation-creation endpoint. These are local HTTP-level integration tests, not live cloud deployment or Windows Python 3.14 verification. The Step 3 JSON-versus-SQL document-asset-link limitation remains, and document uploads are not falsely marked as linked to SQL fleet assets.

**Step 20: API Authentication, Authorization, and Request Security**

`src/equipops_security.py` is the **secured entry point** for the existing Step 19 FastAPI app. It wraps the same fleet, rental analytics, maintenance, document, and AI-session routes in a pure-ASGI authorization and request-control layer. **Launch this module instead of `src/equipops_api.py` whenever access controls are required.** The original Step 19 module remains a localhost-only development entry point; this step cannot make that older command secure by itself. Similarly, the Step 18 Streamlit interface still calls Python services directly and **does not yet have a login**, and sessions do not have per-person ownership. Do not expose either service publicly.

**Credential setup.** Put three *different*, randomly generated high-entropy role tokens in project-root `.env`, beside the existing OpenAI and Anthropic keys:

```dotenv
EQUIPOPS_VIEWER_TOKEN=replace_with_unique_random_token_at_least_32_characters
EQUIPOPS_OPERATOR_TOKEN=replace_with_another_unique_random_token_at_least_32_characters
EQUIPOPS_ADMIN_TOKEN=replace_with_a_third_unique_random_token_at_least_32_characters
```

Generate each value independently in PowerShell with `python -c "import secrets; print(secrets.token_urlsafe(32))"` and copy the results **only into your local `.env`**, which must remain Git-ignored. These tokens are API credentials, not OpenAI API keys; never commit, log, share or add them to source code. The server reads `.env` using `dotenv_values()` from the project root, independently of stale operating-system environment variables. Missing, weak, reused, or whitespace-padded tokens make startup fail closed. Only SHA-256 token digests are retained in the running `SecuritySettings` object; bearer-token comparison uses `hmac.compare_digest`.

**Run the secured API** from your existing project root:

```powershell
python -m pip install -r requirements.txt
python src/equipops_security.py
```

It binds to `127.0.0.1:8000` by default and refuses wildcard/public binding. The `/health` liveness check is deliberately public, but all data routes, `/ready`, the OpenAPI schema requires an admin bearer token; interactive browser documentation is disabled in this protected entry point because its browser requests cannot safely carry the required token. HTTP access to localhost is only appropriate for trusted local development; secure remote deployment still needs TLS, managed identity/secret storage, and network isolation. A role token is shared by everyone who receives it; roles are not individual identities.

**Test a protected endpoint without displaying the token:**

```powershell
python -c "from dotenv import dotenv_values; import httpx; key=dotenv_values('.env')['EQUIPOPS_VIEWER_TOKEN']; response=httpx.get('http://127.0.0.1:8000/api/v1/assets', headers={'Authorization':'Bearer '+key}); print('HTTP:', response.status_code); print(response.text[:1200])"
```

If you omit the Authorization header you will receive HTTP 401. A viewer can read fleet, rental, maintenance and document summaries and request read-only quotations, but cannot upload documents, open or inspect conversations, or make billable AI calls. Operators additionally manage AI sessions, uploads, memory and questions, but cannot access admin-only docs/schema. Admin tokens permit all currently implemented routes. Unsupported methods and paths are **denied by default** for non-admin roles. The API remains read-only for booking creation; this security layer grants no new equipment mutation endpoints.

**Request controls:** Per-role in-process rolling 60-second rate limits (default 60 requests/minute), request-size enforcement (21 MiB total HTTP request payload, retaining Step 19's stricter 20 MiB file limit), generic access-denial messages, standard defensive response headers, and sanitized error responses. Body limits are enforced before FastAPI parses multipart data, including when Content-Length is omitted. The limit is per running Python process and resets on restart; it is **not** distributed or a production DDoS defense. This prototype uses bearer tokens without user accounts, password recovery, token revocation endpoint, per-user activity logs or session ownership. Client-side prompts and tool allowlists are not a substitute for authorization at the API boundary. Monitoring, request/usage metrics, and incident diagnostics remain assigned to Step 21.

**Tests and verification:** Step 20 tests exercise real Step 19 HTTP routes against isolated Step 6 SQLite data, Step 17 session creation, real Step 3 text uploads, read-only price quotations, per-role access denials, malformed and missing tokens, fail-closed `.env` config, rate limits, pre-parse body caps, security headers, and localhost-only server settings. They do not prove Streamlit is authenticated, authenticate individual people, or validate production network/TLS deployment. This milestone does not change `requirements.txt` package versions: it reuses existing FastAPI, python-dotenv and HTTPX dependencies.

**Step 21: Monitoring, Structured Logging & Operational Diagnostics**

`src/equipops_monitoring.py` is the **secured, monitored API entry point**, wrapping the existing Step 20 authentication and Step 19 FastAPI service. It introduces no independent data store or duplicate fleet business logic. **Run this module instead of either older API entry point** for local operations. The original unsecured Step 19 entry point and the login-free Step 18 Streamlit interface still exist; do not expose either publicly.

**What it monitors:** In-process HTTP counts by bounded route labels and status class, rolling latency samples (mean, p95 of the last 2,000 requests, and latency buckets), uptime since process start, generated request IDs, sanitized JSON event logs, and local database/index diagnostics. The middleware measures requests **including HTTP 401/403 rejections**, without logging Authorization headers, API keys, request bodies, query parameters, session IDs, or arbitrary user URLs. Route labels use a fixed allowlist plus canonical session paths, so unique customer paths do not create unbounded metric labels. Metrics are **not** persistent across restarts and are per worker, not globally aggregated; do not treat them as reliable distributed observability or latency SLO evidence.

**Start the monitored API** from the existing project root, after updating `requirements.txt` and keeping the three Step 20 role tokens in project-root `.env`:

```powershell
python -m pip install -r requirements.txt
python src/equipops_monitoring.py
```

It listens **only on localhost**, normally `127.0.0.1:8000`, and refuses `0.0.0.0`. `/health` is public liveness, while `/ready` remains governed by Step 20 security. Additional **admin-only** routes are `GET /ops/metrics` and `GET /ops/diagnostics`. Viewer and operator tokens are denied access to both. To check them without printing secrets:

```powershell
@'
from dotenv import dotenv_values
import httpx
key = dotenv_values('.env')['EQUIPOPS_ADMIN_TOKEN']
headers = {'Authorization': 'Bearer ' + key}
for endpoint in ('/ops/metrics', '/ops/diagnostics'):
    response = httpx.get('http://127.0.0.1:8000' + endpoint, headers=headers, timeout=10)
    print(endpoint, response.status_code, response.json())
'@ | python -
```

**Diagnostics semantics:** `fleet_database` is `ready` only if the actual Step 6 SQL snapshot can be loaded; otherwise the diagnostics endpoint returns **HTTP 503** and overall `unavailable`. The document store and Step 4 search index are reported separately: a missing or stale index results in `degraded` status (HTTP 200), not a false claim that technical search is operational. Index status is checked locally; no provider API request is made. The output deliberately omits file paths and exception messages.

**Logging:** Each HTTP request generates a server-created `X-Request-ID` and one compact JSON event with timestamp, canonical route, status, and elapsed milliseconds, written to the process log (stderr) by default. Optional bounded rotation under your Git-ignored `data/` directory:

```powershell
python src/equipops_monitoring.py --log-file data/logs/requests.jsonl
```

The file handler rotates at approximately 2 MB, retaining three backups. It never intentionally records request content or credentials. The endpoint's role tokens and existing `.env` rules are unchanged. A generated request ID is for correlation **within a local process**, not distributed tracing. Log files may still reveal broad usage patterns, so protect the filesystem accordingly. `requirements.txt` gains **no new third-party dependency** for Step 21; it reuses existing FastAPI and standard-library logging and synchronization. This module does not implement automatic alerts, retention policy automation, real user audit identity, or managed cloud monitoring. Docker, CI/CD, and cloud deployment remain Steps 22–24.

**Verification:** Step 21 regression tests exercise real Step 6 database records through the secured Step 19 API, enforce admin-only monitoring, assert tokens and payloads do not appear in logs, test bounded aggregation and status/latency computation, validate request IDs, check missing-index and missing-database diagnostics, and verify local-only startup restrictions. Live cloud telemetry, Streamlit authentication, and Windows Python 3.14 have not been verified by these offline tests.

**Step 22: Docker Deployment Architecture**

The repository now includes a **multi-target Dockerfile** and **Compose configuration** that containerize the existing Step 21 **secured/monitored FastAPI** entry point and Step 18 Streamlit dashboard. They use the same business modules and a shared local `data/` mount. There is no second fleet database or replacement AI application.

**Files:** `Dockerfile`, `compose.yaml`, `.dockerignore`, `.gitignore`, `src/equipops_container.py`, and `tests/test_equipops_container.py`. Python dependencies remain in the **cumulative root `requirements.txt`** (none added for Step 22). Docker Desktop with Compose is an external prerequisite, not a Python package. The Docker image uses **Python 3.13**, whereas the developer's local Windows Python is 3.14; test both independently before release.

**Security boundary:** Containers use a non-root account, drop Linux capabilities, disallow privilege escalation, use a read-only root filesystem and a bounded temporary filesystem. `.env` is **never copied into the image** and is mounted **read-only at runtime** from the root project `.env` file. Persistent SQLite, document index, source manuals, inspection data, and session files are under the shared host `data/` folder. `.dockerignore` excludes credentials, state, manual files, Git history, virtual environments, and test artifacts. `.gitignore` excludes credentials and state but **does not exclude deployment files**. Both published ports are explicitly restricted to **host loopback** (`127.0.0.1:8000` for API, `127.0.0.1:8501` for UI); the API container itself listens on its internal interface so that host mapping works. This container entry point invokes the exact Step 21 app factory and retains Step 20 bearer auth and Step 21 metrics. The dashboard continues to call local Python services directly without login and **must not be exposed to the public internet**. Port mapping and local opaque tokens are not a substitute for cloud TLS or user authentication.

**Local Windows PowerShell workflow:** Use the existing project root, with `.env` containing valid and distinct Step 20 role tokens plus any model-provider keys you intend to use. If using a real fleet, leave the existing `data/equipops.sqlite3` and `data/documents` in place. Otherwise initialize an explicit *synthetic demo* using Step 6's CLI. Never substitute or overwrite a real database silently.

```powershell
python -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data | Out-Null
python src/equipops_container.py preflight --skip-docker --require-credentials
# Initialize a new demo fleet ONLY if data/equipops.sqlite3 does not exist:
# python src/equipops_database.py init --demo
python src/equipops_container.py preflight --require-credentials --require-database
docker compose config
docker compose build
docker compose up -d
python src/equipops_container.py smoke --require-credentials --require-database
docker compose ps
```

Open **http://127.0.0.1:8501** for the local Streamlit UI and use **http://127.0.0.1:8000/health** for API liveness. Protected API operations require Step 20 bearer credentials read from `.env`. The `/ops/diagnostics` endpoint requires an **admin** token, which must never be printed. For detailed service logs, use `docker compose logs --tail 100 api` or `docker compose logs --tail 100 dashboard`; use `docker compose down` to stop services **without deleting the bind-mounted data**. Do not run `docker compose down -v` expecting it to back up the database. The containers share the same SQLite files and run a **single API worker**. Treat that as a local development architecture; distributed database, user authentication, TLS, automated backups, managed secrets, cloud network policies, and deployment authorization remain Step 24 work.

**Validation and limitations:** The offline tests check packaging files, explicit local-only bindings, omission of secrets, non-root execution, read-only credentials and persistent mounts, CLI reporting, and simulated health probes. `preflight` verifies project contracts and optionally runs `docker compose config --quiet`; `smoke` probes the running services at fixed loopback addresses. This is **not equivalent to successfully building or launching a Docker image**. Docker Engine/Compose and container execution were not available for independent verification in the artifact environment. The host's actual Docker and package versions determine whether a real image build succeeds. Step 23 adds CI checks and image builds, and Step 24 handles cloud rollout and end-to-end deployment acceptance.

**Step 23: Continuous Integration & Automated Image Delivery**

Step 23 adds `.github/workflows/ci-cd.yml`, `src/equipops_ci.py`, and `tests/test_equipops_ci.py`. It builds on the **actual Step 22 Dockerfile `api` and `dashboard` targets** and the existing monitored FastAPI and Streamlit apps. No separate business services are introduced.

**Automated quality gates.** Pull requests and pushes to `main` run the entire offline `unittest` suite on Linux Python 3.13 and Windows Python 3.14, check the packaging/secret-exclusion contract, audit dependencies via `pip-audit`, validate the Docker Compose model, and build both Docker targets. The Python tests and package/image builds are separate gates. Framework-dependent skips are not passes; if a required package is installed, those tests should execute. No model provider keys are supplied to CI, so these checks do not make paid OpenAI or Anthropic calls.

**Security and secrets.** The preflight rejects a missing `.dockerignore` or `.gitignore`, checks that `.env`, `data/` and `.venv/` are excluded, and uses `git ls-files` to reject these paths if they are already tracked. Docker image checks ensure that `/app/.env` has not been baked into either image. Developer API keys and production access tokens stay in the untracked local `.env` and are not needed by CI. GitHub's ephemeral `GITHUB_TOKEN` is used **only by the publishing job** for GHCR. A successful dependency-audit is not a guarantee of zero vulnerabilities.

**Release pipeline.** Only a pushed Git tag matching `v*.*.*` triggers image publication, and only after every test, vulnerability audit and Docker build job succeeds. The workflow publishes separate version-tagged containers to `ghcr.io/nahid320/equipops-ai-api:<version>` and `ghcr.io/nahid320/equipops-ai-dashboard:<version>` using GitHub Container Registry. It does **not** run a cloud deployment, expose unauthenticated Streamlit, or publish `.env` or SQLite data. Cloud deployment, protected ingress, and full end-to-end acceptance remain explicitly assigned to **Step 24**.

From a PowerShell terminal in the project root, check the deployment contract before committing:

```powershell
python src/equipops_ci.py check
```

After committing and pushing `.github/workflows/ci-cd.yml`, inspect the repository's **Actions** tab and confirm that all required jobs succeeded. Do not create a release tag while checks fail. To initiate a versioned image release **after the pipeline passes**, create and push an annotated semantic version tag using your existing Git workflow (for example `v1.0.0`, if this is the chosen release version). Image publication does not mean cloud deployment or end-to-end success.

**Local verification limits.** The Step 23 Python tests validate the preflight and release-image contract without Docker or network calls. Only GitHub Actions can verify the hosted workflow, vulnerability-audit results, image build/push permissions, and actual GHCR publication. A future successful workflow run provides those results, not this README alone. Dependency requirements are carried forward unchanged: GitHub Actions and Docker are CI infrastructure rather than new runtime Python imports.

**Step 24: Single-Host Cloud Deployment & End-to-End Acceptance**

Step 24 provides a **cloud deployment runbook and acceptance gate** for the actual Step 22 Docker services and Step 23 versioned GHCR images. It does **not** silently claim that a public cloud VM, DNS, certificates, image registry access, or live end-to-end production operation has already been provisioned. These require the owner's cloud account, domain names, and verified service credentials. The architecture targets **one Ubuntu Linux virtual machine** with Docker Engine/Compose, persistent disk for `data/`, and Caddy HTTPS ingress. Multiple API replicas must **not** concurrently write the same SQLite files; this architecture does not implement high availability.

**Deployment additions:** `compose.cloud.yaml` (release-image override and Caddy HTTPS gateway), `src/equipops_deploy.py` (gateway configuration, strict preflight, SQLite backup, remote smoke checks), `tests/test_equipops_deploy.py` (offline security and deployment regression tests), and updated `.gitignore` / `.dockerignore` protecting `.env`, runtime data, and `.caddy/`. The root `requirements.txt` remains cumulative and gains **no Python package** for Step 24. The root README remains the single source of operating instructions. **Do not commit** the generated `.caddy/Caddyfile`; it contains the password **hash**, which should also be treated as sensitive. The runtime file is generated only on the deployment server.

### Cloud deployment prerequisites

1. Confirm Step 23's **Linux and Windows tests, dependency audit, Docker build, and version-tagged GHCR image publication succeeded** in GitHub Actions. A green local unit suite does **not** establish these hosted outcomes.
2. Provision one up-to-date Ubuntu VM/VPS with durable storage, Docker Engine and Compose. Obtain a domain you control; point two DNS A records (e.g., `app.example.com` and `api.example.com`) at the VM public IPv4 address. Open inbound TCP **80/443** in the cloud firewall and restrict SSH (TCP 22) to your trusted administration IP. Do **not** publicly expose TCP **8000** or **8501**. Caddy needs reachable DNS and ports 80/443 to issue and renew HTTPS certificates. See official Caddy docs: https://caddyserver.com/docs/automatic-https .
3. On the VM, clone the same `equipops-ai` repository and check out the approved tagged release. Transfer your private `.env` and existing `data/` to the VM via an **encrypted SSH transfer**, never via Git or a public web upload. Keep `.env` readable only by the service administrator. Store a verified **off-host encrypted backup** before transferring or upgrading the data; SQLite file backup alone does not preserve documents, media or any other database files. Add `EQUIPOPS_IMAGE_TAG=v1.0.0` (or your actual published version tag) to the VM project-root `.env`; it must match the images in GHCR. Keep existing `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, and Step 20 viewer/operator/admin tokens in that same private file. Do not copy `.env` into the image.
4. Generate a separate strong dashboard password. On the **Ubuntu VM**, run `docker run --rm -it caddy:2.10-alpine caddy hash-password --algorithm bcrypt` and enter the password when prompted, without passing it as a shell argument. Caddy outputs a bcrypt hash. Paste it into a temporary shell variable without adding it to shell history:

```bash
read -r -s -p "Paste Caddy bcrypt hash: " BCRYPT_HASH; echo
python3 src/equipops_deploy.py configure --app-domain app.example.com --api-domain api.example.com --user operator --bcrypt-hash "$BCRYPT_HASH"
unset BCRYPT_HASH
```

Use your **actual DNS hostnames**, not the `example.com` placeholders. The `configure` command creates `.caddy/Caddyfile`, an ignored private Caddy config. It protects **all** Streamlit paths with HTTPS + Basic Auth while leaving FastAPI under Step 20 bearer authorization. This single shared-password gateway is appropriate only for a controlled prototype, **not enterprise-grade multi-user identity or MFA**.

### Validate, deploy, and operate

After populating the private `.env`, `data/`, and `.caddy/Caddyfile` on the VM:

```bash
python3 src/equipops_deploy.py preflight --tag v1.0.0
docker compose -f compose.yaml -f compose.cloud.yaml config --quiet
docker login ghcr.io -u Nahid320
docker compose -f compose.yaml -f compose.cloud.yaml pull api dashboard gateway
docker compose -f compose.yaml -f compose.cloud.yaml up -d --no-build
docker compose -f compose.yaml -f compose.cloud.yaml ps
```

For private GHCR packages, supply an appropriate **read:packages** credential at the interactive Docker login prompt; do not paste access tokens into shell commands or checked-in configuration. The image tag comes from `.env`. The `--no-build` flag is deliberate: this step deploys **images produced by Step 23** rather than compiling arbitrary code on the server. The Compose base retains loopback-only host ports 8000 and 8501; Caddy is the **only publicly reachable** ingress. Do not use `docker compose up -d` alone for cloud deployment because that omits the cloud overlay. Read service logs with `docker compose -f compose.yaml -f compose.cloud.yaml logs --tail 100 gateway api dashboard` and check HTTPS issuance without revealing credentials in logs.

Verify that HTTPS is valid, the dashboard requires authentication, the provided dashboard password works, the API `/health` responds, and an unauthenticated API business route returns HTTP 401:

```bash
python3 src/equipops_deploy.py smoke --app-domain app.example.com --api-domain api.example.com --username operator
```

This command prompts for the dashboard password **without echoing it** and never logs credentials. Before calling cloud deployment successful, also verify: authorized API requests with a viewer token, equipment inventory and rental analytics against expected SQLite data, document citation quality using a real manual, a simulated multimedia inspection and audio report, persistence after container restart, uptime/metrics admin routes, and a tested off-host backup and restore. These require your own real deployed environment and credentials. **Do not claim Step 24 production deployment complete until these acceptance criteria are actually observed.**

For a consistent SQLite file backup when databases are on the VM:

```bash
python3 src/equipops_deploy.py backup-db --source data/equipops.sqlite3 --out data/backups/equipops-2026-12-09.sqlite3
```

Choose a new, actual dated filename for each run. This backs up only that SQLite database with the SQLite backup API, explicitly closes its connections (important for Windows tests), checks integrity, and refuses to overwrite a prior backup. **A disaster-recovery backup must additionally cover other SQLite files, document/media files, and encrypted off-host retention; do not treat this command alone as full disaster recovery.** For a consistent full `data/` snapshot, pause application writes, take a protected host backup, restore it to an isolated location, and test the restore.

**Security and operational limits:** This is a protected single-server prototype, not a horizontally scalable SaaS service. Streamlit still executes local business services directly; Caddy's HTTPS/Basic Auth is the front-door protection, not a Streamlit authorization system. The API continues enforcing Step 20 bearer-token roles. Restrict the server's administrative SSH access; keep images patched and use dependency audit/release gates. TLS will not work until DNS and the VM firewall are correct. Migration from SQLite to a networked transactional database, MFA/OIDC, per-user access controls, distributed state, and automated high-availability/backup scheduling are **not implemented**, and should not be misrepresented as complete.

**Verification boundaries:** Offline unit tests can validate image tags, Caddy configuration generation, HTTPS refusal checks, SQLite online backup integrity, and the compose gateway contract. They cannot prove Docker build, hosted GitHub Actions results, DNS ownership, HTTPS issuance, remote API availability, actual model inference, or a full cloud deployment. The deployment status is **unverified** until the user's remote tests pass.

## Automated tests

Run the entire repository test suite from the project root:

```powershell
python -m unittest discover -s tests -v
```

Tests use isolated temporary data stores and mocked API responses. They do not require an API key, live OpenAI API connection, or network access. Step 2 tests exercise real Step 1 business functions and tool safety. Step 3 tests cover PDF, DOCX, and TXT extraction, source locators, deduplication, revision tracking, equipment links, malformed inputs, and persistence. Step 4 tests exercise real Step 3 ingestion through SQLite FTS5, PDF page references, DOCX table references, semantic and hybrid rankings with deterministic mock embeddings, incremental sync, stale-index checks, provider failures, and `.env` loading. Step 5 tests verify complete ingest-to-retrieval-to-answer integration, quotation/citation checks, abstentions, stale-index rejection, failure handling, bounded context, and structured outputs. Step 6 tests cover non-destructive JSON migration, concurrent booking conflicts, SQL constraints, transaction rollback, schema upgrades, fleet summaries, and database CLI operations. Step 7 tests cover SQL-backed reporting, validation and rejection of wrong asset links and dates, exact money handling, unknown financial fields, completed-rental financial cohorts, atomic multi-row imports, unchanged imports, explicit replacements, template generation, and CLI behavior. Step 8 tests cover policy deadlines, meter readings, work-order state transitions and rollback, booking conflicts, SQL status locks, service updates, audit events, downtime/unknown costs, SQL analytics coexistence, and the maintenance CLI. Step 9 tests exercise benchmark validation, real Step 3/4 ingest-index-search integration, RAG citation-pair checks using mocked responses, SQL rental-report benchmark cases, regression thresholds, atomic report writes, and complete offline CLI runs. Step 10 tests cover strict tool schemas and unknown-tool refusal, live SQL fleet and price calculations, maintenance and analytics integrations, citation preservation via the real RAG interface, model-message replay, usage accounting, tool-call limits, failure handling, and project-root `.env` initialization. Step 11 tests cover input and date validation, approval routing, read-only SQL gathering, Step 10 delegation, provenance and citation verification, result inspection, thread resume rules, and SQLite checkpoint integration when LangGraph is installed. Step 12 tests cover the real SQL-backed MCP adapter, strict tool allowlist, unsafe and malformed argument rejection, response normalization, tool-output bounds, client discovery and selection, and an actual in-process MCP protocol interaction when the SDK is installed. Step 13 tests cover OpenAI delegation, Claude tool messages over real SQLite services, validated calls, budget controls, citation forwarding, source-of-truth configuration, provider selection, and separated comparison results. Step 15 tests cover real SQLite-linked inspection records, EXIF-stripped image conversion, structured model observations, human review, synthetic demo creation, and mocked API responses. Step 16 tests cover real SQL audio-report foreign keys, WAV validation, model transcription and structured extraction adapters, quote-grounding checks, clean rollback on failure, human review, and Windows-safe SQLite connection cleanup. Step 17 tests cover real Step 6 session records, opt-in bounded memory, linked Step 15/16 source summaries, asset isolation, Windows-safe SQLite cleanup, and simulated model failures. Step 18 tests cover a real Step 6 SQL fleet, Step 7/8 integration, stable source uploads for Step 3, mocked Streamlit rendering, file-size/type validation, and temporary-media cleanup. Step 19 tests exercise local HTTP APIs against the real SQL and document modules, including uploaded media cleanup, readiness failures, typed input rejection, quote read-only behavior, session history and memory, and injected agent failures. Step 20 tests cover actual API authentication and role enforcement on these services, token configuration, API permission separation, body-size and rate limits, security headers, and startup binding restrictions. Step 21 tests cover secured request metrics, route cardinality bounds, log redaction, generated request IDs, actual SQLite-backed diagnostics, readiness failures, and localhost-only API startup. Step 24 tests validate protected cloud ingress, backup integrity and HTTPS acceptance boundaries. Step 22 tests validate image exclusions, secret mounts, loopback publication, container hardening, mocked Docker checks, and localhost-only service probes. Step 14 tests cover SDK-to-service schema reuse, tool limits and error isolation, correct SQL dispatch, unsupported calls, provenance, configuration, and an offline SDK-runner adapter. Offline tests do not need API credentials. LangGraph, MCP, Anthropic and OpenAI Agents SDK checks are skipped when their dependencies are unavailable; skipped tests are not verified passes. Install project dependencies from `requirements.txt` before running it.

