# Knowledge Builder

## Description

This project is an automated ETL pipeline: knowledge is extracted from documents OCR‑ed by Paperless‑ngx using an
OpenAI‑compatible LLM (such as LM Studio running on the Docker host), then loaded into a Neo4j graph via the official Neo4j Memory MCP server. The loading is performed by a
LangChain ReAct Agent; tool calls are delegated to the LLM itself. Optionally, the raw text can also be exported to an
Obsidian vault. The importer includes a scheduler for periodic execution, graceful shutdown with no overlapping runs, 
and verbose logging using loguru.

## ✨ Components

* Paperless‑ngx – OCR and storage for screenshots/documents
* paperless‑token (automated) – builds a tiny image from Paperless and automatically creates/gets the DRF API token, 
  saving it to a shared file
* OpenAI‑compatible LLM (LM Studio) – local OpenAI‑compatible API running on the Docker host (default: `http://host.docker.internal:1234/v1`)
* **Importer (Modular Architecture)** – A refactored, maintainable Python application with clean separation of concerns:
    - **Configuration Layer** – Centralized environment variable management
    - **Data Models** – Pydantic models for type safety and validation
    - **Utility Modules** – Text processing, JSON parsing, tool call handling
    - **Connectors** – Clean interfaces to Paperless API and Neo4j Memory MCP
    - **Processing Engine** – Document pipeline, AI agent orchestration, state management
    - **Services** – Bootstrap coordination and scheduled execution
* Neo4j – graph database + web UI (Browser)
* Memory MCP server – `mcp-neo4j-memory` invoked via STDIO by the importer (no separate service required)
* Scheduler – Executes the importer periodically (default: every 5 minutes), prevents overlapping runs
* Loguru Logging – Thread‑safe, rotating logs for better diagnostics (10 MB rotation)

## 📂 Directory Structure

```
neo4j-stack/
  docker-compose.yml      # Neo4j separate Compose
paperless/                # Paperless-ngx data & media
  data/
  media/
importer/
  src/                    # Modular Python application structure
    config.py             # Centralized configuration management
    models.py             # Data structures and Pydantic models
    main.py               # Application entry point
    utils/                # Utility modules
      __init__.py
      text_utils.py       # Text processing utilities
      json_utils.py       # High-performance JSON parsing and extraction (orjson)
      tool_call_extractor.py  # Tool call extraction from LLM responses
      tool_call_normalizer.py # Tool call parameter normalization
    connectors/           # External service integrations
      __init__.py
      neo4j_connector.py  # Neo4j Memory MCP client management
      paperless_connector.py  # Paperless API integration
    processing/           # Core business logic
      __init__.py
      document_processor.py    # Main ETL pipeline orchestration
      agent_orchestrator.py    # AI agent processing with Neo4j
      state_manager.py         # Processing state and idempotency
    services/             # Supporting services
      __init__.py
      bootstrap.py        # Service availability and bootstrapping
      scheduler.py        # Scheduled execution coordination
  Dockerfile
paperless-token/
  Dockerfile              # minimal image derived from Paperless to create/get token
  entrypoint.sh           # waits for DB; runs manage.py drf_create_token; fallback script
bootstrap/
  get_token.py            # Django fallback (create/get DRF token)
  paperless_token.txt     # shared file: token written here
data/
  state.json, importer.log, importer.lock, importer_status.json, obsidian/
scripts/
  generate_module_map.py
  monolith_guard.py
  new_adr.py
inbox/                    # mounted into Paperless consume directory
docker-compose.yml        # Paperless, paperless-token, Importer
```

## ✅ Prerequisites

* Docker + Docker Compose
* Free ports: 7474 (Neo4j UI), 7687 (Neo4j Bolt), 8900 (Paperless UI), 1234 (LM Studio / OpenAI‑compatible server on Docker host)
* LM Studio (or another OpenAI‑compatible LLM server) running on the Docker host on port `1234` with a model loaded and local server enabled (accessible via `host.docker.internal:1234`)
* Linux host mapping: Compose includes `extra_hosts: host.docker.internal:host-gateway`

## 🚀 Quickstart

1) Start Neo4j (separate compose)

```bash
# from project root
docker compose --env-file ./.env -f neo4j-stack/docker-compose.yml up -d
```

> Note: If you run `docker compose -f neo4j-stack/docker-compose.yml up -d` without `--env-file ./.env` (or from an IDE/Docker Desktop), create `neo4j-stack/.env` with `NEO4J_USERNAME` and `NEO4J_PASSWORD`.

Neo4j UI: http://localhost:7474  
Login: user= `NEO4J_USERNAME` , pass= `NEO4J_PASSWORD`

2) Start LM Studio (or any OpenAI‑compatible server) on the Docker host on port `1234` (with network/local-server access enabled), then start the KB stack (Paperless, token bootstrap, Importer)

```bash
docker compose up -d --build
```

3) Token bootstrap (automated)

The `paperless-token-init` job:
* waits for the Paperless DB file, 
* runs `python3 manage.py drf_create_token $PAPERLESS_ADMIN_USER`, 
* robustly extracts the token (fallback to Django helper if needed), 
* writes it to `./bootstrap/paperless_token.txt`.

Check logs and the file:

```bash
docker compose logs -f paperless-token-init
cat ./bootstrap/paperless_token.txt
```

The importer reads this file automatically.

If the file contains `PENDING` , wait for migrations to finish and restart the token job:

```bash
docker compose restart paperless-token-init
```

## 🔧 Configuration (key envs)

* Root `.env` (shared)

```
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=<SET_IT>
PAPERLESS_INBOX=./inbox
PAPERLESS_ADMIN_PASSWORD=<SET_IT>
PAPERLESS_SECRET_KEY=<SET_IT>   # generate via: python -c "import secrets; print(secrets.token_urlsafe(64))"
```

* Paperless (ensure admin creds align with your first run)

```
PAPERLESS_ADMIN_USER=admin
PAPERLESS_ADMIN_PASSWORD=<FROM_.env>
PAPERLESS_REDIS=redis://redis:6379
```

* Importer → Paperless & token file

```
PAPERLESS_URL=http://paperless:8000
PAPERLESS_TOKEN_FILE=/bootstrap/paperless_token.txt
```

* Neo4j (importer connection)

```
NEO4J_URL=bolt://host.docker.internal:7687
# Compatibility also supported by importer: NEO4J_URI, NEO4J_USER, NEO4J_PASS
```

* OpenAI‑Compatible LLM (LM Studio)

```
LLM_BASE_URL=http://host.docker.internal:1234/v1
LLM_MODEL=local-model        # Set to the loaded model ID in LM Studio if required
LLM_API_KEY=lm-studio          # Placeholder or bearer token if server auth is enabled
LLM_TEMPERATURE=0.1
# OpenAI compatibility fallbacks also supported: OPENAI_BASE_URL, OPENAI_MODEL, OPENAI_API_KEY
```

* Importer runtime

```
MEMORY_MCP_CMD=/app/.venv/bin/mcp-neo4j-memory
STATE_PATH=/data/state.json
LOCK_PATH=/data/importer.lock
STATUS_PATH=/data/importer_status.json
VAULT_DIR=/data/obsidian
SCHEDULE_TIME=5              # cooldown minutes after a run finishes
LOCK_STALE_SECONDS=900       # reclaim lock if heartbeat is older than this
CHUNK_DELAY_SECONDS=1.0      # pause between chunks to avoid backend saturation
MAX_DOCS_PER_RUN=0           # 0 = unlimited; >0 caps documents per cycle
FAILURE_BACKOFF_MAX_SECONDS=1800
CHUNK_SIZE=5000
LOG_FILE=/data/importer.log
FORCE_REPROCESS=0            # set to 1 only for an initial full run/test
OBSIDIAN_EXPORT=0            # set to 1 to export chunk markdown files to VAULT_DIR
# Optional verbose logging controls (defaults shown in code)
LOG_CHUNK_FULL=0
LOG_CHUNK_PREVIEW_MAX=2000
LOG_TOOL_PREVIEW_MAX=1500
LOG_LLM_OUTPUT_MAX=4000
```

Notes:

* In the provided `docker-compose.yml`,  `FORCE_REPROCESS` is set to `1` to exercise the pipeline on first startup; 
  change it to `0` for incremental runs.
* The Memory MCP server (`mcp-neo4j-memory`) is launched by the importer via STDIO; no separate service is required.

## 📊 Program Operation

The Knowledge Builder follows a clear ETL (Extract, Transform, Load) pipeline with scheduled execution and graceful
shutdown. The diagram below shows startup, document processing, and shutdown, including idempotency checks and
chunk‑level processing.

```mermaid
flowchart TD
    A[Start Importer] --> B[Bootstrap Services]
    B --> C{Check Services}
    C -->|Paperless| D[Wait for HTTP Service]
    C -->|Neo4j| E[Wait for Neo4j Connection]
    C -->|LLM API| F[Wait for LLM API /v1/models]
    D --> G[Get Paperless Token]
    E --> G
    F --> G
    G --> H[Initialize Scheduler]
    H --> I[Run First Import]
    I --> J[Start Periodic Scheduler]
    J --> K[Schedule Check Every 5 Minutes]
    K --> L{Time to Run?}
    L -->|No| K
    L -->|Yes| M{Previous Run Active?}
    M -->|Yes| N[Skip - Log Warning]
    N --> K
    M -->|No| O[Acquire Run Lock]
    O --> P[Fetch Documents from Paperless]
    P --> Q{For Each Document}
    Q --> R[Prepare Document Work]
    R --> S{Should Process?}
    S -->|Skip - ID ≤ last_id| T[Next Document]
    S -->|Skip - No text| U[Update State]
    S -->|Skip - Hash unchanged| U
    S -->|Process| V[Extract & Chunk Text]
    V --> W{For Each Chunk}
    W --> X[Initialize MCP Client]
    X --> Y[Create LangChain Tools]
    Y --> Z[Initialize OpenAI-Compatible LLM]
    Z --> AA[Create ReAct Agent]
    AA --> BB[Generate Prompt]
    BB --> CC[Agent Processes Chunk]
    CC --> DD{Agent Actions}
    DD -->|Search| EE[search_memories/find_by_name]
    DD -->|Create| FF[create_entities]
    DD -->|Relate| GG[create_relations]
    DD -->|Observe| HH[add_observations]
    DD -->|Delete| II[delete_*]
    EE --> JJ[MCP Tool Call to Neo4j]
    FF --> JJ
    GG --> JJ
    HH --> JJ
    II --> JJ
    JJ --> KK{More Actions?}
    KK -->|Yes| DD
    KK -->|No| LL[Close MCP Client]
    LL --> MM{Obsidian Export Enabled?}
    MM -->|Yes| NN[Write Markdown File]
    MM -->|No| OO[Next Chunk]
    NN --> OO
    OO --> PP{More Chunks?}
    PP -->|Yes| W
    PP -->|No| QQ[Finalize Document]
    QQ --> RR[Update State & Hash]
    RR --> T
    T --> SS{More Documents?}
    SS -->|Yes| Q
    SS -->|No| TT[Release Run Lock]
    U --> T
    TT --> UU[Log Completion]
    UU --> K
    VV[Signal Handler] -->|SIGINT/SIGTERM| WW[Set Stop Event]
    WW --> XX[Graceful Shutdown]
    XX --> YY[Finish Current Run]
    YY --> ZZ[Exit]
```

### Key Operational Features

* Service Bootstrap: waits for Paperless, Neo4j, and the OpenAI‑compatible LLM API (`/v1/models`) to be available
* Token Management: automated by `paperless-token-init` (token at `bootstrap/paperless_token.txt`)
* Scheduled Execution: runs every 5 minutes (configurable) with overlap prevention
* Document Processing: state tracking avoids reprocessing unchanged documents
* Chunk Processing: splits large documents into manageable chunks (default 5000 chars)
* Agent‑Driven: LangChain ReAct agent makes autonomous decisions about Neo4j operations
* Evidence Linking: every touched/created entity is linked to a per‑chunk Evidence node
* Graceful Shutdown: responds to signals and finishes current work before exiting
* Thread Safety: uses locks to prevent concurrent runs and thread‑safe logging
* Error Resilience: continues processing even if individual documents fail

## 🏗️ Architecture Benefits

The importer has been refactored from a monolithic script into a well-structured, modular application:

### **Separation of Concerns**

* **Configuration**: All environment variables centralized in `config.py`
* **Data Models**: Type-safe Pydantic models in `models.py`
* **Utilities**: Reusable text, JSON, and tool processing functions
* **Connectors**: Clean abstractions for external service integration
* **Processing**: Core business logic separated by responsibility
* **Services**: Supporting functionality like bootstrapping and scheduling

### **Maintainability & Testing**

* **Smaller Modules**: Each file has a single, well-defined responsibility
* **Reduced Coupling**: Dependencies are explicit through imports
* **Enhanced Testability**: Individual components can be tested in isolation
* **Easier Extension**: New features can be added without modifying existing modules

### **Agent Orchestrator (Staged Pipeline)**

The AI ingestion core ( `processing/agent_orchestrator.py` ) now uses a **5-stage resilient pipeline**:

1. Primary agent run (ReAct) with timeout
2. Execute parsed AI tool calls
3. Heuristic augmentation (derive entities/relations from raw text if AI sparse)
4. Forced minimal write (guarantee Evidence + at least one semantic node)
5. Finalize & summarize

Every chunk produces a deterministic Evidence node, with progressive enrichment ensuring graceful degradation under weak LLM output. Central helpers keep logic DRY, and public thin wrappers enable fine-grained unit tests. See `docs/agent_orchestrator.md` for the full design notes and extension guidelines.

### **Code Organization**

* **Logical Grouping**: Related functionality is packaged together
* **Clear Dependencies**: Import relationships are explicit and hierarchical
* **Consistent Structure**: Follows Python packaging best practices

## 🗺️ Module Map

This table summarizes the core Python modules and their responsibilities for quick orientation. See `docs/agent_orchestrator.md` for deeper details on the staged ingestion pipeline.

<!-- MODULE_MAP_START -->
| Area | Path / Module | Responsibility |
|------|---------------|----------------|
| Entry | `importer/src/main.py` | Main module |
| Configuration | `importer/src/config.py` | Config module |
| Data Models | `importer/src/models.py` | Models module |
| Connectors | `importer/src/connectors/__init__.py` | Connector modules for external service integrations. |
| Connectors | `importer/src/connectors/neo4j_connector.py` | Neo4j connector module |
| Connectors | `importer/src/connectors/paperless_connector.py` | Paperless connector module |
| Processing | `importer/src/processing/__init__.py` | Processing modules for document processing, agent orchestration, and state management. |
| Processing | `importer/src/processing/agent_execution.py` | Execution and message-processing helpers for AgentOrchestrator. |
| Processing | `importer/src/processing/agent_orchestrator.py` | Agent orchestrator module |
| Processing | `importer/src/processing/agent_prompts.py` | Prompt templates for the agent orchestrator. |
| Processing | `importer/src/processing/document_processor.py` | Document processor module |
| Processing | `importer/src/processing/fallback_strategies.py` | Fallback and heuristic strategies extracted from agent_orchestrator. |
| Processing | `importer/src/processing/state_manager.py` | State manager module |
| Services | `importer/src/services/__init__.py` | Services modules for bootstrap and scheduling coordination. |
| Services | `importer/src/services/bootstrap.py` | Bootstrap module |
| Services | `importer/src/services/run_guard.py` | Cross-process run locking and live status tracking for anti-overload protection. |
| Services | `importer/src/services/scheduler.py` | Scheduler module |
| Utilities | `importer/src/__init__.py` | Primary source package for the knowledge-builder importer. |
| Utilities | `importer/src/utils/__init__.py` | Utility modules for text processing and tool handling. |
| Utilities | `importer/src/utils/json_utils.py` | High-performance JSON and text extraction utilities using orjson. |
| Utilities | `importer/src/utils/text_utils.py` | Text utils module |
| Utilities | `importer/src/utils/tool_call_extractor.py` | Tool call extractor module |
| Utilities | `importer/src/utils/tool_call_normalizer.py` | Tool call normalizer module |
<!-- MODULE_MAP_END -->

Design Principles applied:
* Single Responsibility: Each module focuses on one concern.
* Open/Closed: New stages or heuristics extend via new modules or small helpers without modifying stable cores.
* Low Coupling: Cross-module interaction goes through clear method contracts.
* Testability: Fine-grained modules enable targeted unit/runtime tests.

To regenerate this table automatically after adding/removing modules:

```bash
uv run python scripts/generate_module_map.py --write
```

## �🔍 Testing & Dev Aids

* Tail importer logs:

```bash
docker compose logs -f importer
```

## 🧯 Troubleshooting

* `paperless_token.txt` shows PENDING

```bash
docker compose restart paperless-token-init
```

* No token logs: check the token service logs

```bash
docker compose logs -f paperless-token-init
```

* LLM API unreachable (`http://host.docker.internal:1234/v1/models`): ensure LM Studio's local server is running on port `1234`, listening on all interfaces (`0.0.0.0`) or accessible to Docker, and has a model loaded

* Neo4j not available: ensure `neo4j-stack` is running and `NEO4J_*` creds are correct

* Neo4j fails to start with `Invalid value for NEO4J_AUTH: '/'`: `NEO4J_USERNAME` / `NEO4J_PASSWORD` were not loaded; pass `--env-file ./.env` from the repo root or set them in `neo4j-stack/.env`

* Importer reprocesses endlessly: set `FORCE_REPROCESS=0` (it’s `1` in the sample compose for first‑run)

## � Documentation Site

Developer docs (architecture, orchestrator design, scheduler, ADRs) are published via MkDocs Material.

Local preview:

```bash
uv sync --dev
uv run mkdocs serve
```

GitHub Pages deployment runs on pushes to `master` touching docs or config ( `.github/workflows/docs.yml` ). The generated site includes:
* Orchestrator staged pipeline design & fallback diagrams
* Scheduler sequence diagram
* ADR 0001 detailing the refactor rationale

## 🟩 VS Code Coverage Gutters

Coverage is generated automatically when running tests via `pytest` (configured in `pyproject.toml` ). Outputs:

* `coverage.xml` (Cobertura XML)
* `coverage.lcov` (LCOV format)

These are compatible with the VS Code Coverage Gutters extension. After installing that extension:

1. Run tests (they already produce coverage):
  

```bash
  uv run pytest
  ```

2. In VS Code, trigger Coverage Gutters: "Coverage Gutters: Display Coverage".
3. If needed, point the extension settings to `coverage.lcov` or `coverage.xml`.

To force regeneration only, you can also run:

```bash
uv run pytest -q
```

Configuration details:
* Addopts in `[tool.pytest.ini_options]` include `--cov-report=xml:coverage.xml --cov-report=lcov:coverage.lcov`.
* `.coveragerc` enables branch coverage and omits tests / cache directories.

Adjust thresholds or omit patterns via `.coveragerc` if coverage gating is added later.

Add new ADRs under `docs/adr/` (increment number) and link them in `mkdocs.yml` .

## �📜 License

MIT
