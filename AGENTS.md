# Knowledge Builder — Project Guide

## Overview
Knowledge Builder is a scheduled, automated ETL pipeline that reads OCR-ed documents from **Paperless-ngx**, extracts entities/observations/relations using an **OpenAI-compatible LLM** (LM Studio on the Docker host at port `1234`), and writes them into a **Neo4j** knowledge graph via the official **`mcp-neo4j-memory`** STDIO MCP server (with optional Obsidian Markdown chunk export).

## Docker Topology & Environment Quirks
- **Neo4j Stack (`neo4j-stack/docker-compose.yml`)**: Runs `neo4j:5-community` on ports `7474` (HTTP) and `7687` (Bolt).
  - `NEO4J_AUTH` uses required Compose interpolation (`${NEO4J_USERNAME:?...}/${NEO4J_PASSWORD:?...}`). Start from the repo root with `--env-file ./.env` or maintain a gitignored `neo4j-stack/.env` with `NEO4J_USERNAME` / `NEO4J_PASSWORD`.
  - **Never** attach the root `.env` via `env_file:` on the `neo4j` service: Neo4j maps every `NEO4J_*` container env var into `neo4j.conf`, causing invalid config errors.
- **Main Stack (`docker-compose.yml`)**:
  - `paperless`: Pinned to `3.6.0` via `PAPERLESS_IMAGE_TAG` (port `8900`, `eng` + `hun` OCR, consumes `./inbox`). Upgrading across major Paperless versions requires intermediate migration through `v2.20.15` before v3.
  - `redis`: `redis:7-alpine` broker/cache for Paperless.
  - `paperless-token-init`: One-shot container built from `paperless-token/` (also pinned via `PAPERLESS_IMAGE_TAG`) that generates/fetches the Paperless DRF token into `bootstrap/paperless_token.txt`. Requires `PAPERLESS_SECRET_KEY` in `.env`; `bootstrap/get_token.py` inserts `/usr/src/paperless/src` into `sys.path`.
  - `importer`: Python 3.13 container launched via `CMD ["/app/.venv/bin/python", "-m", "importer.src.main"]` with `PYTHONPATH=/app` so relative imports resolve. Connects to Neo4j and LM Studio via `host.docker.internal` (`extra_hosts: host.docker.internal:host-gateway`).
- **LM Studio Host LLM**:
  - Configured via `LLM_BASE_URL` (default `http://host.docker.internal:1234/v1`), `LLM_MODEL` (default `local-model`), `LLM_API_KEY` (default `lm-studio`), and `LLM_TEMPERATURE` (default `0.1`), with `OPENAI_*` fallbacks.
  - Uses native OpenAI tool calling (`ChatOpenAI` + LangGraph `create_react_agent`). Do **not** force global Structured Output in LM Studio's UI.

## Importer Architecture (`importer/src/`)
- **Config & Models**: `config.py` (centralized env vars), `models.py` (`DocumentWork` Pydantic v2 model).
- **Connectors (`connectors/`)**:
  - `paperless_connector.py`: Polls Paperless REST API (`httpx`) and handles optional Obsidian export (`OBSIDIAN_EXPORT=1` → `VAULT_DIR`).
  - `neo4j_connector.py`: Manages `MultiServerMCPClient` over STDIO (`MEMORY_MCP_CMD`), normalizes tool args via `ToolCallNormalizer`, and logs `[mcp] request` / `[mcp] response` as JSON.
- **Processing (`processing/`)**:
  - `state_manager.py`: Tracks `last_id` and SHA-256 `hashes` in `STATE_PATH` (`/data/state.json`); bypassed when `FORCE_REPROCESS=1`.
  - `document_processor.py`: Fetches document text (with metadata fallback if OCR is empty), chunks text (`CHUNK_SIZE`, default `5000`), refreshes lock heartbeats, updates status progress, pauses `CHUNK_DELAY_SECONDS` between chunks, honors `MAX_DOCS_PER_RUN` (`0` = unlimited), and checks `stop_event` before each document/chunk (incomplete documents are not finalized).
  - `agent_orchestrator.py`, `agent_execution.py`, `fallback_strategies.py`, `agent_prompts.py`: Coordinate the 5-stage chunk ingestion pipeline.
- **5-Stage Chunk Pipeline**:
  1. **Primary (`_stage_primary_prompt`)**: Invokes `create_react_agent(ChatOpenAI, mcp_tools)` with a 300s timeout and `LLMCallTimingCallback` (logs per-call `[llm] call#<n>`, `[llm] agent_run`, and `[llm] chunk` `INFO` timings + token usage).
  2. **Suggested (`_stage_execute_ai_suggestions`)**: If no writes occurred, `ToolCallExtractor` parses JSON tool calls from the last `AIMessage` (supporting canonical `{"name", "parameters"}`, OpenAI `arguments`/`args`, MCP JSON-RPC `tools/call`, and wrapper objects) and tracks touched entities via `collect_touched_names`.
  3. **Generate (`_stage_generate_calls_from_content`)**: Heuristic entity/observation synthesis from AI text or raw chunk text.
  4. **Forced Minimal (`_stage_force_minimal`)**: Guarantees at least an `Evidence <doc_id>-<chunk_id>` node, one entity, an observation, and an `evidence` relation.
  5. **Finalize (`_stage_finalize`)**: Links all touched entities to `Evidence <doc_id>-<chunk_id>`, retries deduplicated domain relations via `invoke_tool_safe`, and emits `[chunk] output_json` (including `llm_model`, `llm_elapsed_seconds`, `parsed_output`, and full `mcp_calls`).
- **Scheduling & Anti-Overload (`services/run_guard.py`, `services/scheduler.py`)**:
  - `ProcessingLock`: Atomic `os.open(..., os.O_CREAT | os.O_EXCL)` lock file at `LOCK_PATH` (`/data/importer.lock`) with PID/host/`heartbeat_at` and stale-lock recovery (`LOCK_STALE_SECONDS`, default `900`).
  - `ProcessingStatusTracker`: Atomically writes live state (`idle`, `running`, `error`, `stopped`, active `doc_id`/`chunk`, counters, `next_eligible_run_at`) to `STATUS_PATH` (`/data/importer_status.json`).
  - `SchedulerCoordinator`: Fixed-delay cooldown (`SCHEDULE_TIME` minutes *after* the previous run finishes, preventing catch-up bursts after slow runs) and exponential backoff on failures up to `FAILURE_BACKOFF_MAX_SECONDS` (default `1800`).

## `mcp-neo4j-memory` Tool Contract
- `read_graph`: `{}` (takes **no** parameters).
- `search_memories`: `{"query": "..."}` (fulltext search).
- `find_memories_by_name`: `{"names": [...]}`.
- `create_entities`: `{"entities": [{"name", "type", "observations"}]}` (no `category` field).
- `add_observations`: `{"observations": [{"entityName", "observations": [...]}]}`.
- `create_relations`: `{"relations": [{"source", "relationType", "target"}]}`.
- Execution order enforced by `order_tool_calls`: `add_observations` → `create_entities` → other → `create_relations`.

## Development, Testing & Live Verification
- **Environment & Tests**: Python `>=3.13` managed by `uv`.
  - Run tests: `uv run pytest` (generates `coverage.xml` and gitignored `coverage.lcov`).
  - Build docs: `uv run mkdocs build --strict`.
  - Update README module table: `uv run python scripts/generate_module_map.py --write`.
- **Code Guardrails**: Follow `.github/copilot-instructions.md` (SOLID, DRY/KISS, short functions <30 lines, cognitive complexity <15). Pre-commit `scripts/monolith_guard.py` warns >600 lines and blocks >800 lines (`agent_orchestrator.py` is ~738 lines — place new helpers in `agent_execution.py` or dedicated modules).
- **Live Testing Loop**:
  - Rebuild only importer: `docker compose up -d --build --no-deps importer`.
  - Input: copy unique files into `inbox/` (Paperless deletes consumed files and rejects duplicate checksums) or restart `importer` with `FORCE_REPROCESS=1`.
  - Monitor: `data/importer.log` (`[llm]`, `[mcp]`, `[chunk] output_json`), `data/importer_status.json`, `data/importer.lock`, and Neo4j Browser (`http://localhost:7474`).
