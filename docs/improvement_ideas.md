# Further Improvement Ideas & Scalability Notes

This document captures architectural findings from inspecting `mcp-neo4j-memory` (`neo4j_memory.py` / `server.py`) alongside the current ReAct ingestion pipeline, along with concrete next steps to keep LLM context usage bounded as the knowledge graph grows.

---

## 1. Context Window Overrun Risks as the Graph Grows

When more documents accumulate in Neo4j, the current ReAct lookup pattern can exceed the LLM's context window (especially on a 16K context budget on 16 GB VRAM):

1. **`read_graph()` dumps the entire database without a `LIMIT`**
   - `read_graph()` delegates to `load_graph("*")`, which runs a fulltext query with `*`, `OPTIONAL MATCH (entity)-[r]-(other)`, and collects every node, every observation, and every relation in the database into a single `ToolMessage`.
   - Because `read_graph` is still exposed in the agent's tool list, a single call on a moderately sized graph can immediately overflow the model's context.

2. **`search_memories(query)` also has no `LIMIT`**
   - `search_memories(query)` calls `load_graph(query)` using `db.index.fulltext.queryNodes('search', $filter)` with no result cap.
   - Broad or frequent terms (e.g., a city, company, or `"invoice"`) return every matching node, all of its observations, and all connected edges, growing linearly with corpus size.

3. **Hub-node / supernode explosion in `find_memories_by_name(names)`**
   - Exact-name lookups return **all** stored `observations` on each matched entity and **all** incident relations (`WHERE source.name IN $names OR target.name IN $names`), including every historical `[:evidence]` edge pointing to `Evidence <doc>-<chunk>` nodes.
   - Frequently recurring entities (such as your own name, employer, primary bank, or recurring vendors) become high-degree hubs whose lookup payload alone can saturate the context window.

4. **Multi-turn ReAct history accumulation**
   - Inside `create_react_agent` (`recursion_limit=15`), every `AIMessage` and `ToolMessage` stays in the prompt history across all remaining turns for that chunk, compounding token usage at each step.

---

## 2. Bonus Catch: `mcp-neo4j-memory` `create_entities` Overwrites Observations

In `mcp-neo4j-memory`:
- The tool docstring in `server.py` states that if an entity with the same name already exists, `create_entities` will *"merge the observations with existing ones"*.
- However, the actual Cypher in `neo4j_memory.py` executes:
  ```cypher
  MERGE (e:Memory { name: entity.name })
  SET e += entity { .type, .observations }
  SET e:`...`
  ```
- Because `SET e += ...` replaces the `observations` list property rather than appending (`coalesce(e.observations, []) + new`), calling `create_entities` on an existing entity **overwrites** its previously stored observations.
- **Implication**: Even if `add_observations` is used for matched nodes, any accidental `create_entities` call for an existing entity (or an ambiguous name collision without lookup) silently drops prior observations.

---

## 3. Proposed Improvements

### Phase 1: Quick Wins (Bounded Tool Surface & Output Filtering)
Low-effort guardrails that keep the current ReAct pipeline safe on growing graphs:

- **Restrict exposed MCP tools**: Filter out `read_graph` and `delete_*` from the tool list passed to `create_react_agent` in `AgentOrchestrator` / `agent_execution.py`.
- **Wrap read tools (`search_memories`, `find_memories_by_name`) in `Neo4jMemoryConnector`**:
  - Strip `Evidence` nodes and `evidence` relations before returning tool results to the LLM.
  - Cap returned entities (e.g., top 10), truncate per-entity observations to `name`, `type`, and the latest 3–5 observations, and cap returned domain relations (e.g., top 10).
  - Enforce a hard character budget per tool response (e.g., 3,000 chars) so no single `ToolMessage` can blow up the context.
- **Protect existing observations**: Before invoking `create_entities` in Stages 2–4, check or route existing entities through `add_observations` (or handle upserts via safe Cypher) so prior observations are never overwritten.

### Phase 2: Scalable `O(1)` Decoupled Ingestion Pipeline
Decouple **LLM extraction** from **graph lookup and persistence** so every chunk uses a fixed, predictable token budget regardless of whether Neo4j holds 10 or 100,000 documents:

1. **Single-pass chunk-only LLM extraction**:
   - Send *only* the current chunk (`CHUNK_SIZE=5000`) to the LLM and request a structured JSON payload of `{entities, observations, relations}`.
   - Constant ~2K–3K token context and 1 LLM call per chunk (dramatically faster and immune to graph growth).
2. **Deterministic Python entity resolution**:
   - Query Neo4j with bounded `LIMIT` (fulltext and/or embeddings, excluding `Evidence` nodes) *only* for the candidate entity names extracted in step 1 to resolve aliases to canonical graph names.
   - Optionally invoke a tiny, focused LLM disambiguation prompt only when multiple candidate matches are ambiguous.
3. **Deterministic Cypher upsert & evidence linking**:
   - Upsert entities with `MERGE` while **appending unique observations** (`WHERE NOT o IN e.observations`) so existing observations are never overwritten.
   - Create domain relations and link all touched entities to `Evidence <doc_id>-<chunk_id>`.

### Additional Backlog Ideas
- **Cross-chunk / cross-document entity consolidation**: Periodic background pass to merge near-duplicate entities (aliases, abbreviations, casing variations) and re-enrich `forced` minimal chunks when a stronger model is available.
- **Interactive testing UI**: Add a lightweight FastAPI service (`GET /api/health`, `POST /api/ingest`, `POST /api/ingest_file`, `POST /api/ingest_paperless`) wired to the existing prototype in `frontend/index.html` for ad-hoc testing without going through `inbox/`.
