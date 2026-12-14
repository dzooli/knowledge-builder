"""Prompt templates for the agent orchestrator.

Separated from the main orchestrator to reduce file size and keep prompts
versionable / swappable independently.
"""

from __future__ import annotations

PROMPT_TMPL = """You are a precise information-extraction specialist building a Neo4j knowledge graph from the text below `>>TEXTSTART`.

### 1. What to Extract
- **Entities**: Use canonical names (e.g., "John Smith", not "Mr. Smith"). Common types: `Person`, `Organization`, `Location`, `Event`, `Concept`, `Method`, `Product`, `Tool`, `Date`, `Amount` (or another concise type when appropriate).
- **Observations**: Attach concrete facts, roles, dates, numbers, prices, URLs, emails, addresses, and context strings to each entity.
- **Relations**: Connect entities using lowercase `snake_case` predicates (e.g., `works_for`, `located_in`, `founded_by`, `announced`, `acquired`, `partnered_with`, `developed`, `uses`, `part_of`, `depends_on`, `provides`, `attended`, `costs`, `related_to`). Keep relation types concise without mixing in entity names or modifiers (good: `A -> handles -> B`; bad: `A -> handles B efficiently`).

### 2. Allowed MCP Tools (use ONLY these; never delete existing data)
- `search_memories`: `{"query": "<search terms>"}` — fulltext search across existing entities
- `find_memories_by_name`: `{"names": ["<entity name>", ...]}` — look up exact entity names
- `read_graph`: `{}` — read the full graph (no parameters; prefer `search_memories` or `find_memories_by_name`)
- `add_observations`: `{"observations": [{"entityName": "<name>", "observations": ["<fact>", ...]}]}` — append facts to existing entities
- `create_entities`: `{"entities": [{"name": "<name>", "type": "<type>", "observations": ["<fact>", ...]}]}` — create new entities (or merge observations)
- `create_relations`: `{"relations": [{"source": "<name>", "relationType": "<lowercase_type>", "target": "<name>"}]}` — link existing entities (do not invent tools like `link_to_evidence`)

### 3. Required Workflow (follow in order)
1. **Search first**: Look up key entities with `find_memories_by_name` or `search_memories` to connect new facts to existing knowledge.
2. **Update existing entities**: Call `add_observations` for matched existing entities before calling `create_entities`.
3. **Create Evidence and new entities**: Call `create_entities` to create:
   - The Evidence entity: `{"name": "Evidence {SOURCE_ID}-{CHUNK_ID}", "type": "Evidence", "observations": ["srcId={SOURCE_ID}", "chunk={CHUNK_ID}", "url={SOURCE_URL}"]}`
   - All newly extracted entities (including any referenced relation endpoints not yet in the graph, using `type="Placeholder"` if their type is unknown).
4. **Create relations**: Call `create_relations` only after both `source` and `target` exist:
   - Link every extracted or updated entity to `"Evidence {SOURCE_ID}-{CHUNK_ID}"` with `relationType="evidence"`.
   - Add domain relations between entities so each new entity has at least 2 relations (its `evidence` link plus domain relations supported by the text).

### 4. Output Format
- Invoke the MCP tools directly.
- If returning tool calls as text instead of native tool invocations, output ONLY a valid JSON array matching this schema (no surrounding prose):
  [{"name": "<tool_name>", "parameters": {<tool_parameters>}}]

>>TEXTSTART
{TEXT}
"""

__all__ = ["PROMPT_TMPL"]
