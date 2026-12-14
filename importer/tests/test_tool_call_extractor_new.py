from importer.src.processing.agent_prompts import PROMPT_TMPL
from importer.src.utils.tool_call_extractor import ToolCallExtractor


def test_tool_call_extractor_direct_array():
    text = '[{"name": "create_entities", "parameters": {"entities": []}}, {"name": "add_observations", "parameters": {"observations": []}}]'
    calls = ToolCallExtractor.extract_tool_calls(text)
    assert len(calls) == 2
    assert {c["name"] for c in calls} == {"create_entities", "add_observations"}


def test_tool_call_extractor_code_fence():
    text = """```json
[{"name":"create_relations", "parameters": {"relations": []}}]
```"""
    calls = ToolCallExtractor.extract_tool_calls(text)
    assert len(calls) == 1
    assert calls[0]["name"] == "create_relations"


def test_tool_call_extractor_invalid_returns_empty():
    text = "No JSON here"
    assert ToolCallExtractor.extract_tool_calls(text) == []


def test_tool_call_extractor_mcp_jsonrpc():
    text = (
        '[{"method": "tools/call", "params": {"tool_name": "create_entities", '
        '"arguments": {"entities": [{"name": "Acme", "type": "Organization", "observations": []}]}}}]'
    )
    calls = ToolCallExtractor.extract_tool_calls(text)
    assert len(calls) == 1
    assert calls[0]["name"] == "create_entities"
    assert calls[0]["parameters"]["entities"][0]["name"] == "Acme"


def test_tool_call_extractor_openai_args_variants():
    text = (
        '[{"name": "add_observations", "arguments": "{\\"observations\\": []}"}, '
        '{"name": "create_relations", "args": {"relations": []}}]'
    )
    calls = ToolCallExtractor.extract_tool_calls(text)
    assert len(calls) == 2
    assert calls[0] == {"name": "add_observations", "parameters": {"observations": []}}
    assert calls[1] == {"name": "create_relations", "parameters": {"relations": []}}


def test_tool_call_extractor_wrapper_object():
    text = '{"tool_calls": [{"name": "read_graph", "parameters": {"query": "test"}}]}'
    calls = ToolCallExtractor.extract_tool_calls(text)
    assert calls == [{"name": "read_graph", "parameters": {"query": "test"}}]


def test_prompt_template_matches_extractor_schema():
    assert "{[{" not in PROMPT_TMPL
    assert '"name"' in PROMPT_TMPL
    assert '"parameters"' in PROMPT_TMPL
    assert "read_graph: query" not in PROMPT_TMPL
    for placeholder in ("{SOURCE_ID}", "{CHUNK_ID}", "{SOURCE_URL}", "{TEXT}"):
        assert placeholder in PROMPT_TMPL
    for tool_name in (
        "search_memories",
        "find_memories_by_name",
        "read_graph",
        "add_observations",
        "create_entities",
        "create_relations",
    ):
        assert tool_name in PROMPT_TMPL
