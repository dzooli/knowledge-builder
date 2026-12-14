import asyncio
import json
from typing import Any, Dict, List

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from loguru import logger

from importer.src.config import Config
from importer.src.processing.agent_execution import retry_relations
from importer.src.processing.agent_orchestrator import AgentOrchestrator  # type: ignore


class MockConnector:
    def __init__(self):
        self.calls: List[Dict[str, Any]] = []

    def invoke_tool_by_name(
        self, name: str, params: Dict[str, Any]
    ):  # pragma: no cover
        # Record call
        self.calls.append({"name": name, "params": params})
        # Return a trivial structure (non-error) to simulate success
        return {"status": "ok", "tool": name}

    async def ensure_mcp_tools(self):  # pragma: no cover
        class _T:
            def __init__(self, name: str):
                self.name = name

        # Minimal tool list
        return [_T("create_entities"), _T("add_observations"), _T("create_relations")]


@pytest.fixture
def orch():
    return AgentOrchestrator(neo4j_connector=MockConnector())  # type: ignore[arg-type]


def test_run_with_timeout_success(orch):
    async def stub_run_agent(prompt: str):  # noqa: D401
        return {"messages": [AIMessage(content="Hello world", tool_calls=[])]}

    orch.run_agent = stub_run_agent  # type: ignore[assignment]
    messages = orch._run_with_timeout("PROMPT", timeout=1.0)  # noqa: SLF001
    assert messages and messages[0].content.startswith("Hello")


def test_run_with_timeout_timeout(orch):
    async def slow_run_agent(prompt: str):  # noqa: D401
        await asyncio.sleep(0.2)
        return {"messages": [AIMessage(content="Late", tool_calls=[])]}

    orch.run_agent = slow_run_agent  # type: ignore[assignment]
    messages = orch._run_with_timeout(
        "PROMPT", timeout=0.01
    )  # very small timeout  # noqa: SLF001
    assert messages == []


def test_process_chunk_forced_minimal_fallback(orch):
    # Return empty messages to force fallback path (no tool usage by AI)
    async def empty_run_agent(prompt: str):  # noqa: D401
        return {"messages": []}

    orch.run_agent = empty_run_agent  # type: ignore[assignment]

    source_id = "SRCX"
    chunk_id = "0001"
    text = "Acme Corp announced something in Paris."

    orch.process_chunk(source_id, chunk_id, "http://example", text)

    # Assert that a create_entities call for the evidence entity happened
    evidence_name = orch.make_evidence_name(source_id, chunk_id)
    create_calls = [
        c for c in orch.neo4j_connector.calls if c["name"] == "create_entities"
    ]
    assert create_calls, "Expected at least one create_entities call"
    assert any(
        any(evidence_name in str(v) for v in call["params"].values())
        for call in create_calls
    ), "Evidence entity not created in fallback path"

    # Ensure that either relations or observations were attempted
    relation_calls = [
        c for c in orch.neo4j_connector.calls if c["name"] == "create_relations"
    ]
    assert relation_calls, "Expected evidence relations in fallback path"


def test_process_chunk_stage2_links_suggested_entities(orch):
    called = {"count": 0}
    suggested_json = (
        '[{"name": "create_entities", "parameters": {"entities": ['
        '{"name": "Acme Corp", "type": "Organization", "observations": ["Founded in Paris"]}'
        "]}}]"
    )

    async def suggested_run_agent(prompt: str):
        called["count"] += 1
        return {"messages": [AIMessage(content=suggested_json, tool_calls=[])]}

    orch.run_agent = suggested_run_agent  # type: ignore[assignment]

    orch.process_chunk("DOC42", "c1", "http://example/doc42", "Acme Corp text")

    assert called["count"] == 1
    create_calls = [
        c for c in orch.neo4j_connector.calls if c["name"] == "create_entities"
    ]
    assert any(
        any(e.get("name") == "Acme Corp" for e in c["params"].get("entities", []))
        for c in create_calls
    ), "Stage 2 entity was not created"

    evidence_name = orch.make_evidence_name("DOC42", "c1")
    relation_calls = [
        c for c in orch.neo4j_connector.calls if c["name"] == "create_relations"
    ]
    all_relations = [
        rel for c in relation_calls for rel in c["params"].get("relations", [])
    ]
    assert {
        "source": "Acme Corp",
        "relationType": "evidence",
        "target": evidence_name,
    } in all_relations, "Stage 2 entity was not linked to Evidence"


def test_retry_relations_unwraps_dict_endpoints(orch):
    retry_relations(
        orch,
        [
            {
                "source": {"name": "Alice"},
                "predicate": "works_for",
                "target": {"name": "Acme Corp"},
            }
        ],
    )
    assert orch.neo4j_connector.calls == [
        {
            "name": "create_relations",
            "params": {
                "relations": [
                    {
                        "source": "Alice",
                        "relationType": "works_for",
                        "target": "Acme Corp",
                    }
                ]
            },
        }
    ]


def _extract_chunk_output_json(records: List[str], marker: str) -> Dict[str, Any]:
    for msg in records:
        if marker in msg:
            json_part = msg.split(marker, 1)[1].strip()
            return json.loads(json_part)
    raise AssertionError(f"Log marker not found: {marker}")


def test_process_chunk_logs_output_json_with_primary_mcp_calls(orch):
    captured: List[str] = []
    sink_id = logger.add(lambda m: captured.append(str(m)), format="{message}")
    try:
        async def primary_run_agent(prompt: str):
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "tc1",
                                "name": "create_entities",
                                "args": {
                                    "entities": [
                                        {
                                            "name": "Beta Inc",
                                            "type": "Organization",
                                            "observations": [],
                                        }
                                    ]
                                },
                            }
                        ],
                    ),
                    ToolMessage(
                        content='[{"name": "Beta Inc"}]',
                        name="create_entities",
                        tool_call_id="tc1",
                    ),
                    AIMessage(content='{"summary": "done"}', tool_calls=[]),
                ]
            }

        orch.run_agent = primary_run_agent  # type: ignore[assignment]
        orch.process_chunk("DOC1", "c1", "http://example/1", "Beta Inc text")

        payload = _extract_chunk_output_json(captured, "[chunk] output_json doc=DOC1 c1:")
        assert payload["doc_id"] == "DOC1"
        assert payload["chunk_id"] == "c1"
        assert payload["wrote"] is True
        assert payload["stage"] == "primary"
        assert payload["parsed_output"] == {"summary": "done"}
        assert payload["touched_entities"] == ["Beta Inc"]
        assert payload["llm_model"] == Config.LLM_MODEL
        assert isinstance(payload["llm_elapsed_seconds"], float)
        assert any(
            f"[llm] chunk doc=DOC1 c1 model={Config.LLM_MODEL} elapsed=" in msg
            for msg in captured
        )

        mcp_calls = payload["mcp_calls"]
        assert any(
            c["stage"] == "primary"
            and c["tool"] == "create_entities"
            and c["arguments"]["entities"][0]["name"] == "Beta Inc"
            and c["result"] == [{"name": "Beta Inc"}]
            for c in mcp_calls
        )
        assert any(
            c["stage"] == "evidence" and c["tool"] == "create_entities"
            for c in mcp_calls
        )
        assert any(
            c["stage"] == "evidence" and c["tool"] == "create_relations"
            for c in mcp_calls
        )
    finally:
        logger.remove(sink_id)


def test_process_chunk_logs_output_json_with_stage2_mcp_calls(orch):
    captured: List[str] = []
    sink_id = logger.add(lambda m: captured.append(str(m)), format="{message}")
    try:
        suggested_json = (
            '[{"name": "create_entities", "parameters": {"entities": ['
            '{"name": "Gamma Lab", "type": "Organization", "observations": []}'
            "]}}]"
        )

        async def suggested_run_agent(prompt: str):
            return {"messages": [AIMessage(content=suggested_json, tool_calls=[])]}

        orch.run_agent = suggested_run_agent  # type: ignore[assignment]
        orch.process_chunk("DOC2", "c1", "http://example/2", "Gamma Lab text")

        payload = _extract_chunk_output_json(captured, "[chunk] output_json doc=DOC2 c1:")
        assert payload["stage"] == "suggested"
        assert payload["wrote"] is True
        assert isinstance(payload["parsed_output"], list)
        assert payload["touched_entities"] == ["Gamma Lab"]
        assert any(
            c["stage"] == "suggested" and c["tool"] == "create_entities"
            for c in payload["mcp_calls"]
        )
        assert any(
            c["stage"] == "evidence" and c["tool"] == "create_relations"
            for c in payload["mcp_calls"]
        )
    finally:
        logger.remove(sink_id)
