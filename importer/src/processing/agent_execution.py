"""Execution and message-processing helpers for AgentOrchestrator.

This module encapsulates async agent invocation, message parsing, tool call
execution ordering, and relation retry logic to keep the main orchestrator
lightweight and below monolith thresholds.
"""

from __future__ import annotations

from typing import Any, Dict, List, Iterable, Optional, Tuple, cast, Protocol
import asyncio
import json
import contextlib
import time
from loguru import logger
from pydantic import SecretStr
from langchain_openai import ChatOpenAI

try:  # Lazy optional import to tolerate version differences
    from langgraph.prebuilt import create_react_agent  # type: ignore
except ImportError:
    create_react_agent = None  # type: ignore
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage

from ..config import Config
from ..utils import TextUtils, ToolCallExtractor
from ..utils.json_utils import extract_first_json

__all__ = [
    "LLMCallTimingCallback",
    "run_agent_async",
    "run_agent_with_timeout",
    "process_messages",
    "execute_suggested_calls_from_last_ai",
    "order_tool_calls",
    "invoke_and_collect",
    "iter_valid_calls",
    "retry_relations",
    "format_json_log",
    "extract_mcp_calls_from_messages",
    "build_chunk_output_payload",
]


class OrchestratorProto(Protocol):  # minimal protocol for static analysis
    neo4j_connector: Any

    def execute_tool_calls(
        self, calls: List[Dict[str, Any]]
    ) -> tuple[bool, List[str]]: ...  # noqa: D401,E701
    def extract_relations_from_calls(
        self, calls: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]: ...  # noqa: D401,E701
    # Public wrappers exposed by orchestrator
    def invoke_tool_safe(
        self, name: str, params: Dict[str, Any]
    ) -> tuple[Any, bool]: ...  # noqa: D401,E701
    def collect_capitalized_entities(
        self, text: str, max_scan_words: int = 50, max_entities: int = 3
    ) -> List[str]: ...  # noqa: D401,E701
    def add_context_observation(
        self, entity_name: str, text: str, prefix: str = "Context"
    ) -> None: ...  # noqa: D401,E701
    def make_evidence_name(self, source_id: str, chunk_id: str) -> str: ...  # noqa: D401,E701
    def build_evidence_entity(
        self, source_id: str, chunk_id: str, source_url: str
    ) -> Dict[str, Any]: ...  # noqa: D401,E701
    def collect_touched_names(
        self, tool_name: str, params: Dict[str, Any]
    ) -> List[str]: ...  # noqa: D401,E701


class LLMCallTimingCallback(AsyncCallbackHandler):
    """Logs per-LLM-call execution time and optional token usage at INFO level."""

    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name
        self._starts: Dict[str, float] = {}
        self.call_count: int = 0
        self.total_llm_seconds: float = 0.0

    @staticmethod
    def _extract_token_usage(response: Any) -> Dict[str, int]:
        llm_output = getattr(response, "llm_output", None)
        if isinstance(llm_output, dict):
            usage = llm_output.get("token_usage") or llm_output.get("usage")
            if isinstance(usage, dict):
                return {
                    k: int(v)
                    for k, v in (
                        ("prompt_tokens", usage.get("prompt_tokens", usage.get("input_tokens"))),
                        ("completion_tokens", usage.get("completion_tokens", usage.get("output_tokens"))),
                        ("total_tokens", usage.get("total_tokens")),
                    )
                    if isinstance(v, (int, float))
                }
        generations = getattr(response, "generations", None) or []
        for gen_group in generations:
            for gen in gen_group or []:
                msg = getattr(gen, "message", None)
                meta = getattr(msg, "usage_metadata", None)
                if isinstance(meta, dict):
                    return {
                        k: int(v)
                        for k, v in (
                            ("prompt_tokens", meta.get("input_tokens")),
                            ("completion_tokens", meta.get("output_tokens")),
                            ("total_tokens", meta.get("total_tokens")),
                        )
                        if isinstance(v, (int, float))
                    }
        return {}

    async def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: List[List[Any]],
        *,
        run_id: Any,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        self._starts.setdefault(str(run_id), time.perf_counter())

    async def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: Any,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        self._starts.setdefault(str(run_id), time.perf_counter())

    async def on_llm_end(
        self,
        response: Any,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        start_ts = self._starts.pop(str(run_id), None)
        elapsed = (time.perf_counter() - start_ts) if start_ts is not None else 0.0
        self.call_count += 1
        self.total_llm_seconds += elapsed
        usage = self._extract_token_usage(response)
        usage_suffix = (
            " " + " ".join(f"{k}={v}" for k, v in usage.items()) if usage else ""
        )
        logger.info(
            f"[llm] call#{self.call_count} model={self.model_name} "
            f"elapsed={elapsed:.2f}s{usage_suffix}"
        )

    async def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: Any,
        parent_run_id: Any = None,
        **kwargs: Any,
    ) -> None:
        start_ts = self._starts.pop(str(run_id), None)
        elapsed = (time.perf_counter() - start_ts) if start_ts is not None else 0.0
        self.call_count += 1
        self.total_llm_seconds += elapsed
        logger.info(
            f"[llm] call#{self.call_count} model={self.model_name} "
            f"failed elapsed={elapsed:.2f}s error={error}"
        )


async def run_agent_async(
    orchestrator: OrchestratorProto, prompt: str
) -> Dict[str, Any]:
    tools = await orchestrator.neo4j_connector.ensure_mcp_tools()
    logger.info(f"[agent] loaded {len(tools)} tools: {[t.name for t in tools]}")
    model = ChatOpenAI(
        model=Config.LLM_MODEL,
        base_url=Config.LLM_BASE_URL,
        api_key=SecretStr(Config.LLM_API_KEY),
        temperature=Config.LLM_TEMPERATURE,
    )
    if create_react_agent is None:
        logger.error(
            "[agent] create_react_agent unavailable in current langgraph; returning empty messages"
        )
        return {"messages": []}
    graph = create_react_agent(model, tools)
    timing_cb = LLMCallTimingCallback(Config.LLM_MODEL)
    config = {"recursion_limit": 15, "step_timeout": 60, "callbacks": [timing_cb]}
    state: Any = {"messages": prompt}
    logger.info(
        f"[agent] invoking agent with prompt length: {len(prompt)}, recursion_limit=15"
    )
    status = "ok"
    agent_start = time.perf_counter()
    try:
        result = await graph.ainvoke(cast(Any, state), config=cast(Any, config))
    except asyncio.TimeoutError as exc:  # pragma: no cover - network timing
        status = "timeout"
        logger.error(f"[agent] agent timeout: {exc}")
        return {"messages": []}
    except (ValueError, TypeError) as exc:
        status = "error"
        logger.error(f"[agent] agent config/state error: {exc}")
        return {"messages": []}
    except (RuntimeError, AttributeError) as exc:
        status = "error"
        logger.error(f"[agent] agent execution failed: {exc}")
        return {"messages": []}
    finally:
        total_elapsed = time.perf_counter() - agent_start
        logger.info(
            f"[llm] agent_run model={Config.LLM_MODEL} status={status} "
            f"total_elapsed={total_elapsed:.2f}s llm_calls={timing_cb.call_count} "
            f"llm_elapsed={timing_cb.total_llm_seconds:.2f}s"
        )
    if isinstance(result, dict) and "messages" in result:
        messages = result["messages"]
        logger.info(f"[agent] received {len(messages)} messages from agent")
        for i, msg in enumerate(messages[-3:]):
            msg_type = type(msg).__name__
            content_preview = str(getattr(msg, "content", ""))[:200]
            tool_calls = getattr(msg, "tool_calls", None)
            logger.info(
                f"[agent] message {i}: {msg_type} - {content_preview} - tool_calls: {len(tool_calls) if tool_calls else 0}"
            )
    else:
        logger.error("[agent] received no messages from agent")
    return result


def run_agent_with_timeout(
    orchestrator: OrchestratorProto, prompt: str, timeout: float = 300.0
) -> List[Any]:
    async def _runner() -> List[Any]:
        try:
            result = await asyncio.wait_for(
                run_agent_async(orchestrator, prompt), timeout=timeout
            )
        except asyncio.TimeoutError:
            logger.error(f"[agent] agent execution timed out after {timeout} sec")
            return []
        except (ValueError, TypeError) as exc:
            logger.error(f"[agent] agent run config/state error: {exc}")
            return []
        except (RuntimeError, AttributeError) as exc:
            logger.error(f"[agent] agent execution unexpected failure: {exc}")
            return []
        messages = result.get("messages") if isinstance(result, dict) else []
        return messages if isinstance(messages, list) else []

    try:
        return asyncio.run(_runner())
    except RuntimeError as loop_err:  # already running loop
        logger.warning(f"[agent] reuse existing loop fallback triggered: {loop_err}")
        try:
            loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(loop)
                return loop.run_until_complete(_runner())
            finally:
                with contextlib.suppress(Exception):
                    loop.close()
        except (RuntimeError, ValueError) as exc:
            logger.error(f"[agent] secondary loop run failed: {exc}")
            return []
    except ValueError as exc:  # pragma: no cover - unexpected config
        logger.error(f"[agent] unexpected value error running agent: {exc}")
        return []


def _parse_message_data(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            return None
    return raw if isinstance(raw, (dict, list)) else None


def _handle_tool_message(
    message: Any, index: int, prefix: str = ""
) -> tuple[bool, List[str], List[Dict[str, Any]]]:
    parsed_result = _parse_message_data(message.content)
    serialized_result = json.dumps(
        parsed_result if parsed_result is not None else message.content,
        ensure_ascii=False,
        default=str,
    )
    logger.info(
        f"[agent] {prefix}tool#{index} name={message.name} result={TextUtils.truncate_text(serialized_result, Config.LOG_TOOL_PREVIEW_MAX)}"
    )
    wrote = False
    if message.name in {
        "create_entities",
        "create_relations",
        "add_observations",
        "delete_entities",
        "delete_relations",
        "delete_observations",
    }:
        content = (
            (message.content or "")
            if isinstance(message.content, str)
            else json.dumps(message.content)
        )
        if not str(content).lower().startswith("error"):
            wrote = True
    touched: List[str] = []
    relations_to_retry: List[Dict[str, Any]] = []
    data = _parse_message_data(message.content)
    if message.name == "add_observations" and isinstance(data, list):
        touched += [
            str(d.get("entityName"))
            for d in data
            if isinstance(d, dict)
            and isinstance(d.get("entityName"), str)
            and d.get("entityName") is not None
        ]
    if message.name == "create_entities" and isinstance(data, list):
        touched += [
            str(d.get("name"))
            for d in data
            if isinstance(d, dict)
            and isinstance(d.get("name"), str)
            and d.get("name") is not None
        ]
    if message.name == "create_relations" and isinstance(data, list):
        relations_to_retry.extend(
            relation for relation in data if isinstance(relation, dict)
        )
    return wrote, touched, relations_to_retry


def process_messages(
    orchestrator: OrchestratorProto, messages: List[Any], prefix: str = ""
) -> tuple[bool, List[str], List[Dict[str, Any]]]:
    wrote = False
    touched: List[str] = []
    relations_to_retry: List[Dict[str, Any]] = []
    has_tool_calls = False
    for i, message in enumerate(messages or [], start=1):
        try:
            if isinstance(message, AIMessage):
                if getattr(message, "tool_calls", None):
                    has_tool_calls = True
                    for tool_call in message.tool_calls:
                        serialized_args = json.dumps(
                            tool_call.get("args"), ensure_ascii=False, default=str
                        )
                        logger.info(
                            f"[agent] {prefix}ai#{i} tool_call name={tool_call.get('name')} args={TextUtils.truncate_text(serialized_args, Config.LOG_TOOL_PREVIEW_MAX)}"
                        )
            elif isinstance(message, ToolMessage):
                has_tool_calls = True
                w, t, r = _handle_tool_message(message, i, prefix)
                wrote = wrote or w
                touched.extend(t)
                relations_to_retry.extend(r)
        except (ValueError, TypeError, AttributeError) as exc:
            logger.warning(f"[agent] {prefix}msg#{i} processing error: {exc}")
    if not has_tool_calls:
        logger.warning(
            f"[agent] {prefix}no tool calls detected in {len(messages)} messages (orchestrator={type(orchestrator).__name__})"
        )
    return wrote, touched, relations_to_retry


def execute_suggested_calls_from_last_ai(
    orchestrator: OrchestratorProto, messages: List[Any]
) -> tuple[bool, List[str], List[Dict[str, Any]]]:
    if not messages or not isinstance(messages[-1], AIMessage):
        return False, [], []
    last_ai = cast(AIMessage, messages[-1])
    raw_content = str(getattr(last_ai, "content", "") or "")
    try:
        calls = ToolCallExtractor.extract_tool_calls(raw_content)
    except (ValueError, TypeError):
        calls = []
    if not calls:
        return False, [], []
    exec_wrote, exec_touched = orchestrator.execute_tool_calls(calls)
    return exec_wrote, exec_touched, orchestrator.extract_relations_from_calls(calls)


def order_tool_calls(calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    create_entities = [c for c in calls if c.get("name") == "create_entities"]
    add_observations = [c for c in calls if c.get("name") == "add_observations"]
    create_relations = [c for c in calls if c.get("name") == "create_relations"]
    other = [
        c
        for c in calls
        if c.get("name")
        not in {"create_entities", "add_observations", "create_relations"}
    ]
    return add_observations + create_entities + other + create_relations


def iter_valid_calls(
    ordered_calls: List[Dict[str, Any]],
) -> Iterable[Tuple[int, str, Dict[str, Any]]]:
    for i, call in enumerate(ordered_calls, start=1):
        name = call.get("name")
        params = call.get("parameters")
        if isinstance(name, str) and isinstance(params, dict):
            yield i, cast(str, name), cast(Dict[str, Any], params)


def invoke_and_collect(
    orchestrator: OrchestratorProto, index: int, name: str, params: Dict[str, Any]
) -> tuple[bool, List[str]]:
    logger.info(
        f"[agent] executing suggested tool #{index}: {name} args={TextUtils.truncate_text(params, Config.LOG_TOOL_PREVIEW_MAX)}"
    )
    result, wrote = orchestrator.invoke_tool_safe(name, params)
    if isinstance(result, str) and result.lower().startswith("error"):
        return False, []
    touched = orchestrator.collect_touched_names(name, params) if wrote else []
    return wrote, touched


def retry_relations(
    orchestrator: OrchestratorProto, relations_to_retry: List[Dict[str, Any]]
):
    if not relations_to_retry:
        return
    final_relations: List[Dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for relation in relations_to_retry:
        if not isinstance(relation, dict):
            continue
        source = relation.get("source")
        rel_type = relation.get("relationType") or relation.get("predicate")
        target = relation.get("target")
        if isinstance(source, dict):
            source = source.get("name")
        if isinstance(target, dict):
            target = target.get("name")
        if not (
            isinstance(source, str)
            and isinstance(rel_type, str)
            and isinstance(target, str)
            and source
            and rel_type
            and target
        ):
            continue
        key = (source, rel_type, target)
        if key in seen:
            continue
        seen.add(key)
        final_relations.append(
            {"source": source, "relationType": rel_type, "target": target}
        )
    if final_relations:
        try:
            orchestrator.invoke_tool_safe(
                "create_relations", {"relations": final_relations}
            )
            logger.info(
                f"[agent] retried {len(final_relations)} domain relations at end of chunk"
            )
        except (RuntimeError, ValueError, TypeError) as exc:
            logger.warning(f"[agent] retrying relations failed: {exc}")


def format_json_log(data: Any) -> str:
    """Serialize data as pretty JSON for structured log entries."""
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


def _decode_tool_content(content: Any) -> Any:
    """Parse JSON string tool content if valid, otherwise return raw value."""
    parsed = _parse_message_data(content)
    return parsed if parsed is not None else content


def _match_tool_result(
    call_id: Any,
    tool_name: Any,
    tool_messages: List[Tuple[int, Any]],
    consumed_indices: set[int],
) -> Any:
    """Match an AIMessage tool_call to its corresponding ToolMessage result."""
    if call_id:
        for msg_idx, msg in tool_messages:
            if msg_idx not in consumed_indices and getattr(msg, "tool_call_id", None) == call_id:
                consumed_indices.add(msg_idx)
                return _decode_tool_content(getattr(msg, "content", None))
    for msg_idx, msg in tool_messages:
        if msg_idx not in consumed_indices and getattr(msg, "name", None) == tool_name:
            consumed_indices.add(msg_idx)
            return _decode_tool_content(getattr(msg, "content", None))
    return None


def extract_mcp_calls_from_messages(messages: List[Any]) -> List[Dict[str, Any]]:
    """Pair Stage 1 AIMessage tool_calls with ToolMessage results for logging."""
    if not messages:
        return []
    tool_messages = [
        (idx, msg) for idx, msg in enumerate(messages) if isinstance(msg, ToolMessage)
    ]
    consumed_indices: set[int] = set()
    records: List[Dict[str, Any]] = []

    for msg in messages:
        if not isinstance(msg, AIMessage):
            continue
        for call in getattr(msg, "tool_calls", None) or []:
            if not isinstance(call, dict):
                continue
            name = call.get("name")
            result = _match_tool_result(
                call.get("id"), name, tool_messages, consumed_indices
            )
            records.append(
                {
                    "stage": "primary",
                    "tool": name,
                    "arguments": call.get("args", {}),
                    "result": result,
                }
            )

    for msg_idx, msg in tool_messages:
        if msg_idx not in consumed_indices:
            records.append(
                {
                    "stage": "primary",
                    "tool": getattr(msg, "name", None),
                    "arguments": None,
                    "result": _decode_tool_content(getattr(msg, "content", None)),
                }
            )
    return records


def build_chunk_output_payload(
    source_id: str,
    chunk_id: str,
    source_url: str,
    stage: str,
    wrote: bool,
    evidence_entity: str,
    touched_entities: List[str],
    messages: List[Any],
    mcp_calls: List[Dict[str, Any]],
    relations_retried: List[Dict[str, Any]],
    error: Optional[str] = None,
    llm_model: Optional[str] = None,
    llm_elapsed_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Build a JSON-serializable summary payload for a processed chunk."""
    llm_output: Any = None
    for msg in reversed(messages or []):
        if isinstance(msg, AIMessage):
            llm_output = getattr(msg, "content", None)
            break

    if isinstance(llm_output, (dict, list)):
        parsed_output: Any = llm_output
    elif isinstance(llm_output, str) and llm_output.strip():
        parsed_output = extract_first_json(llm_output)
    else:
        parsed_output = None

    payload: Dict[str, Any] = {
        "doc_id": source_id,
        "chunk_id": chunk_id,
        "source_url": source_url,
        "stage": stage,
        "wrote": wrote,
        "llm_model": llm_model or Config.LLM_MODEL,
        "llm_elapsed_seconds": (
            round(llm_elapsed_seconds, 3) if llm_elapsed_seconds is not None else None
        ),
        "evidence_entity": evidence_entity,
        "touched_entities": touched_entities,
        "llm_output": llm_output,
        "parsed_output": parsed_output,
        "mcp_calls": mcp_calls,
        "relations_retried": relations_retried,
    }
    if error is not None:
        payload["error"] = error
    return payload
