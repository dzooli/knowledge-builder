from typing import Any, Dict, List, Optional
from .json_utils import extract_first_json, safe_loads


class ToolCallExtractor:  # pragma: no cover - thin orchestration
    """Extracts and normalizes tool calls from LLM text output.

    Supports canonical ``{"name", "parameters"}`` payloads as well as common
    OpenAI/LangChain (``arguments``/``args``) and MCP JSON-RPC
    (``{"method": "tools/call", "params": ...}``) shapes.
    """

    _WRAPPER_KEYS = ("tool_calls", "calls", "tools")

    @staticmethod
    def _coerce_params(raw_params: Any) -> Optional[Dict[str, Any]]:
        if isinstance(raw_params, dict):
            return raw_params
        if isinstance(raw_params, str):
            try:
                parsed = safe_loads(raw_params)
            except (ValueError, TypeError):
                return None
            return parsed if isinstance(parsed, dict) else None
        return None

    @classmethod
    def _normalize_call(cls, obj: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(obj, dict):
            return None
        if obj.get("method") == "tools/call" and isinstance(obj.get("params"), dict):
            obj = obj["params"]
        name = obj.get("name") or obj.get("tool_name")
        if not isinstance(name, str) or not name:
            return None
        for key in ("parameters", "arguments", "args"):
            if key in obj:
                params = cls._coerce_params(obj[key])
                return {"name": name, "parameters": params} if params is not None else None
        return None

    @classmethod
    def _unwrap_items(cls, parsed: Any) -> List[Any]:
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            for key in cls._WRAPPER_KEYS:
                nested = parsed.get(key)
                if isinstance(nested, list):
                    return nested
            return [parsed]
        return []

    @classmethod
    def extract_tool_calls(cls, text: str) -> List[Dict[str, Any]]:
        if not text:
            return []
        parsed = extract_first_json(text)
        if parsed is None:
            return []
        normalized: List[Dict[str, Any]] = []
        for item in cls._unwrap_items(parsed):
            call = cls._normalize_call(item)
            if call is not None:
                normalized.append(call)
        return normalized[:50]
