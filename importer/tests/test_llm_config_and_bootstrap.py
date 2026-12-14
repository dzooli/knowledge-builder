import asyncio
from typing import Any, Dict, List

from importer.src.config import Config
from importer.src.processing import agent_execution
from importer.src.services.bootstrap import ServiceBootstrapper


def test_config_exposes_openai_compatible_defaults():
    assert Config.LLM_BASE_URL == "http://host.docker.internal:1234/v1"
    assert Config.LLM_MODEL == "local-model"
    assert Config.LLM_API_KEY == "lm-studio"
    assert Config.LLM_TEMPERATURE == 0.1
    assert not hasattr(Config, "OLLAMA_URL")
    assert not hasattr(Config, "OLLAMA_MODEL")


def test_bootstrap_all_services_checks_llm_models_endpoint(monkeypatch):
    http_calls: List[Dict[str, Any]] = []
    neo4j_calls: List[tuple[str, int, int]] = []

    def fake_wait_http(url: str, timeout: int = 240, headers=None):
        http_calls.append({"url": url, "timeout": timeout, "headers": headers})

    def fake_wait_neo4j(host: str, port: int, timeout: int = 240):
        neo4j_calls.append((host, port, timeout))

    monkeypatch.setattr(ServiceBootstrapper, "wait_for_http_service", staticmethod(fake_wait_http))
    monkeypatch.setattr(ServiceBootstrapper, "wait_for_neo4j", staticmethod(fake_wait_neo4j))
    monkeypatch.setattr(
        "importer.src.services.bootstrap.PaperlessConnector.get_headers",
        classmethod(lambda cls: {"Authorization": "Token test"}),
    )

    ServiceBootstrapper.bootstrap_all_services()

    assert len(neo4j_calls) == 1
    assert http_calls == [
        {"url": Config.PAPERLESS_URL, "timeout": 600, "headers": None},
        {
            "url": f"{Config.LLM_BASE_URL.rstrip('/')}/models",
            "timeout": 600,
            "headers": {"Authorization": f"Bearer {Config.LLM_API_KEY}"},
        },
    ]


def test_run_agent_async_uses_chat_openai(monkeypatch):
    captured_kwargs: Dict[str, Any] = {}

    class DummyChatOpenAI:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    class DummyGraph:
        async def ainvoke(self, state, config=None):
            return {"messages": []}

    class DummyConnector:
        async def ensure_mcp_tools(self):
            return []

    class DummyOrchestrator:
        neo4j_connector = DummyConnector()

    monkeypatch.setattr(agent_execution, "ChatOpenAI", DummyChatOpenAI)
    monkeypatch.setattr(agent_execution, "create_react_agent", lambda model, tools: DummyGraph())

    result = asyncio.run(agent_execution.run_agent_async(DummyOrchestrator(), "hello"))  # type: ignore[arg-type]

    assert result == {"messages": []}
    assert captured_kwargs["model"] == Config.LLM_MODEL
    assert captured_kwargs["base_url"] == Config.LLM_BASE_URL
    assert captured_kwargs["temperature"] == Config.LLM_TEMPERATURE
    assert captured_kwargs["api_key"].get_secret_value() == Config.LLM_API_KEY
