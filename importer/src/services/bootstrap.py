import contextlib
import socket
import time
from typing import Dict, Optional

import httpx
from loguru import logger

from ..config import Config
from ..connectors import Neo4jMemoryConnector, PaperlessConnector


class ServiceBootstrapper:
    """Handles service availability checks and bootstrap process."""

    @staticmethod
    def wait_for_neo4j(host: str, port: int, timeout: int = 240):
        """Wait for Neo4j to become available."""
        logger.info(f"[bootstrap] Waiting for Neo4j at {host}:{port} ...")
        start_time = time.time()

        while time.time() - start_time < timeout:
            try:
                with socket.create_connection((host, port), timeout=2):
                    logger.info("[bootstrap] Neo4j available.")
                    return
            except OSError:
                time.sleep(2)

        raise RuntimeError("Neo4j not available.")

    @staticmethod
    def wait_for_http_service(
        url: str, timeout: int = 240, headers: Optional[Dict[str, str]] = None
    ):
        """Wait for HTTP service to become available."""
        logger.info(f"[bootstrap] Waiting for HTTP service: {url}")
        start_time = time.time()

        while time.time() - start_time < timeout:
            with contextlib.suppress(Exception):
                with httpx.Client(timeout=5) as client:
                    response = client.get(url, headers=headers)
                    if 200 <= response.status_code < 500:
                        logger.info(f"[bootstrap] Available: {url}")
                        return
            time.sleep(2)

        raise RuntimeError(f"Service not available: {url}")

    @classmethod
    def resolve_neo4j_host_port(cls) -> tuple[str, int]:
        """Resolve Neo4j host and port from configuration."""
        if Config.NEO4J_URL:
            if host_port := Neo4jMemoryConnector.neo4j_host_port_from_url(
                Config.NEO4J_URL
            ):
                return host_port
        return Config.NEO4J_HOST, Config.NEO4J_PORT

    @classmethod
    def bootstrap_all_services(cls):
        """Bootstrap all required services."""
        cls.wait_for_http_service(Config.PAPERLESS_URL, timeout=600)
        host, port = cls.resolve_neo4j_host_port()
        cls.wait_for_neo4j(host, port, timeout=600)
        llm_headers = (
            {"Authorization": f"Bearer {Config.LLM_API_KEY}"}
            if Config.LLM_API_KEY
            else None
        )
        cls.wait_for_http_service(
            f"{Config.LLM_BASE_URL.rstrip('/')}/models",
            timeout=600,
            headers=llm_headers,
        )
        PaperlessConnector.get_headers()  # Validate token
        logger.info("[bootstrap] Services ready.")
