FROM python:3.13-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
            ca-certificates curl tini && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Copy project manifests from repo root (build context will be set to repo root)
COPY pyproject.toml /app/pyproject.toml
COPY uv.lock /app/uv.lock

RUN pip install uv && \
    uv venv && \
    uv sync --frozen

# Ensure venv binaries (e.g., mcp-neo4j-memory) are on PATH for subprocess calls
ENV PATH="/app/.venv/bin:${PATH}"

# Copy importer package structure so relative imports resolve via module execution
COPY importer/__init__.py /app/importer/__init__.py
COPY importer/src/ /app/importer/src/

# Add application root to Python path for package imports
ENV PYTHONPATH="/app:${PYTHONPATH}"

ENTRYPOINT ["/usr/bin/tini","--"]
CMD ["/app/.venv/bin/python", "-m", "importer.src.main"]
