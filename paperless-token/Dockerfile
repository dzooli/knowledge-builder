ARG PAPERLESS_IMAGE_TAG=3.6.0
FROM ghcr.io/paperless-ngx/paperless-ngx:${PAPERLESS_IMAGE_TAG}

# Ensure we run from the Django project root
WORKDIR /usr/src/paperless/src

# Faster, cleaner Python
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/usr/src/paperless/src

# One-shot token init job; disable inherited Paperless web healthcheck
HEALTHCHECK NONE

# Copy entrypoint script (LF normalized)
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# Run the token creation entrypoint
ENTRYPOINT ["/bin/sh", "-lc", "/entrypoint.sh"]
