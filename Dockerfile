# Voice Cloning Studio — API server image.
#
# The server is stdlib-only plus numpy, so the image stays small:
# python:3.12-slim, one pip install, no build tools. The studio
# runs as a non-root user; the voice library lives in a volume so
# cloned voices survive container restarts.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# curl is only for the healthcheck.
RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir .

RUN useradd -m app \
    && mkdir -p /home/app/.voice-studio \
    && chown -R app:app /home/app/.voice-studio
USER app

VOLUME ["/home/app/.voice-studio"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://127.0.0.1:8000/health || exit 1

CMD ["voice-studio", "serve", "--host", "0.0.0.0", "--port", "8000"]
