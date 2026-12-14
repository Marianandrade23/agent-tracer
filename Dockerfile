FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY agent_tracer ./agent_tracer
RUN pip install ".[server,dashboard]"

# Run as a regular user; traces live in a volume mounted at /data.
RUN useradd --create-home --uid 1000 tracer && mkdir /data && chown tracer /data
USER tracer
ENV AGENT_TRACER_DB=/data/agent_tracer.db

EXPOSE 4318 8501
CMD ["agent-tracer", "--db", "/data/agent_tracer.db", "serve", "--host", "0.0.0.0", "--port", "4318"]
