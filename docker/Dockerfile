FROM python:3.14-slim

LABEL maintainer="nemotron-vietnam-ml"
LABEL description="Nemotron Vietnam ML Research Agent"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODELS_DIR=/app/models \
    DATA_DIR=/app/data \
    PORT=8006

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code
COPY agent/ ./agent/
COPY tools/ ./tools/
COPY config/ ./config/
COPY SECOND-KNOWLEDGE-BRAIN.md .

# Create directories and non-root user
RUN mkdir -p /app/models /app/data \
    && useradd -m -u 1000 agentuser \
    && chown -R agentuser:agentuser /app

USER agentuser

EXPOSE 8006

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

CMD ["python", "-m", "agent.main", "serve", "--host", "0.0.0.0", "--port", "8006"]
