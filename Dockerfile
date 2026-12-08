FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY chatbot ./chatbot
COPY scripts ./scripts
COPY data ./data
COPY main.py .

RUN useradd -m -u 1000 appuser && mkdir -p /app/index && chown -R appuser:appuser /app
USER appuser
EXPOSE 8005
HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8005/health || exit 1

# Build the index on first start if it is missing, then serve.
CMD ["sh", "-c", "[ -f index/chunks.json ] || python -m scripts.ingest; uvicorn chatbot.main:app --host 0.0.0.0 --port 8005"]
