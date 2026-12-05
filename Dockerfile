FROM python:3.11-slim-bookworm

# Pull uv binary from the official image — no pip install needed.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# libgomp1 is required by NumPy/OpenBLAS wheels. g++ is required to build
# the annoy dependency used by NeMo Guardrails.
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends \
    libgomp1 \
    g++ \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

# Install only runtime dependencies; evals/UI/torch live outside this image.
COPY requirements-prod.txt .
RUN uv pip install --system --no-cache -r requirements-prod.txt

# Copy only the backend source needed at runtime.
COPY app/ ./app/

# HF Spaces routes public traffic to the app's configured port (default 7860).
EXPOSE 7860

# Run as a non-root user for production hardening.
RUN useradd -m appuser && chown -R appuser /app
USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '7860'), timeout=3)"

# Honor $PORT (HF Spaces may override it); fall back to 7860.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --timeout-graceful-shutdown 5"]
