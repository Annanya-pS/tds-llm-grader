FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    libffi-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy and install python deps
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy application code
COPY . /app

# Create data directory for sqlite and ensure permissions
RUN mkdir -p /app/data
RUN useradd --create-home --shell /bin/false appuser || true
RUN chown -R appuser:appuser /app /app/data

# Expose HF Spaces default port
EXPOSE 7860

# Set runtime env defaults (can be overridden by HF Secrets/Runtime)
ENV DATABASE_PATH="/app/data/grader.db"
ENV AIPIPE_BASE_URL="https://aipipe.org/openrouter/v1"

USER appuser

# Run FastAPI ASGI app (use uvicorn). HF will use Docker CMD directly.
CMD ["uvicorn", "server.main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--log-level", "info"]