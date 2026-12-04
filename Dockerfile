# VoiceGuard Production/Demo Container (CPU Execution)
FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

# System libraries required by soundfile (libsndfile) and audio handling
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy only required application, policy, benchmark, and sample artifacts
COPY policies/ ./policies/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY benchmarks/ ./benchmarks/
COPY tests/ ./tests/
COPY .env.example ./.env.example
COPY data/sample/ ./data/sample/
COPY data/synthetic/ ./data/synthetic/

EXPOSE 8000 8501

# Default command runs FastAPI backend; docker-compose orchestrates both API and Streamlit dashboard
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
