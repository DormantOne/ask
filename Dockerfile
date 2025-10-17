# Dockerfile
FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first (cache layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download sentence-transformers model (saves time on first run)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy application code
COPY ingest_ap.py .
COPY infer.py .
COPY llm_adapter.py .
COPY common_local.py .

# Create directories for state and output
RUN mkdir -p /app/var /app/output_gr

# Expose both service ports
EXPOSE 5051 5052

# Default command (override in docker-compose)
CMD ["python", "infer.py"]