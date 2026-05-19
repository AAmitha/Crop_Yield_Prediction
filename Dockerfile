# ==============================================================================
# Dockerfile  --  Package the app as a Docker container
# ==============================================================================
# Docker solves the "it works on my machine" problem.
# A Docker image bundles the app + all dependencies into one portable unit
# that runs identically on any machine or cloud platform.
#
# WHAT IS DOCKER?
#   - A platform that packages applications into "containers"
#   - Each container has its own isolated environment (OS, Python, packages)
#   - Runs the same way everywhere: local, cloud, colleague's laptop
#
# HOW TO USE:
#   1. Build the image:
#        docker build -t crop-yield-app .
#
#   2. Run the container (trains the model and starts the app):
#        docker run -p 8501:8501 crop-yield-app
#
#   3. Open in browser:
#        http://localhost:8501
# ==============================================================================

# Start from the official Python 3.11 slim image.
# "slim" = minimal OS (Debian), no extras -- keeps the image small (~150MB base).
FROM python:3.11-slim

# Set the working directory inside the container.
# All subsequent commands run from this directory.
WORKDIR /app

# ── Install dependencies ───────────────────────────────────────────────────────
# Copy requirements.txt FIRST (before app code).
# Docker builds in layers and caches each layer.
# If only app code changes (not requirements), Docker reuses the cached
# dependency layer -- much faster rebuilds.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy project files ─────────────────────────────────────────────────────────
# Copy source code and data into the container
COPY src/            ./src/
COPY data/raw/       ./data/raw/
COPY app.py          .
COPY run_pipeline.py .

# ── Run the training pipeline ──────────────────────────────────────────────────
# Train the model as part of the image build so the app starts instantly.
# This adds training time to "docker build" (~2 min) but makes container
# startup near-instant.
RUN python run_pipeline.py

# ── Expose port ────────────────────────────────────────────────────────────────
# Streamlit defaults to port 8501.
# EXPOSE tells Docker which port the container listens on.
EXPOSE 8501

# ── Health check ──────────────────────────────────────────────────────────────
# Docker will ping this endpoint every 30s to check the app is alive.
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
  CMD curl -f http://localhost:8501/_stcore/health || exit 1

# ── Start the app ─────────────────────────────────────────────────────────────
# --server.address=0.0.0.0  binds to all network interfaces (required in Docker)
# --server.port=8501         explicit port
# --server.headless=true     disables browser auto-open (no browser inside container)
CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true"]
