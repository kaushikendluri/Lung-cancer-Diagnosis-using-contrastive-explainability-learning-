# syntax=docker/dockerfile:1.6
# Two-stage build: 1) build frontend with Node, 2) install backend with Python.

# ──────────────────────────────────── Stage 1: frontend
FROM node:20-bookworm-slim AS frontend
WORKDIR /app
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build
# → /app/dist contains the built SPA

# ──────────────────────────────────── Stage 2: backend
FROM python:3.11-slim-bookworm AS runtime

# System deps for OpenCV / SimpleITK / matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
        curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Non-root user
RUN groupadd -r lungai && useradd -r -g lungai -d /home/lungai -m lungai
WORKDIR /srv/lungai

# Python deps
COPY backend/requirements.txt /srv/lungai/backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r /srv/lungai/backend/requirements.txt

# Backend source
COPY backend/      /srv/lungai/backend/
COPY configs/      /srv/lungai/configs/
# Built frontend from Stage 1
COPY --from=frontend /app/dist /srv/lungai/frontend/dist

# Writable directories for runtime state
RUN mkdir -p /srv/lungai/data/uploads /srv/lungai/data/outputs \
             /srv/lungai/data/reports /srv/lungai/data/checkpoints \
 && chown -R lungai:lungai /srv/lungai

USER lungai
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/srv/lungai/backend

WORKDIR /srv/lungai/backend

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
