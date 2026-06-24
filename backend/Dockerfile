# ── Backend: FastAPI + PyTorch inference service ────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# OpenCV / Pillow runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Mount point for an optional trained checkpoint (resnet50_se_best.pt).
# If absent, the service runs in demo mode (ImageNet backbone, untrained head).
RUN mkdir -p /app/weights
ENV MODEL_WEIGHTS_PATH=/app/weights/resnet50_se_best.pt

# Cache directory for torchvision's downloaded ImageNet weights
ENV TORCH_HOME=/app/.cache/torch
RUN mkdir -p /app/.cache/torch

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
