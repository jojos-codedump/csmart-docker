# ── VisionAssist — Raspberry Pi Docker Image ──────────────────────────
# Targets: linux/arm64 (Raspberry Pi 4/5)
# Provides: OpenCV GUI + YOLO detection + MiDaS depth + pyttsx3 TTS

FROM python:3.11-slim-bookworm

WORKDIR /app

# ── System dependencies ───────────────────────────────────────────────
# OpenCV GUI (libgl, X11), audio (espeak for pyttsx3), camera (v4l)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libx11-6 \
    libxcb1 \
    espeak \
    libespeak-dev \
    v4l-utils \
    wget \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies ──────────────────────────────────────────────
# On ARM64 (aarch64), standard PyPI torch wheels are CPU-only by default.
# Install torch + torchvision FIRST to prevent ultralytics pulling CUDA.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Application source ──────────────────────────────────────────────
COPY server/    ./server/
COPY offline/   ./offline/
COPY scripts/   ./scripts/
COPY models/    ./models/

# ── Download YOLO weights at BUILD time ─────────────────────────────
RUN python scripts/download_models.py

# ── Pre-warm MiDaS cache at BUILD time (optional, can fail) ─────────
ENV TORCH_HOME=/app/torch_hub
RUN python - <<'EOF'
import os, torch
os.makedirs("/app/torch_hub/hub", exist_ok=True)
torch.hub.set_dir("/app/torch_hub/hub")
print("Pre-warming MiDaS_small …", flush=True)
try:
    model = torch.hub.load(
        "intel-isl/MiDaS", "MiDaS_small",
        trust_repo=True, force_reload=False,
    )
    torch.hub.load(
        "intel-isl/MiDaS", "transforms",
        trust_repo=True, force_reload=False,
    )
    print("MiDaS cached ✓", flush=True)
except Exception as e:
    print(f"MiDaS pre-warm failed (non-fatal): {e}", flush=True)
EOF

# ── Entry point ─────────────────────────────────────────────────────
CMD ["python", "offline/run_local.py"]
